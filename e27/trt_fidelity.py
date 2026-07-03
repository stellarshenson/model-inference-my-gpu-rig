"""E27-H96 TRT-engine fidelity: run an engine on the fixed 8-chunk inputs, mean-pool over
the mask, L2-norm, cosine vs the bf16 reference fingerprint. numpy-only (TRT venv has no torch).
Run with ~/venvs/trt/bin/python, GPU pinned via CUDA_VISIBLE_DEVICES."""
import os, sys, json, argparse, traceback
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--inputs", default="e27/fidelity_inputs.npz")
    ap.add_argument("--ref", default="e27/ref_bf16.json")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"engine": a.engine, "label": a.label, "ok": False}
    try:
        from polygraphy.backend.trt import EngineFromBytes, TrtRunner
        from polygraphy.backend.common import BytesFromPath

        d = np.load(a.inputs)
        ids = d["input_ids"].astype(np.int64)
        mask = d["attention_mask"].astype(np.int64)
        ref = np.asarray(json.load(open(a.ref))["ref_bf16"], dtype=np.float64)  # [8,H]

        engine = EngineFromBytes(BytesFromPath(a.engine))
        feed = {"input_ids": ids, "attention_mask": mask}
        with TrtRunner(engine) as runner:
            rec["device"] = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
            out = runner.infer(feed)
        # find the last_hidden_state output ([8,256,H])
        name = "last_hidden_state" if "last_hidden_state" in out else list(out.keys())[0]
        hs = np.asarray(out[name], dtype=np.float64)          # [8,256,H]
        m = mask.astype(np.float64)[:, :, None]               # [8,256,1]
        pooled = (hs * m).sum(1) / np.clip(m.sum(1), 1, None) # [8,H]
        pooled = pooled / np.clip(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12, None)
        cos = (pooled * ref).sum(-1)                          # ref already L2-normed
        rec.update({"output_name": name, "cos_per_chunk": cos.tolist(),
                    "cos_mean": float(cos.mean()), "cos_min": float(cos.min()), "ok": True})
        print(f"[fid] {a.label} cos_mean={cos.mean():.4f} cos_min={cos.min():.4f}", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[fid] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
