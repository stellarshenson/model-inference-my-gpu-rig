"""TensorRT encoder benchmark (E15): build engine from ONNX and time b32 s256 inference.
Run with the TRT venv python (~/venvs/trt/bin/python); pin GPU via CUDA_VISIBLE_DEVICES."""
import os, sys, json, time, argparse, traceback

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/onnx/mmbert-base.onnx")
    ap.add_argument("--engine", required=True)              # cache path; built if missing
    ap.add_argument("--precision", default="fp16")          # fp16 | bf16 | best
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--strongly-typed", action="store_true")  # QDQ int8: precision from ONNX dtypes
    ap.add_argument("--int8-flag", action="store_true")        # fallback: set builder INT8 flag
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"onnx": a.onnx, "precision": a.precision, "batch": a.batch, "seq": a.seq,
           "strongly_typed": a.strongly_typed, "int8_flag": a.int8_flag,
           "kind": "trt", "ok": False}
    try:
        import tensorrt as trt
        from polygraphy.backend.trt import (
            CreateConfig, EngineFromNetwork, NetworkFromOnnxPath, Profile,
            SaveEngine, EngineFromBytes, TrtRunner)
        from polygraphy.backend.common import BytesFromPath
        rec["tensorrt"] = trt.__version__

        if not os.path.exists(a.engine):
            print(f"[trt] building engine ({a.precision}) ...", flush=True)
            profile = Profile()
            profile.add("input_ids", min=(1, 16), opt=(a.batch, a.seq), max=(64, 512))
            profile.add("attention_mask", min=(1, 16), opt=(a.batch, a.seq), max=(64, 512))
            # TRT 11 is strongly typed: precision comes from the ONNX dtypes
            # (pass an fp16-exported ONNX for an fp16 engine), not builder flags
            cfg_kwargs = {"profiles": [profile]}
            if a.int8_flag:
                cfg_kwargs["int8"] = True
            t0 = time.time()
            net = NetworkFromOnnxPath(a.onnx, strongly_typed=True if a.strongly_typed else None)
            build = EngineFromNetwork(net, config=CreateConfig(**cfg_kwargs))
            SaveEngine(build, a.engine)()
            rec["build_s"] = time.time() - t0
            print(f"[trt] engine built in {rec['build_s']:.0f}s", flush=True)

        engine = EngineFromBytes(BytesFromPath(a.engine))
        rng = np.random.default_rng(0)
        feed = {"input_ids": rng.integers(100, 5000, (a.batch, a.seq), dtype=np.int64),
                "attention_mask": np.ones((a.batch, a.seq), dtype=np.int64)}
        with TrtRunner(engine) as runner:
            rec["device"] = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
            for _ in range(8):
                runner.infer(feed)
            times = []
            for _ in range(20):
                runner.infer(feed)
                times.append(runner.last_inference_time())
        ms = sorted(times)[len(times) // 2] * 1000
        rec.update({"median_ms": ms, "tok_s": a.batch * a.seq / ms * 1000, "ok": True})
        print(f"[trt] OK {rec['tok_s']:,.0f} tok/s ({ms:.2f} ms)", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1200:]
        print(f"[trt] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
