# Defects

**Canonical Defects Document**

Defects found in the gpu-benchmark project and its toolchain.

## Authors

- `@kj` Konrad Jelen

## Experiments ledger `LEDGER`

The canonical hypothesis ledger and its validation gate

- [ ] `DEF-LEDGER-1` **Four recorded verdicts carry no parseable label, so the ledger gate fails** - MEDIUM; hypothesis-tools check exits non-zero with 4 errors: E05-H17, E18-H57, E21-H68 and E23-H76 open their Verdict bullet with prose instead of a canonical label, so no verdict can be read off them mechanically
  - repro: run: hypothesis-tools check docs/experiments/quantized-inference-experiments.md
  - test-tags: UNIT
  - root-cause: 2026-09-02T08:09:48Z @kj the four verdicts were written before the canonical label vocabulary existed and each opens with a compound judgement (for example 'Refuted vs the offline anchors, confirmed mechanistically') rather than a single label followed by a semicolon and the justifying number; the tool anchors on the leading label, so a compound opening is unreadable to it
  - log: 2026-09-02T08:09:48Z @kj added

## Toolchain `TOOL`

Built binaries and environments the experiments depend on

- [ ] `DEF-TOOL-2` **Preinstalled llama-server on PATH is broken and silently stale** - MINOR; /home/lab/.local/bin/llama-server aborts with 'error while loading shared libraries: libllama-server-impl.so: cannot open shared object file'; it also predates qwen4exp support and the -lzm lazy-read flag, so even if it loaded it would be the wrong build
  - repro: run: /home/lab/.local/bin/llama-server --version
  - test-tags: MANUAL
  - root-cause: 2026-09-02T08:09:48Z @kj the binary survives on PATH from a previous container image while its companion shared object does not, so the first symptom is a link error rather than an obviously missing tool; a fresh build per docs/recipes/r9-llamacpp-build-recipe.md bakes RPATH and avoids the class entirely
  - log: 2026-09-02T08:09:48Z @kj added

