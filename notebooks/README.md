# Notebooks

Motivating benchmark and analysis notebooks for the quantized-inference campaign. Authored at repo root - run them with the working directory set to the repo root (all `results/`, `models/`, `logs/` paths are root-relative).

Every experiment notebook lives in a category folder under `notebooks/<category>/`, never directly under `notebooks/`.

## quantized-inference

The quantized-inference campaign: the motivating FP8 vs bf16 benchmark and the analysis over the campaign's measured JSON.

- `quantized-inference/01-kj-mmbert-multigpu-fp8-benchmark.ipynb` - the motivating experiment: mmBERT FP8 vs bf16 across all three GPUs; produced the baseline paradox (FP8 slower than bf16 eager) that launched the campaign
- `quantized-inference/02-kj-quantized-inference-experiments.ipynb` - analysis notebook over the campaign's measured JSON in `results/`; per-round tables and figures

## agentic-codegen

The E30 agentic codegen benchmark: the degeneration replay against the Qwen3.8-Flash-Next server and its prefix-cache fill probe.

- `agentic-codegen/03-kj-e30-degeneration-replay.ipynb` - E30: replays the degenerated DeepSeek Harness step-7 request against the Qwen3.8-Flash-Next server, one request change per variant and one server configuration per arm (`E30_REPLAY_ARM`); writes `reports/results/e30/degeneration-replay.json`; its last section is the prefix-cache fill probe (three identical requests per cache fill, the hit judged by MTP acceptance, per host driver version; checkpoint `tmp/e30-replay/fill-probe.jsonl`), which showed driver 596.72 corrupting cached Mamba states and driver 616.92 clean

## skill-search

The spaCy + FAISS search experiment over the my-gpu skill pages.

- `skill-search/04-kj-spacy-faiss-search.ipynb` - answer whether spaCy tokenisation and spaCy averaged-vector embedding search with CPU FAISS can search the my-gpu skill pages, and in what capacity each works, whether hybrid reciprocal rank fusion of the finder with these spaCy signals is more effective than BM25-only finder search, and whether two model2vec static vectorisers (dense blink-8M-int8 and sparse shimmer) can search the same pages, and whether scoring overlapping 256-token page chunks (chunked retrieval) changes the comparison across those four arms and their reciprocal rank fusion hybrids with the finder, measured on the same corpus and ask sets, and whether paraphrased long-phrase queries with different words and lower lexical overlap with the expected page change the ranking between the finder and the chunked arms and hybrids
