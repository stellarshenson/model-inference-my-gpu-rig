# PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation

Ansel et al., 2024, ASPLOS

**Paper**: https://dl.acm.org/doi/10.1145/3620665.3640366

The paper behind torch.compile: TorchDynamo captures FX graphs by rewriting CPython bytecode at runtime, TorchInductor compiles them to Triton (GPU) / C++ (CPU). Its ablation proves kernel fusion is essentially the entire win - remove fusion and inlining and compilation becomes a slowdown.

## Key facts

- **torch.compile** - TorchDynamo (graph capture) + TorchInductor (default backend), shipped in PyTorch 2.0, March 2023
- **Headline result** - 2.27x inference / 1.41x training geomean speedup over eager on an NVIDIA A100 across 180+ real models (TorchBench, HuggingFace, TIMM), outperforming six other backends
- **Capture mechanism** - PEP 523 frame-evaluation hook rewrites Python bytecode just before execution → FX graph + guard function; ~30 guard types recheck whether a cached compilation is reusable
- **Graph breaks** - unsupported constructs (numpy calls, .tolist(), data-dependent control flow) split the graph; continuation functions resume capture after the break, mixing compiled and eager execution instead of all-or-nothing
- **Capture robustness** - 91.8-100% of operators captured; zero graph breaks on 70% (TorchBench) to 100% (TIMM) of models; TorchScript fails all 46 HuggingFace models, TorchDynamo runs 93-100% per suite
- **Capture overhead** - under 5% inference / 1% training added over eager kernels, vs Lazy Tensors 38% / 90% (CPU capture stalls the GPU every step)
- **TorchInductor design** - define-by-run loop-level IR in Python (~54 primitive ops); codegen to OpenAI Triton for GPU, C++/OpenMP for CPU; 191 decompositions (387 with overloads) and lowerings for 433 PyTorch ops (1605 with overloads)
- **Fusion ablation (fp16 HuggingFace, A100)** - all optimizations 1.91x inference; without fusion 1.68x, without inlining 1.58x, without both 0.80x - an outright slowdown, because decompositions split ops into primitives and rely on fusion to recombine them
- **Other optimization contributions (inference)** - cudagraphs +0.10, pattern matching +0.08, Triton matmul templates (max-autotune) +0.06, parameter freezing +0.06; loop/layout reordering +0.17 for training
- **Per-suite float32 inference speedups** - TorchBench 2.73x, HuggingFace 1.47x, TIMM 2.48x; fp16 HuggingFace inference 1.91x
- **Dynamic shapes** - symbolic shapes guarded on concrete values (not fully symbolic, no dynamic rank); unbacked symints from .item()/.nonzero() force graph breaks unless extra reasoning removes them
- **Competing backends** - nvFuser and NNC cluster near 1x (they reuse eager kernels); TVM and Hidet slow down nearly all GPU models; ONNXRT/TVM/Hidet are inference-only and fail many models

## Relevance to this campaign

- Grounds the campaign's central finding that compile fusion is the precondition for every quantization win: the paper-scale swing (1.91x with fusion → 0.80x without) is the same mechanism as the recorded 35x swing between eager and compiled int8-dynamic - quantization decompositions emit many small cast/scale pointwise ops that only pay off when fused
- The encoder record mmBERT MXFP8 + torch.compile 771k tok/s (P6) rides exactly this path: Triton codegen with pointwise/reduction fusion plus max-autotune matmul templates
- E29-H102 (draft kernel-launch tax) - the paper isolates cudagraphs as worth +0.10 of a 1.91x total on A100 fp16 inference, a measured baseline for how much launch overhead CUDA graphs can recover in the speculation draft loop
- E23-H79 parallel - Lazy Tensors' 38-90% overhead comes from per-step CPU capture serializing against GPU execution; the same host-side per-step serialization (not draft quality, acceptance 0.932) is what sank dual-GPU draft isolation at 136.2 vs 497.8 tok/s no-draft
- Guard and recompile machinery is where bs=1 decode compile hazards live - dynamic sequence lengths churn shape guards; the skill's ModernBERT compile-hang quirk sits in this layer
