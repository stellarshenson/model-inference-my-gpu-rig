# R2 - Encoder long sequences: flex_attention (1.48x sdpa at s1024)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence E26-H95 in the [experiments log](../experiments/quantized-inference-experiments.md); full worker `e26/flex_worker.py` in the research repo.

At s1024+ attention dominates and block-sparse sliding-window flex_attention beats sdpa; ship it pure bf16 - quant does not stack (int8 0.951x on the flex path).

The working pattern:

- **Register a flex forward** that mirrors the model's sdpa attention (same q/k/v/rotary handling) but calls `transformers.integrations.flex_attention.compile_friendly_flex_attention`
- **Pre-create the block mask** with `torch.nn.attention.flex_attention.create_block_mask` per (batch, seq) *outside* the compiled region and stash it on the attention module - `create_block_mask` must never run under `torch.compile`
- **Swap the attention implementation** - set `config._attn_implementation = "flex_attention"` on the model and every layer, then `torch.compile` as usual

- **Numbers** - 701,553 tok/s vs 474k sdpa at s1024 b32 (mmBERT, PRO 6000) = 1.48x sdpa, 2.20x the recorded anchor
- **Operating point** - the win appears at s1024; at s256 sdpa is already fine (see [r1](r1-encoder-compile-quant.md))
- **Portability** - needs a model with a sliding-window/block-sparse attention pattern (ModernBERT-class); dense-attention models gain less
