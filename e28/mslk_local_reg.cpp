// E28-H101 tier 1: register locally-rebuilt MSLK bf16i4bf16 ops under torch.ops.mslk
#include <ATen/ATen.h>
#include <torch/library.h>

namespace mslk::gemm {
at::Tensor bf16i4bf16_rowwise(
    at::Tensor X,
    at::Tensor W,
    at::Tensor w_scale_group,
    at::Tensor w_zero_group);
at::Tensor bf16i4bf16_shuffled(
    at::Tensor X,
    at::Tensor W,
    at::Tensor w_scale_group,
    at::Tensor w_zero_group);
} // namespace mslk::gemm

TORCH_LIBRARY(mslk, m) {
  m.def(
      "bf16i4bf16_rowwise(Tensor X, Tensor W, Tensor w_scale_group, Tensor w_zero_group) -> Tensor");
  m.def(
      "bf16i4bf16_shuffled(Tensor X, Tensor W, Tensor w_scale_group, Tensor w_zero_group) -> Tensor");
}

TORCH_LIBRARY_IMPL(mslk, CUDA, m) {
  m.impl("bf16i4bf16_rowwise", mslk::gemm::bf16i4bf16_rowwise);
  m.impl("bf16i4bf16_shuffled", mslk::gemm::bf16i4bf16_shuffled);
}
