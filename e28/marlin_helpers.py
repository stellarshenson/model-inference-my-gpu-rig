# E28-H101 tier 3: python-side helpers vendored from vLLM (quantize + marlin format)
# Sources: vllm/scalar_type.py (loaded as file), quant_utils.py, marlin_utils.py, marlin_utils_test.py
import importlib.util
import sys

import numpy as np
import torch

VLLM = "/home/lab/workspace/test-gpu/vendor/vllm"
spec = importlib.util.spec_from_file_location("vllm_scalar_type", f"{VLLM}/vllm/scalar_type.py")
_st = importlib.util.module_from_spec(spec)
sys.modules["vllm_scalar_type"] = _st
spec.loader.exec_module(_st)
scalar_types = _st.scalar_types
ScalarType = _st.ScalarType

GPTQ_MARLIN_TILE = 16
GPTQ_MARLIN_MIN_THREAD_N = 64
GPTQ_MARLIN_MAX_PARALLEL = 16


def get_pack_factor(num_bits):
    assert 32 % num_bits == 0
    return 32 // num_bits


def quantize_weights(w, quant_type, group_size, zero_points=False):
    assert quant_type.is_integer()
    orig_device, orig_type = w.device, w.dtype
    size_k, size_n = w.shape
    if group_size == -1:
        group_size = size_k
    if group_size is not None and group_size < size_k:
        w = w.reshape((-1, group_size, size_n)).permute(1, 0, 2).reshape((group_size, -1))
    max_val = torch.max(w, 0, keepdim=True).values
    min_val = torch.min(w, 0, keepdim=True).values
    max_q_val, min_q_val = quant_type.max(), quant_type.min()
    maybe_w_zp = None
    w_s = torch.max(
        abs(max_val / (max_q_val if max_q_val != 0 else torch.inf)),
        abs(min_val / (min_q_val if min_q_val != 0 else torch.inf)),
    )
    w_q = torch.round(w / w_s).int()
    w_q = torch.clamp(w_q, min_q_val, max_q_val)
    w_ref = w_q.to(orig_type) * w_s
    if quant_type.has_bias():
        w_q += quant_type.bias

    if group_size < size_k:
        def reshape_w(t):
            return t.reshape((group_size, -1, size_n)).permute(1, 0, 2).reshape((size_k, size_n)).contiguous()
        w_q, w_ref = reshape_w(w_q), reshape_w(w_ref)
        w_s = w_s.reshape((-1, size_n)).contiguous()
    return w_ref.to(orig_device), w_q.to(orig_device), w_s, maybe_w_zp


def get_weight_perm(num_bits):
    perm_list = []
    for i in range(32):
        perm1 = []
        col = i // 4
        for block in [0, 1]:
            for row in [
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ]:
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm_list.extend([p + 256 * j for p in perm1])
    perm = np.array(perm_list)
    if num_bits == 4:
        interleave = np.array([0, 2, 4, 6, 1, 3, 5, 7])
    elif num_bits == 8:
        interleave = np.array([0, 2, 1, 3])
    else:
        raise ValueError
    perm = perm.reshape((-1, len(interleave)))[:, interleave].ravel()
    return torch.from_numpy(perm)


def marlin_permute_weights(q_w, size_k, size_n, perm, tile=GPTQ_MARLIN_TILE):
    assert q_w.shape == (size_k, size_n)
    assert size_k % tile == 0 and size_n % tile == 0
    q_w = q_w.reshape((size_k // tile, tile, size_n // tile, tile))
    q_w = q_w.permute((0, 2, 1, 3))
    q_w = q_w.reshape((size_k // tile, size_n * tile))
    q_w = q_w.reshape((-1, perm.numel()))[:, perm].reshape(q_w.shape)
    return q_w


def marlin_weights(q_w, size_k, size_n, num_bits, perm):
    q_w = marlin_permute_weights(q_w, size_k, size_n, perm)
    pack_factor = get_pack_factor(num_bits)
    orig_device = q_w.device
    q_w = q_w.cpu().numpy().astype(np.uint32)
    q_packed = np.zeros((q_w.shape[0], q_w.shape[1] // pack_factor), dtype=np.uint32)
    for i in range(pack_factor):
        q_packed |= q_w[:, i::pack_factor] << num_bits * i
    return torch.from_numpy(q_packed.astype(np.int32)).to(orig_device)


def get_scale_perms():
    scale_perm = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single = []
    for i in range(4):
        scale_perm_single.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return scale_perm, scale_perm_single


def marlin_permute_scales(s, size_k, size_n, group_size):
    scale_perm, scale_perm_single = get_scale_perms()
    if group_size < size_k and group_size != -1:
        s = s.reshape((-1, len(scale_perm)))[:, scale_perm]
    else:
        s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    return s.reshape((-1, size_n)).contiguous()


def marlin_quantize(w, group_size=128):
    """w: [K, N] float tensor -> (w_ref, marlin_q_w, marlin_s)"""
    quant_type = scalar_types.uint4b8
    size_k, size_n = w.shape
    w_ref, q_w, s, _ = quantize_weights(w, quant_type, group_size)
    weight_perm = get_weight_perm(4)
    marlin_q_w = marlin_weights(q_w, size_k, size_n, 4, weight_perm)
    marlin_s = marlin_permute_scales(s, size_k, size_n, group_size)
    return w_ref, marlin_q_w.to(w.device), marlin_s.to(w.device)


def marlin_workspace(size_n, device):
    # kernel requires workspace.numel() >= sms (min_workspace_size); floor at 512
    # to cover any card (PRO 4000 = 70 SMs, PRO 6000 = 188) and small-N layers
    max_workspace_size = (size_n // GPTQ_MARLIN_MIN_THREAD_N) * GPTQ_MARLIN_MAX_PARALLEL
    return torch.zeros(max(max_workspace_size, 512), dtype=torch.int, device=device)


def marlin_gemm(x, marlin_q_w, marlin_s, workspace, size_k, size_n):
    """x: [M, K] fp16/bf16 -> [M, N]"""
    empty_i = torch.empty(0, dtype=torch.int, device=x.device)
    return torch.ops._C.marlin_gemm(
        x,                       # a
        None,                    # c_or_none
        marlin_q_w,              # b_q_weight
        None,                    # b_bias_or_none
        marlin_s,                # b_scales
        None,                    # a_scales
        None,                    # global_scale
        None,                    # b_zeros_or_none
        None,                    # g_idx_or_none
        None,                    # perm_or_none
        workspace,               # workspace
        scalar_types.uint4b8.id, # b_type_id
        x.shape[0], size_n, size_k,
        True,                    # is_k_full
        False,                   # use_atomic_add
        True,                    # use_fp32_reduce
        False,                   # is_zp_float
    )
