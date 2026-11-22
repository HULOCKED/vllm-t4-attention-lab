"""RoPE and paged KV write for Qwen2.5-0.5B FP16 Decode."""

import triton
import triton.language as tl


@triton.jit
def _rotate_and_cache(QKV, POS, SLOT, COS_SIN, Q, K, V,
                      K_PAGE: tl.constexpr, K_SLOT: tl.constexpr, K_HEAD: tl.constexpr,
                      V_PAGE: tl.constexpr, V_SLOT: tl.constexpr, V_HEAD: tl.constexpr,
                      CACHE_SLOTS: tl.constexpr, WRITE_ROPE: tl.constexpr, WRITE_CACHE: tl.constexpr):
    token = tl.program_id(0)
    lane = tl.arange(0, 512)
    head = lane // 32
    half = lane % 32
    src = token * 1152 + head * 64 + half

    if WRITE_ROPE:
        position = tl.load(POS + token)
        c = tl.load(COS_SIN + position * 64 + half).to(tl.float32)
        s = tl.load(COS_SIN + position * 64 + 32 + half).to(tl.float32)
        x = tl.load(QKV + src).to(tl.float32)
        y = tl.load(QKV + src + 32).to(tl.float32)
        lo = (x * c - y * s).to(tl.float16)
        hi = (y * c + x * s).to(tl.float16)
        tl.store(Q + src, lo)
        tl.store(Q + src + 32, hi)
    if WRITE_CACHE:
        slot = tl.load(SLOT + token)
        # The cache is NHD: [page, page_offset, kv_head, head_dim].
        is_key = (head >= 14) & (slot >= 0) & (slot < CACHE_SLOTS)
        page, page_offset = slot // 16, slot % 16
        kv_head = head - 14
        key_offset = page * K_PAGE + page_offset * K_SLOT + kv_head * K_HEAD + half
        value_offset = page * V_PAGE + page_offset * V_SLOT + kv_head * V_HEAD + half
        if not WRITE_ROPE:
            lo = tl.load(Q + src, is_key, other=0)
            hi = tl.load(Q + src + 32, is_key, other=0)
        left = tl.load(QKV + src + 128, is_key, other=0)
        right = tl.load(QKV + src + 160, is_key, other=0)
        tl.store(K + key_offset, lo, is_key)
        tl.store(K + key_offset + 32, hi, is_key)
        tl.store(V + value_offset, left, is_key)
        tl.store(V + value_offset + 32, right, is_key)


def run_rope_kv(qkv, positions, slots, cos_sin, rotated, key_cache, value_cache, *,
                write_rope=True, write_cache=True, num_warps=4):
    """Launch against contiguous FP16 rows and 16-slot NHD pages.

    Both cache views must have shape [pages, 16, 2, 64] and unit head-dimension
    stride. Callers supply valid positions and distinct live cache slots.
    """
    if (key_cache.ndim != 4 or key_cache.shape[1:] != (16, 2, 64)
            or value_cache.shape != key_cache.shape
            or key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1):
        raise ValueError('Expected matching NHD cache views of shape [pages, 16, 2, 64]')
    _rotate_and_cache[(qkv.size(0),)](
        qkv, positions, slots, cos_sin, rotated, key_cache, value_cache,
        *key_cache.stride()[:3], *value_cache.stride()[:3], key_cache.size(0) * 16,
        write_rope, write_cache, num_warps=num_warps, enable_fp_fusion=False,
    )
