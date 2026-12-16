"""Keep the single-pool FlashMLA layout after LightOp dual-pool dedup."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_verify_indices(
    SwaIds,
    ExtraIds,
    SwaLens,
    ExtraLens,
    Out,
    Lens,
    ExtraOffset,
    SWA: tl.constexpr,
    EXTRA: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * SWA + tl.arange(0, SWA)
    sl = tl.load(SwaLens + row)
    el = tl.load(ExtraLens + row)
    if tile == 0:
        tl.store(Lens + row, sl + el)
    # Extra follows the actual SWA length, including partially filled windows.
    swa = tl.load(SwaIds + row * SWA + col, (col < sl) & (col < SWA), -1)
    pos = col - sl
    extra = tl.load(
        ExtraIds + row * EXTRA + pos, (pos >= 0) & (pos < el) & (pos < EXTRA), -1
    )
    ids = tl.where(extra >= 0, extra + ExtraOffset, swa)
    tl.store(Out + row * (SWA + EXTRA) + col, ids)


def gather_verify_dedup(
    op,
    swa,
    swa_ids,
    swa_lens,
    swa_state,
    extra,
    extra_ids,
    extra_lens,
    extra_state,
    gathered,
    compact,
):
    """Partition the existing BF16 workspace, then remap only the int32 IDs."""
    n, window = swa_ids.shape
    topk = extra_ids.shape[1]
    assert (window, topk) == (128, 512)
    offset = n * window
    kv = gathered.view(-1, 1, 512)
    ids = torch.empty_like(compact).view(-1)
    si = ids[:offset].view(n, 1, window)
    ei = ids[offset:].view(n, 1, topk)
    op.dsv4_gather_upconvert_dual_dedup_k_cache_paged(
        swa.view(torch.uint8),
        swa_ids,
        swa_lens,
        kv[:offset].view(n, window, 1, 512),
        si,
        swa.shape[1],
        *swa_state,
        extra.view(torch.uint8),
        extra_ids,
        extra_lens,
        kv[offset:].view(n, topk, 1, 512),
        ei,
        extra.shape[1],
        *extra_state,
    )
    lengths = torch.empty_like(swa_lens)
    _merge_verify_indices[(n, 1 + topk // window)](
        si,
        ei,
        swa_lens,
        extra_lens,
        compact,
        lengths,
        offset,
        window,
        topk,
        num_warps=2,
    )
    return gathered, compact, lengths, None, None, None
