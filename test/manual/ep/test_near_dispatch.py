"""Check flat and multi-node near dispatch on one device without a checkpoint."""

import pytest
import torch

from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.runtime_context import get_parallel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton device")
@pytest.mark.parametrize(
    "ep,width,hot,group_size",
    [(8, 56, 9, 8), (16, 30, 5, 8), (32, 15, 1, 32), (32, 15, 2, 16)],
)
@pytest.mark.parametrize("rows,valid", [(1, 1), (192, 0), (192, 171), (512, 512)])
def test_near_dispatch(ep, width, hot, group_size, rows, valid):
    from sglang.srt.eplb.near_dispatch import record, redistribute

    size = ep * width
    reference = torch.randint(
        size, (rows, 6), generator=torch.Generator().manual_seed(7)
    )
    reference[:, :2] %= hot
    reference[::3, 2] = -1
    mask = (torch.arange(rows)[:, None] < valid) & (reference >= 0)
    movable = mask & (reference % width < hot)
    fixed = torch.bincount(reference[mask & ~movable] // width, minlength=ep)
    length = torch.tensor([valid], device="cuda", dtype=torch.int32)
    for source in range(ep):
        info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=None,
            partial_logical_to_all_physical_map=torch.empty(0),
            partial_logical_to_all_physical_map_num_valid=torch.empty(0),
            num_physical_experts=size,
            near_hot_slots=hot,
            near_group_size=group_size,
            source_rank=source,
        )
        ids = reference.to("cuda", dtype=torch.int32 if ep == 8 else torch.int64)
        counts = torch.zeros(size, device="cuda", dtype=torch.int32)
        with get_parallel().override(moe_ep_size=ep):
            assert redistribute(ids, length, info, counts)
            again = reference.to(ids.device, dtype=ids.dtype)
            assert not redistribute(again, length, info)
        assert torch.equal(ids, again)
        result = ids.cpu().long()
        assert torch.equal(result[~movable], reference[~movable])
        assert torch.equal(result[movable] % width, reference[movable] % width)
        expected = torch.bincount(result[mask], minlength=size)
        assert torch.equal(counts.cpu(), expected)
        counts.zero_()
        record(ids[:valid], counts)
        assert torch.equal(counts.cpu(), expected)

        # Integer lower bound with a virtual cost per remote destination.
        n = int(mask.sum())
        remote = torch.arange(ep) // group_size != source // group_size
        cost = remote * ((n * 70 + 576) // 1152)
        peak = (expected.view(ep, width).sum(1) + cost).max()
        assert peak == max((fixed + cost).max(), (n + cost.sum() + ep - 1) // ep)
