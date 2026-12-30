import torch

from moemma.runtime.preloading import _land, _predict
from moemma.runtime.streams import _bind


def test_gpu_consensus_skips_cached_experts_and_handles_late_completion(device):
    top = torch.arange(10, device=device)
    votes = torch.full((2, 512), -1, device=device, dtype=torch.int32)
    votes[0, :2] = 201
    votes[1, 0] = 201
    plan = torch.full((606,), -1., device=device)
    request = torch.tensor([-1, 0, -1, -1, -1, -1, 0, 0, 0], device=device, dtype=torch.int32)
    predict = _bind(_predict, top, top, votes, plan, request, 192, 3)
    land = _bind(_land, plan, request, 192, True)
    predict()
    assert request[0].item() == 9
    land()
    assert plan[64+201].item() == -1
    request[7] = 1
    predict()
    assert request[0].item() == -1
    assert request[6:].tolist() == [1, 0, 0]
    assert plan[64+201].item() == 0
    for i in range(1, 9):
        request[0] = i
        request[7] = 1
        land()
        land()
        resident = plan[64:576]
        assert int((resident >= 0).sum()) == min(3, i+1)
        assert not (resident == request[1]).any()
        assert resident[192+i].item() == i%4
    assert request[6:].tolist() == [9, 0, 8]
