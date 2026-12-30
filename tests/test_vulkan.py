"""Opt-in integration tests for one or two Vulkan workers."""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.getenv("MOEMMA_TEST_VULKAN") != "1", reason="requires a compatible Vulkan worker")


@pytest.mark.parametrize("rows", [1, 4, 8])
@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("dual", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.getenv("MOEMMA_TEST_DUAL_VULKAN") != "1", reason="requires both Vulkan cards"))])
def test_vulkan_packet(rows, dual, staged, monkeypatch):
    from moemma.workers.vulkan.executor import VulkanPeers, VulkanPeer
    from moemma.workers.vulkan import shared
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.ngram_codec import hadamard_rotate

    g = torch.Generator()
    g.manual_seed(74)
    parts = []
    noise = torch.randn((rows, 768), generator=g)
    noise_halves = noise.half()
    x = noise_halves.cuda()
    ref = x
    for k,n,bits in [(768,4096,3),(4096,768,2.5)]:
        t = torch.randint(-32768,32768,(1,k//16,n//16,int(bits*16)),generator=g,dtype=torch.int16)
        u_noise = torch.randn((1, k), generator=g)
        u = u_noise.half()
        v = (torch.randn((1,n), generator=g)/k**.5).half()
        parts.extend((t,u,v))
        w = torch.empty((k,n),device="cuda",dtype=torch.half)
        ext.reconstruct(w,t[0].cuda(),bits,False,True)
        floats = (ref * u.cuda()).float()
        rotated_input = hadamard_rotate(floats.view(-1, 128))
        hadamard_rotate_result_halves = rotated_input.half()
        y = hadamard_rotate_result_halves.view(rows,k)
        z = y.float() @ w.float()
        if n == 4096:
            z_halves = z.half()
            z = z_halves.float()
        rotated_output = hadamard_rotate(z.view(-1, 128))
        z = rotated_output.view(rows,n)
        ref = (z.half() if n == 4096 else z)*v.cuda()
        if n == 4096:
            ref_floats = ref.float()
            ref = (16*torch.tanh(ref_floats.relu()/16)).square()
    if staged:
        monkeypatch.setattr(shared, "share_results", lambda worker: None)
    workers = VulkanPeers(rows, int(dual))
    try:
        if not staged and os.getenv("MOEMMA_TEST_DMABUF") == "1":
            assert workers.main.results is not None
            if dual:
                assert workers.extra.results is not None
        guard = VulkanPeer(workers.main,192,1,16.,parts)
        if rows == 1 and not staged and os.getenv("MOEMMA_TEST_VK_WEIGHTS") == "1":
            check_projections(guard, parts)
        guard.returned.fill_(17)
        extra = VulkanPeer(workers.extra,193,1,16.,parts) if dual else None
        if extra and rows == 1 and not staged and os.getenv("MOEMMA_TEST_VK_WEIGHTS") == "1":
            check_projections(extra, parts)
        peer = VulkanPeer(workers.main,192,1,16.,parts,extra)
        ids = torch.full((rows,10),-1,device="cuda",dtype=torch.long)
        weights = torch.full_like(ids,.5,dtype=torch.half)
        if dual:
            ref *= 2
        ref[1::2] = 0
        mapping = torch.full((194,), -1, device=x.device, dtype=torch.long)
        prompt = x.repeat(35, 1)
        logical = ids.repeat(35, 1)
        logical.fill_(191)
        logical[::2, 0] = 192
        if dual:
            logical[::2, 1] = 193
        coeff = weights.repeat(35, 1)
        job = peer.prefill(prompt, logical, coeff, mapping)
        actual = job.collect()
        expected = ref.repeat(35, 1)*.5
        if rows == 1:
            expected[1::2] = 0
        error = (actual-expected).norm()/expected.norm()
        assert error < .002
        mapping[192:] = 3
        empty = peer.prefill(prompt, logical, coeff, mapping)
        output = empty.collect()
        assert output.count_nonzero() == 0
        for epoch in (1,2,3,4,5):
            ids.fill_(191)
            if epoch < 3:
                ids[::2,0] = 192
                if dual:
                    ids[::2,1] = 193
            if epoch == 2:
                # Exercise both ends of the per-slot scratch buffer.
                ids[::2,9] = 192
                weights[::2,0] = .25
                weights[::2,9] = .25
            if epoch >= 4:
                # Dense local IDs, but only the last picks on even rows contribute.
                ids.fill_(192)
                weights.zero_()
                weights[:, ::2] = -0.
                if dual:
                    ids[:, 1::2] = 193
                if epoch == 4:
                    x[1::2] = float("nan")
                    weights[::2, 8] = 2.**-24
                    if dual:
                        weights[::2, 9] = 2.**-24
                else:
                    x.fill_(float("nan"))
            peer.start(x,ids,torch.cuda.current_stream(),weights,epoch)
            stream = torch.cuda.current_stream()
            stream.wait_event(peer.done)
            assert peer.flag.item() == epoch
            assert (guard.returned == 17).all()
            workers.main.check()
            if dual:
                workers.extra.check()
            if epoch < 3:
                error = (peer.returned-.5*ref).norm()/(.5*ref.norm())
                print("relative L2",error.item())
                assert error < .002
                if epoch == 1:
                    half_result = peer.returned.clone()
            elif epoch == 4:
                torch.testing.assert_close(peer.returned, half_result * 2.**-23, atol=0., rtol=1.e-5)
            else:
                assert peer.returned.count_nonzero() == 0
    finally:
        workers.close()


def gated_projection(x, parts, down=False):
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.ngram_codec import hadamard_rotate

    t, u, v = parts
    k, n = u.numel(), v.numel()
    weights = torch.empty((k, n), device=x.device, dtype=torch.half)
    ext.reconstruct(weights, t[0].cuda(), t.size(-1)/16, False, True)
    scaled = x * u.cuda()
    source = scaled.float()
    rotated = hadamard_rotate(source.view(-1, 128))
    inputs = rotated.half()
    vectors = inputs.view(-1, k)
    values = vectors.float() @ weights.float()
    if not down:
        values = values.half()
    values = values.float()
    result = hadamard_rotate(values.view(-1, 128))
    if not down:
        result = result.half()
    return result.view(-1, n) * v.cuda()


@pytest.mark.parametrize("width,inner,k", [(2048,512,8),(2560,640,10),(4096,2048,4)])
def test_gated_vulkan_packet(width, inner, k):
    from moemma.workers.vulkan.executor import Worker, VulkanPeer
    from moemma.providers import resolve
    from moemma.runtime.expert_spec import ExpertSpec

    g = torch.Generator()
    g.manual_seed(343)
    parts = []
    for left, right, bits in ((width,inner,3), (inner,width,2.5), (width,inner,3)):
        codes = torch.randint(-32768,32768,(1,left//16,right//16,int(bits*16)),generator=g,dtype=torch.int16)
        u = torch.randn((1,left), generator=g)
        v = torch.randn((1,right), generator=g) / left**.5
        parts.extend((codes, u.half(), v.half()))
    noise = torch.randn((4,width), generator=g)
    x = noise.to(device="cuda", dtype=torch.half)
    up = gated_projection(x, parts[:3])
    gate = gated_projection(x, parts[6:])
    active = torch.nn.functional.silu(gate.float()) * up.float()
    reference = gated_projection(active.half(), parts[3:6], down=True)
    spec = ExpertSpec(128,k,width,inner,("layer",),"silu","softmax","",0)
    worker = Worker(4, resolve("Vulkan0").device.selector, spec)
    try:
        peer = VulkanPeer(worker, 20, 1, 0., parts)
        ids = torch.full((4,k), -1, device=x.device, dtype=torch.long)
        weights = torch.full_like(ids, .5, dtype=torch.half)
        ids[::2, -1] = 20
        peer.start(x, ids, torch.cuda.current_stream(), weights, 1)
        stream = torch.cuda.current_stream()
        stream.wait_event(peer.done)
        reference[1::2] = 0
        delta = peer.returned - reference*.5
        error = delta.norm() / (.5 * reference.norm())
        assert error < .003, error.item()
    finally:
        worker.close()


def check_projections(peer, parts):
    from types import SimpleNamespace
    from moemma.runtime.expert_transfer import batch_probe

    tables = peer.expert_sources()
    for name, reference in (("u", parts[0]), ("d", parts[3])):
        size, addresses = tables[name]
        assert size == reference.nbytes
        out = torch.empty_like(reference, device="cuda")
        dst = torch.tensor([out.data_ptr()], device="cuda", dtype=torch.long)
        src = torch.tensor([addresses[0]], device="cuda", dtype=torch.long)
        shape = (0, size//1024, size//2, 1, 1, 1, 0, 0)
        promotion = SimpleNamespace(parts=[shape], destinations=dst)
        launch = batch_probe(promotion, src, 0, 0)
        launch()
        assert torch.equal(out.cpu(), reference)


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("name", ["Vulkan0", pytest.param("Vulkan1", marks=pytest.mark.skipif(
    os.getenv("MOEMMA_TEST_DUAL_VULKAN") != "1", reason="requires second Vulkan device"))])
def test_separate_experts_decode_verify_and_prompt(name, staged, monkeypatch, read_bitmap):
    from moemma.providers import resolve
    from moemma.workers.vulkan import shared
    from moemma.workers.vulkan.executor import Worker, VulkanPeer
    from moemma.providers.direct import Direct

    if staged:
        monkeypatch.setattr(shared, "share_results", lambda worker: None)
    worker = Worker(8, resolve(name).device.selector, expert_returns=True)
    try:
        g = torch.Generator()
        g.manual_seed(29)
        parts = []
        for k, n in ((768,4096), (4096,768)):
            parts.append(torch.randint(-32768,32768,(2,k//16,n//16,48),generator=g,dtype=torch.int16))
            parts.append(torch.ones((2,k), dtype=torch.half))
            parts.append(torch.full((2,n),k**-.5,dtype=torch.half))
        peer = VulkanPeer(worker, 20, 2, 16., parts)
        provider = Direct(peer)
        stream = torch.cuda.current_stream()
        x = torch.randn((8, 768), device="cuda", dtype=torch.half)
        ids = torch.full((8,10), -1, device=x.device, dtype=torch.long)
        ids[:,0] = 20
        ids[::2,9] = 21
        values = torch.ones_like(ids, dtype=torch.half)
        mapping = torch.full((22,), -1, device=x.device, dtype=torch.long)
        reference = peer.prefill(x, ids, values, mapping)
        expected = reference.collect()
        assert expected.norm() > 0
        masks = torch.full((8,), 1 << 20, dtype=torch.int32, device=x.device)
        masks[::2] |= 1 << 21
        for rows in (1, 8, 1, 8):
            frame = read_bitmap(provider, x[:rows], 20, 2, masks[:rows])
            assert frame.available.sum() == rows + (rows + 1) // 2
            vectors = torch.where(frame.available[:, :, None] != 0, frame.outputs, 0.)
            torch.testing.assert_close(vectors.sum(1), expected[:rows])
        frame = read_bitmap(provider, x, 20, 2, masks.zero_())
        assert not frame.available.any()
    finally:
        worker.close()
