"""util.DetBilinearSample: grid_sample with a deterministic backward.

Root cause covered: aten's grid_sampler_2d_backward_cuda accumulates
per-pixel gradients into source texels with atomicAdd; for a dense UV map
many pixels share texels, so two same-input backward runs get ~1-ulp-
different source gradients (measured 32/32 distinct grads over 32 runs).
In the tracker this lands on the texture parameter (`tex`) gradient and
breaks bit-reproducibility of the exported fits. The forward must stay
bit-identical to F.grid_sample(align_corners=False); the backward must be
exact (same bilinear weights) AND bit-reproducible.
"""

import hashlib

import pytest
import torch
import torch.nn.functional as F

import util

dev = 'cuda'


def h(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()[:16]


@pytest.mark.parametrize('out_size,src_size', [(512, 512), (256, 512), (128, 512)])
def test_forward_bitidentical(out_size, src_size):
    torch.manual_seed(0)
    src = torch.rand(1, 3, src_size, src_size, device=dev)
    grid = (torch.rand(1, out_size, out_size, 2, device=dev) * 2 - 1) * 1.05
    ref = F.grid_sample(src, grid, align_corners=False)
    got = util.DetBilinearSample.apply(src, grid)
    assert torch.equal(got, ref)


def test_backward_exact_edge_and_fractional():
    # Aten's exact align_corners=False semantics: xs = ((gx+1)*S-1)/2
    # (unclamped), OOB corners contribute nothing. The grids below make the
    # weights exactly 0/0.5 (powers of two), so expected grads are exact.
    torch.manual_seed(0)

    # case 1: 5x5 source, grid (0, 0) -> xs = ys = 2 exactly -> pure gather
    src = torch.rand(1, 1, 5, 5, device=dev, requires_grad=True)
    grid = torch.zeros(1, 1, 1, 2, device=dev)
    out = util.DetBilinearSample.apply(src, grid)
    assert torch.equal(out, src[0, 0, 2, 2].expand(1, 1, 1, 1))
    out.backward(torch.ones(1, 1, 1, 1, device=dev))
    expect = torch.zeros(1, 1, 5, 5, device=dev)
    expect[0, 0, 2, 2] = 1.0
    assert torch.equal(src.grad, expect)

    # case 2: grid (-1, 0) -> xs = -0.5 (OOB west corner dropped, the in-
    # bounds east corner gets exactly 0.5), ys = 2.
    src.grad = None
    grid = torch.tensor([[[[-1.0, 0.0]]]], device=dev)
    out = util.DetBilinearSample.apply(src, grid)
    assert torch.equal(out, 0.5 * src[0, 0, 2, 0].expand(1, 1, 1, 1))
    out.backward(torch.ones(1, 1, 1, 1, device=dev))
    expect = torch.zeros(1, 1, 5, 5, device=dev)
    expect[0, 0, 2, 0] = 0.5
    assert torch.equal(src.grad, expect)

    # case 3: 4x4 source, grid (0, 0) -> xs = ys = 1.5 -> 0.25 on each of
    # the four texels.
    src4 = torch.rand(1, 1, 4, 4, device=dev, requires_grad=True)
    out = util.DetBilinearSample.apply(src4, torch.zeros(1, 1, 1, 2, device=dev))
    out.backward(torch.ones(1, 1, 1, 1, device=dev))
    expect = torch.zeros(1, 1, 4, 4, device=dev)
    expect[0, 0, 1, 1] = expect[0, 0, 1, 2] = expect[0, 0, 2, 1] = expect[0, 0, 2, 2] = 0.25
    assert torch.equal(src4.grad, expect)


def test_backward_deterministic_same_input():
    # 512^2 output pixels sampling a 64^2 source: ~64 pixels per texel, so
    # the atomic race in aten's backward fires on every run. The
    # deterministic implementation must return bit-identical grads.
    torch.manual_seed(1)
    base = torch.rand(1, 3, 64, 64, device=dev)
    grid = torch.rand(1, 512, 512, 2, device=dev) * 2 - 1
    w = torch.rand(1, 3, 512, 512, device=dev) + 0.5

    def grad_once():
        src = base.clone().requires_grad_(True)
        img = util.DetBilinearSample.apply(src, grid)
        (img * w).sum().backward()
        return h(src.grad)

    g0 = grad_once()
    for _ in range(7):
        assert grad_once() == g0


def test_backward_matches_aten_and_conserves_mass():
    torch.manual_seed(2)
    src = torch.rand(1, 3, 64, 64, device=dev, requires_grad=True)
    # keep the grid in range (|g| <= 0.98 -> xs in [~4, ~60] for S=64) so
    # every pixel's four corner weights sum to 1 (boundary pixels leak mass)
    grid = (torch.rand(1, 512, 512, 2, device=dev) * 2 - 1) * 0.98
    w = torch.rand(1, 3, 512, 512, device=dev) + 0.5
    img = util.DetBilinearSample.apply(src, grid)
    g = w
    img.backward(g)
    mine = src.grad.clone()

    src.grad = None
    ref = F.grid_sample(src, grid, align_corners=False)
    ref.backward(g)
    refg = src.grad

    scale = refg.abs().max().item()
    assert (mine - refg).abs().max().item() <= 1e-4 * scale
    # mass conservation: the four corner weights sum to 1 per in-range pixel
    assert abs(mine.sum().item() - g.sum().item()) <= 1e-3 * g.abs().sum().item()


def test_compiled_region_and_cuda_graph():
    torch.manual_seed(3)
    src = torch.rand(1, 3, 64, 64, device=dev)
    grid = torch.rand(1, 128, 128, 2, device=dev) * 2 - 1

    # (a) inside torch.compile: forward + backward work. Inductor
    # re-lowers the forward body, so bit-equality with the eager
    # F.grid_sample is NOT guaranteed inside a compile region — and is
    # not what the tracker needs: the same compiled graph runs in both
    # the CG-ON and CG-OFF passes. What must hold: sub-ulp agreement
    # with eager, and bit-reproducibility of the compiled path itself.
    fn = torch.compile(lambda s, g: util.DetBilinearSample.apply(s, g))
    s = src.clone().requires_grad_(True)
    img = fn(s, grid)
    img.sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    ref = F.grid_sample(src, grid, align_corners=False)
    assert torch.allclose(img, ref, rtol=0.0, atol=1e-6)
    s2 = src.clone().requires_grad_(True)
    img2 = fn(s2, grid)
    assert torch.equal(img, img2)  # compiled path is bit-reproducible

    # (b) CUDA-graph capture of forward+backward: no data-dependent
    # allocations, replay re-executes deterministically.
    s = src.clone().requires_grad_(True)
    eager = util.DetBilinearSample.apply(s, grid)
    eager.sum().backward()
    eager_grad = s.grad.clone()

    static_src = src.clone().requires_grad_(True)
    static_grid = grid.clone()

    def body():
        img = util.DetBilinearSample.apply(static_src, static_grid)
        img.sum().backward()

    # At capture time static_src.grad must EXIST (pre-created zero buffer):
    # autograd's AccumulateGrad then bakes an in-place `add_` into that
    # fixed buffer, so every replay accumulates into it. Zero it before
    # each replay -> replay result == one fresh backward, bit-identical.
    static_src.grad = torch.zeros_like(src)
    body()  # warmup on the static buffers
    static_src.grad.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_src.grad, eager_grad)  # same input -> same grad
    # the graph bakes the grad buffer pointer in: replays keep writing into
    # the same storage, so zero between replays and track it directly.
    grad_buf = static_src.grad
    static_grid.copy_(torch.rand(1, 128, 128, 2, device=dev) * 2 - 1)
    static_src.grad.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert not torch.equal(grad_buf, eager_grad)  # changed input -> new grad
    s2 = src.clone().requires_grad_(True)
    util.DetBilinearSample.apply(s2, static_grid).sum().backward()
    assert torch.equal(grad_buf, s2.grad)  # replay == eager, bit-identical


def test_renderer_tex_path_deterministic(renderer):
    # Pipeline-level proof: same albedos/camera twice -> bit-identical
    # albedos gradients through the real renderer (rasterize + dense tail).
    from pytorch3d.renderer import PerspectiveCameras
    from pytorch3d.io import load_obj

    verts, _, _ = load_obj('data/head_template_mesh.obj')
    verts = verts.to(dev).float()[None]
    cameras = PerspectiveCameras(
        device=dev,
        focal_length=torch.tensor([[9.5]], device=dev),
        principal_point=torch.tensor([[0.0, 0.0]], device=dev),
        R=torch.eye(3, device=dev)[None],
        T=torch.tensor([[0.0, -1.47, 2.0]], device=dev),
        image_size=torch.tensor([[512, 512]], device=dev),
    )
    torch.manual_seed(4)
    base = torch.rand(1, 3, 512, 512, device=dev)
    lights = torch.zeros(1, 9, 3, device=dev)
    lights[:, 0] = 1.0
    w = torch.rand(1, 3, 512, 512, device=dev) + 0.5

    def grad_once():
        albedos = base.clone().requires_grad_(True)
        ops = renderer(verts, albedos, lights, cameras)
        (ops['images'] * w).sum().backward()
        return h(albedos.grad)

    g0 = grad_once()
    for _ in range(3):
        assert grad_once() == g0
