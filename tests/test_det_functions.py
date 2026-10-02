"""util.DetSHLighting + util.DetFaceVertices: deterministic-backward fixes.

Root causes covered (see .bench/scratch/cudagraph/NOTES_det.md):
- DetSHLighting: inside the compiled _dense_tail region the inductor-fused
  3*H*W -> 27 SH-coefficient reduction is a scheduling race (probe9: at
  fit0-L0-p1 the `sh` param is the ONLY diverging gradient). The fix
  replaces the backward with a cuBLAS bmm (deterministic by construction).
- DetFaceVertices: face_vertices' index_add backward is a racy atomicAdd
  scatter on duplicate vertex indices (the differentiable face_vertices_ndc
  gather — the only photometric path into the NDC vertices -> flame params).
  The fix is a precomputed per-vertex (face, corner) gather + masked sum
  (static topology, fixed ascending-face order).
- DetFragmentInterp: the barycentric-gather backward of
  tracker_rasterizer._interp_fragments is an index_add atomicAdd scatter into
  (face, corner) slots (~26 pixels/slot at 512^2 + all background pixels
  routed to face 0) -> rare 1-ulp flips in the ndc-slot grads (source #7).
  The fix is a tie-free-key argsort + fp64 two-level row scan + unique
  per-slot writes (deterministic by construction, CUDA-graph-safe).

For all: the forward must stay BIT-IDENTICAL to the eager op, and the
backward must be bit-reproducible on identical inputs — eager, inside a
torch.compile region, and under CUDA-graph capture/replay.
"""

import hashlib

import pytest
import torch
import torch.nn.functional as F

import util
from renderer import sh_lighting

dev = 'cuda'


def h(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------- SH path

def _sh_inputs(H=128, W=128, seed=0):
    torch.manual_seed(seed)
    # normals as the renderer sees them: per-pixel 3-vectors (detached source)
    N = torch.rand(1, 3, H, W, device=dev) * 2 - 1
    N = F.normalize(N, dim=1)
    sh_coeff = torch.randn(1, 9, 3, device=dev)
    constant_factor = torch.rand(9, device=dev) * 2 + 0.5
    albedo = torch.rand(1, 3, H, W, device=dev)
    return N, sh_coeff, constant_factor, albedo


def test_sh_forward_bitidentical():
    N, sh_coeff, cf, _ = _sh_inputs()
    ref = sh_lighting(N, sh_coeff, cf)
    got = util.DetSHLighting.apply(N, sh_coeff, cf)
    assert torch.equal(got, ref)


def test_sh_backward_matches_reference():
    N, sh_coeff, cf, albedo = _sh_inputs()
    N64 = N.double().cpu()
    sh64 = torch.stack([
        N64[:, 0] * 0. + 1., N64[:, 0], N64[:, 1],
        N64[:, 2], N64[:, 0] * N64[:, 1], N64[:, 0] * N64[:, 2],
        N64[:, 1] * N64[:, 2], N64[:, 0] ** 2 - N64[:, 1] ** 2,
        3 * (N64[:, 2] ** 2) - 1
    ], 1) * cf.double().cpu()[None, :, None, None]
    s = sh_coeff.clone().requires_grad_(True)
    shading = util.DetSHLighting.apply(N, s, cf)
    # upstream gradient is `albedo` (the multiply before .sum())
    (shading * albedo).sum().backward()
    a64 = albedo.double().cpu()
    ref = torch.einsum('bihw,bchw->bic', sh64, a64)
    # fp32 bmm over H*W terms vs the fp64 reference: relative tolerance
    assert torch.allclose(s.grad.double().cpu(), ref, rtol=1e-4, atol=1e-5)


def test_sh_backward_deterministic_eager():
    N, sh_coeff, cf, albedo = _sh_inputs()

    def grad_once():
        s = sh_coeff.clone().requires_grad_(True)
        shading = util.DetSHLighting.apply(N, s, cf)
        (shading * albedo).sum().backward()
        return h(s.grad)

    g0 = grad_once()
    for _ in range(16):
        assert grad_once() == g0


def test_sh_backward_deterministic_compiled():
    # The production context: the Function lives INSIDE a compiled region
    # (renderer._dense_tail) and the reduction backward was the race site.
    N, sh_coeff, cf, albedo = _sh_inputs()
    alpha = torch.rand(1, 3, N.shape[2], N.shape[3], device=dev)

    def tail(n, s, cf, albedo, alpha):
        shading = util.DetSHLighting.apply(n, s, cf)
        return (albedo * shading * alpha).sum()

    fn = torch.compile(tail)

    def grad_once():
        s = sh_coeff.clone().requires_grad_(True)
        fn(N, s, cf, albedo, alpha).backward()
        return h(s.grad)

    g0 = grad_once()
    for _ in range(8):
        assert grad_once() == g0
    # and sub-ulp against the eager path (inductor re-lowers the forward)
    s = sh_coeff.clone().requires_grad_(True)
    ref = (albedo * util.DetSHLighting.apply(N, s, cf) * alpha).sum()
    ref.backward()
    s2 = sh_coeff.clone().requires_grad_(True)
    fn(N, s2, cf, albedo, alpha).backward()
    # both paths run the bmm backward (inductor keeps the Function opaque);
    # only the (re-lowered) forward rounding differs -> relative tolerance
    assert torch.allclose(s2.grad, s.grad, rtol=1e-4, atol=1e-5)


def test_sh_cuda_graph():
    N, sh_coeff, cf, albedo = _sh_inputs(H=64, W=64)
    alpha = torch.rand(1, 3, 64, 64, device=dev)
    static_coeff = sh_coeff.clone().requires_grad_(True)
    static_alpha = alpha.clone()
    static_albedo = albedo.clone()

    def body():
        shading = util.DetSHLighting.apply(N, static_coeff, cf)
        (static_albedo * shading * static_alpha).sum().backward()

    static_coeff.grad = torch.zeros_like(sh_coeff)  # AccumulateGrad target
    body()  # warmup (compiles nothing, but exercises the kernels)
    static_coeff.grad.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    g.replay()
    torch.cuda.synchronize()
    # fresh eager reference on the same inputs
    s = sh_coeff.clone().requires_grad_(True)
    (albedo * util.DetSHLighting.apply(N, s, cf) * alpha).sum().backward()
    assert torch.equal(static_coeff.grad, s.grad)  # replay == eager, bit-exact
    # changed input -> changed grad, still bit-exact vs eager
    static_alpha.copy_(torch.rand(1, 3, 64, 64, device=dev))
    static_coeff.grad.zero_()
    g.replay()
    torch.cuda.synchronize()
    s2 = sh_coeff.clone().requires_grad_(True)
    (albedo * util.DetSHLighting.apply(N, s2, cf) * static_alpha).sum().backward()
    assert torch.equal(static_coeff.grad, s2.grad)


# ------------------------------------------------------- face-vertices path

def _fv_mesh(renderer):
    """Real template topology: (verts (1,V,3), faces (1,F,3), vert_contrib)."""
    from pytorch3d.io import load_obj
    verts, _, _ = load_obj('data/head_template_mesh.obj')
    verts = verts.to(dev).float()[None]
    faces = renderer.faces  # (1, F, 3)
    return verts, faces, renderer.vert_contrib


def test_fv_forward_bitidentical(renderer):
    verts, faces, vc = _fv_mesh(renderer)
    ref = util.face_vertices(verts, faces)
    got = util.DetFaceVertices.apply(verts, faces, vc)
    assert torch.equal(got, ref)


def test_fv_vert_contrib_exact(renderer):
    """The precomputed (face*3+corner) list must reproduce an exact fp64
    reference accumulation of grad_fv into the vertices (catches a wrong
    corner lookup or a dropped/duplicated contribution)."""
    _, faces, vc = _fv_mesh(renderer)
    F_ = faces.shape[1]
    assert int((vc >= 0).sum()) == F_ * 3  # every (face, corner) exactly once
    torch.manual_seed(1)
    grad_fv = torch.rand(1, F_, 3, 3, device=dev)
    s = torch.zeros(1, vc.shape[0], 3, device=dev, requires_grad=True)
    util.DetFaceVertices.apply(s, faces, vc).backward(grad_fv)
    g64 = grad_fv[0].double().cpu()
    f = faces[0].cpu()
    ref = torch.zeros(vc.shape[0], 3, dtype=torch.float64)  # per-vertex
    for fi in range(f.shape[0]):
        for c in range(3):
            ref[int(f[fi, c])] += g64[fi, c]
    # fp32 sum of ~7 terms (values ~4): atol well above a few ulp, far below
    # any O(1) structural error this test exists to catch.
    assert torch.allclose(s.grad[0].double().cpu(), ref, rtol=0.0, atol=1e-5)


def test_fv_backward_deterministic_eager(renderer):
    _, faces, vc = _fv_mesh(renderer)
    torch.manual_seed(2)
    grad_fv = torch.rand(1, faces.shape[1], 3, 3, device=dev)

    def grad_once():
        s = torch.zeros(1, vc.shape[0], 3, device=dev, requires_grad=True)
        util.DetFaceVertices.apply(s, faces, vc).backward(grad_fv)
        return h(s.grad)

    g0 = grad_once()
    for _ in range(16):
        assert grad_once() == g0


def test_fv_backward_deterministic_compiled(renderer):
    _, faces, vc = _fv_mesh(renderer)
    torch.manual_seed(3)
    grad_fv = torch.rand(1, faces.shape[1], 3, 3, device=dev)

    def gather(v, f, vc):
        fv = util.DetFaceVertices.apply(v, f, vc)
        return (fv * grad_fv).sum()

    fn = torch.compile(gather)

    def grad_once():
        s = torch.zeros(1, vc.shape[0], 3, device=dev, requires_grad=True)
        fn(s, faces, vc).backward()
        return h(s.grad)

    g0 = grad_once()
    for _ in range(8):
        assert grad_once() == g0
    s = torch.zeros(1, vc.shape[0], 3, device=dev, requires_grad=True)
    (util.DetFaceVertices.apply(s, faces, vc) * grad_fv).sum().backward()
    s2 = torch.zeros(1, vc.shape[0], 3, device=dev, requires_grad=True)
    fn(s2, faces, vc).backward()
    # inductor re-lowers this small backward into ONE fused triton kernel
    # (fixed-order single-block tree sum, no atomics — deterministic by
    # construction); its reduction order differs from the eager aten sum by
    # <=1 ulp on multi-face vertices, so compare with a small tolerance.
    assert torch.allclose(s2.grad, s.grad, rtol=1e-5, atol=1e-5)


def test_fv_cuda_graph(renderer):
    _, faces, vc = _fv_mesh(renderer)
    V = vc.shape[0]
    torch.manual_seed(4)
    g1 = torch.rand(1, faces.shape[1], 3, 3, device=dev)
    static_v = torch.zeros(1, V, 3, device=dev, requires_grad=True)
    static_g = g1.clone()

    def body():
        fv = util.DetFaceVertices.apply(static_v, faces, vc)
        (fv * static_g).sum().backward()

    static_v.grad = torch.zeros_like(static_v)  # AccumulateGrad target
    body()  # warmup
    static_v.grad.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    g.replay()
    torch.cuda.synchronize()
    s = torch.zeros(1, V, 3, device=dev, requires_grad=True)
    (util.DetFaceVertices.apply(s, faces, vc) * g1).sum().backward()
    assert torch.equal(static_v.grad, s.grad)  # replay == eager, bit-exact
    # changed input -> changed grad, still bit-exact vs eager
    static_g.copy_(torch.rand(1, faces.shape[1], 3, 3, device=dev))
    static_v.grad.zero_()
    g.replay()
    torch.cuda.synchronize()
    s2 = torch.zeros(1, V, 3, device=dev, requires_grad=True)
    (util.DetFaceVertices.apply(s2, faces, vc) * static_g).sum().backward()
    assert torch.equal(static_v.grad, s2.grad)


# --------------------------------------------------- fragment-interp path

def _frag_inputs(S=128, nf=256, seed=0, cover=0.6):
    """Synthetic fragments with the production contention profile: `cover`
    fraction of pixels covered by scattered face ids (many pixels per face
    -> the gather-backward atomic contention), bary in [0, 1] per corner,
    D = 11 channels (uv 2, ndc 3, nrm 3, msk 3)."""
    torch.manual_seed(seed)
    Np = S * S
    p2f = torch.full((1, S, S, 1), -1, dtype=torch.int64, device=dev)
    idx = torch.randperm(Np, device=dev)[: int(cover * Np)]
    p2f.view(-1)[idx] = torch.randint(0, nf, (idx.numel(),), device=dev)
    bary = torch.rand(1, S, S, 1, 3, device=dev)
    bary = bary / bary.sum(-1, keepdim=True)
    attrs = torch.cat([
        torch.rand(1, nf, 3, 2, device=dev),
        torch.rand(1, nf, 3, 3, device=dev) * 2 - 1,
        F.normalize(torch.randn(1, nf, 3, 3, device=dev), dim=-1),
        (torch.rand(1, nf, 3, 3, device=dev) > 0.5).float(),
    ], -1)
    return attrs, bary, p2f


def _old_frag_interp(attributes, bary_coords, pix_to_face):
    """Pre-fix core of tracker_rasterizer._interp_fragments (op-for-op,
    atomic gather backward) — the forward bit-identity reference."""
    B, F, _, D = attributes.shape
    N, H, W, K, _ = bary_coords.shape
    attributes = attributes.view(B * F, 3, D)
    pix_to_face = pix_to_face.clamp(min=0)
    idx = pix_to_face.view(N * H * W * K, 1, 1).expand(N * H * W * K, 3, D)
    pfv = attributes.gather(0, idx).view(N, H, W, K, 3, D)
    return (bary_coords[..., None] * pfv).sum(dim=-2)


def test_frag_forward_bitidentical():
    for S in (64, 128):
        attrs, bary, p2f = _frag_inputs(S=S)
        assert torch.equal(
            util.DetFragmentInterp.apply(attrs, bary, p2f),
            _old_frag_interp(attrs, bary, p2f),
        )


def test_frag_backward_matches_reference():
    # The new backward IS the fp64 fixed-order segment sum + one fp32
    # cast: it must land within a few fp32 ulp of the exact fp64 reference.
    # (The old atomic backward wanders ~sqrt(N) ulp at this contention —
    # that is the race being removed, see probe12/probe13.)
    attrs, bary, p2f = _frag_inputs(S=128, seed=7)
    D, nf = attrs.shape[3], attrs.shape[1]
    g = torch.randn(1, 128, 128, 1, D, device=dev) * 1e-3
    a = attrs.clone().requires_grad_(True)
    util.DetFragmentInterp.apply(a, bary, p2f).backward(g)
    Np = 128 * 128
    b2 = bary.view(Np, 3).double()
    g2 = g.view(Np, D).double()
    contrib = (b2.unsqueeze(2) * g2.unsqueeze(1)).view(3 * Np, D)
    # clamp like the Function: background pixels (-1) route to face 0's
    # slots in both paths (production zero-masks their grad; here it does
    # not matter — the reference must route them the same way).
    slot = (p2f.clamp(min=0).view(Np, 1) * 3
            + torch.arange(3, dtype=torch.int64, device=dev)).view(-1)
    ref = torch.zeros(nf * 3, D, device=dev, dtype=torch.float64)
    ref.index_add_(0, slot, contrib)
    got = a.grad.view(nf * 3, D).double()
    scale = ref.abs().max().item()
    tol = 4 * torch.finfo(torch.float32).eps * max(scale, 1e-8)
    assert (got - ref).abs().max().item() <= tol


def test_frag_backward_deterministic_eager():
    attrs, bary, p2f = _frag_inputs(S=128, seed=8)
    g = torch.randn(1, 128, 128, 1, attrs.shape[3], device=dev) * 1e-3

    def grad_once():
        a = attrs.clone().requires_grad_(True)
        util.DetFragmentInterp.apply(a, bary, p2f).backward(g)
        return h(a.grad)

    g0 = grad_once()
    for _ in range(16):
        assert grad_once() == g0


def test_frag_backward_deterministic_compiled():
    # Production context: the Function lives INSIDE the compiled
    # _interp_fragments region (tracker_rasterizer).
    attrs, bary, p2f = _frag_inputs(S=128, seed=9)
    w = torch.rand(1, 128, 128, 1, attrs.shape[3], device=dev)

    def tail(a, b, p, w):
        pv = util.DetFragmentInterp.apply(a, b, p)
        return (pv * w).sum()

    fn = torch.compile(tail)

    def grad_once():
        a = attrs.clone().requires_grad_(True)
        fn(a, bary, p2f, w).backward()
        return h(a.grad)

    g0 = grad_once()
    for _ in range(8):
        assert grad_once() == g0
    a = attrs.clone().requires_grad_(True)
    (util.DetFragmentInterp.apply(a, bary, p2f) * w).sum().backward()
    a2 = attrs.clone().requires_grad_(True)
    fn(a2, bary, p2f, w).backward()
    assert torch.allclose(a2.grad, a.grad, rtol=0.0, atol=1e-5)


def test_frag_cuda_graph():
    attrs, bary, p2f = _frag_inputs(S=64, seed=10)
    g = torch.rand(1, 64, 64, 1, attrs.shape[3], device=dev)
    static_a = attrs.clone().requires_grad_(True)
    static_g = g.clone()

    def body():
        pv = util.DetFragmentInterp.apply(static_a, bary, p2f)
        (pv * static_g).sum().backward()

    static_a.grad = torch.zeros_like(static_a)  # AccumulateGrad target
    body()  # warmup
    static_a.grad.zero_()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        body()
    cg.replay()
    torch.cuda.synchronize()
    a = attrs.clone().requires_grad_(True)
    (util.DetFragmentInterp.apply(a, bary, p2f) * g).sum().backward()
    assert torch.equal(static_a.grad, a.grad)  # replay == eager, bit-exact
    # changed input -> changed grad, still bit-exact vs eager
    static_g.copy_(torch.rand(1, 64, 64, 1, attrs.shape[3], device=dev))
    static_a.grad.zero_()
    cg.replay()
    torch.cuda.synchronize()
    a2 = attrs.clone().requires_grad_(True)
    (util.DetFragmentInterp.apply(a2, bary, p2f) * static_g).sum().backward()
    assert torch.equal(static_a.grad, a2.grad)


def test_renderer_full_backward_deterministic(renderer):
    # Pipeline-level proof: albedo, sh AND vertices gradients all
    # bit-reproducible through the real renderer (rasterize + dense tail).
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
    torch.manual_seed(5)
    base = torch.rand(1, 3, 512, 512, device=dev)
    sh0 = torch.randn(1, 9, 3, device=dev)
    v0 = verts.clone()
    w = torch.rand(1, 3, 512, 512, device=dev) + 0.5

    def grad_once():
        albedos = base.clone().requires_grad_(True)
        sh = sh0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        ops = renderer(v, albedos, sh, cameras)
        # ops['images'] alone has NO differentiable vertex path (rasterized
        # albedo/shading are geometry-detached). The tracker's vertex path is
        # the geometry branch (tracker.py L693-695): position_images is the
        # grid of F.grid_sample(target, grid); the target (flipped) is
        # detached, so only the (deterministic) grid gradient reaches the
        # vertices via DetFragmentInterp -> DetFaceVertices.
        grid = ops['position_images'].permute(0, 2, 3, 1)[:, :, :, :2]
        target = w.flip(-1)
        sampled = F.grid_sample(target, grid, align_corners=False)
        (ops['images'] * w + sampled).sum().backward()
        return h(albedos.grad), h(sh.grad), h(v.grad)

    g0 = grad_once()
    for _ in range(3):
        assert grad_once() == g0
