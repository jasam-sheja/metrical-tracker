"""util: cached helpers, Gaussian pyramid, face_vertices, extra faces, losses."""

import torch

import util


def test_scale_lmks_values_and_cache():
    lmks = torch.tensor([[10.0, 20.0]], device="cuda")
    out, out_t = util.scale_lmks(lmks, lmks, (40, 80))
    # scale by (1/w, 1/h) = (1/80, 1/40)
    assert torch.allclose(out, torch.tensor([[0.125, 0.5]], device="cuda"))
    assert torch.allclose(out_t, torch.tensor([[0.125, 0.5]], device="cuda"))
    assert (40, 80, lmks.device) in util._LMK_SIZE_CACHE
    # second call reuses the cached tensor
    size_before = util._LMK_SIZE_CACHE[(40, 80, lmks.device)]
    util.scale_lmks(lmks, lmks, (40, 80))
    assert util._LMK_SIZE_CACHE[(40, 80, lmks.device)] is size_before


def test_get_aspect_ratio():
    landscape = torch.zeros(1, 3, 320, 640, device="cuda")
    ar = util.get_aspect_ratio(landscape)
    assert torch.allclose(ar, torch.tensor([[0.5, 1.0]], device="cuda"))

    portrait = torch.zeros(1, 3, 640, 320, device="cuda")
    ar2 = util.get_aspect_ratio(portrait)
    assert torch.allclose(ar2, torch.tensor([[1.0, 0.5]], device="cuda"))

    square = torch.zeros(1, 3, 512, 512, device="cuda")
    ar3 = util.get_aspect_ratio(square)
    assert torch.allclose(ar3, torch.tensor([[1.0, 1.0]], device="cuda"))

    assert util._ASPECT_RATIO_CACHE[(320, 640)] is ar


def test_gaussian_pyramid_levels_and_order():
    # as the tracker calls it: absolute [H, W] sizes (scales are expanded to
    # pyramid_size * scale before the call)
    img = torch.randn(1, 3, 64, 64, device="cuda")
    pyr = util.get_gaussian_pyramid
    pyr = util.get_gaussian_pyramid([([64, 64], 5), ([32, 32], 3)], img, kernel_size=5, sigma=2.0)
    assert len(pyr) == 2
    (img0, it0, size0, raw0), (img1, it1, size1, raw1) = pyr
    assert img0.shape == (1, 3, 64, 64) and it0 == 5
    assert img1.shape == (1, 3, 32, 32) and it1 == 3
    # downsampled level is a blurred resize, not the raw input
    assert not torch.allclose(img1, img0[:, :, :32, :32])


def test_face_vertices_matches_gather():
    v = torch.randn(2, 7, 3, device="cuda")
    f = torch.tensor([[[0, 1, 2], [3, 4, 5]], [[1, 2, 3], [4, 5, 6]]], device="cuda")
    out = util.face_vertices(v, f)
    assert out.shape == (2, 2, 3, 3)
    for b in range(2):
        ref = v[b].view(7, 3)[f[b].view(-1)].view(2, 3, 3)
        assert torch.equal(out[b], ref)


def test_get_flame_extra_faces_cached():
    f1 = util.get_flame_extra_faces()
    f2 = util.get_flame_extra_faces()
    assert f1 is f2  # lazy, built once
    assert f1.shape == (1, 30, 3)
    assert f1.device.type == "cuda"
    assert f1.dtype == torch.int64


def test_round_up_to_odd():
    assert util.round_up_to_odd(6.1) == 7
    assert util.round_up_to_odd(5.0) == 5
    assert util.round_up_to_odd(4.0) == 5


def test_lmk_loss_manual():
    opt = torch.tensor([[[10.0, 0.0], [0.0, 20.0], [5.0, 5.0]]], device="cuda")
    tgt = torch.zeros_like(opt)
    mask = torch.ones(1, 3, 2, device="cuda")
    mask[0, 1, 0] = 0.0
    loss = util.lmk_loss(opt, tgt, (10, 20), mask)
    scaled = opt * torch.tensor([1.0 / 20, 1.0 / 10], device="cuda")
    expected = (scaled**2 * mask).mean()
    assert torch.allclose(loss, expected)


def test_pixel_loss_manual():
    torch.manual_seed(0)
    opt = torch.rand(1, 3, 8, 8, device="cuda")
    tgt = torch.rand(1, 3, 8, 8, device="cuda")
    mask = torch.zeros(1, 1, 8, 8, device="cuda")
    mask[0, 0, :4, :] = 1.0
    loss = util.pixel_loss(opt, tgt, mask)
    expected = ((opt - tgt).abs() * mask).sum() / (mask[:, :1] > 0).float().sum()
    assert torch.allclose(loss, expected, atol=1e-6)

    loss_nomask = util.pixel_loss(opt, tgt)
    expected_nomask = (opt - tgt).abs().sum() / (8 * 8)
    assert torch.allclose(loss_nomask, expected_nomask, atol=1e-6)
