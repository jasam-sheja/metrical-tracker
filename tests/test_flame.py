"""FLAME 3DMM: buffer layout, forward shapes, batch consistency, actor textures."""

import numpy as np
import pytest
import torch
from pytorch3d.transforms import matrix_to_rotation_6d

NUM_VERTS = 5023


def test_i6d_buffer_is_identity(flame):
    assert flame.I6D.shape == (1, 6)
    expected = matrix_to_rotation_6d(torch.eye(3, device="cuda")[None])
    assert torch.allclose(flame.I6D, expected)
    # cached buffer, not rebuilt per forward
    flame(torch.zeros(1, 300, device='cuda'), torch.eye(3, device='cuda')[None])
    assert flame.I6D.shape == (1, 6)


def test_zero_pose_gives_template(flame):
    v, _, _ = flame(torch.zeros(1, 300, device='cuda'), torch.eye(3, device='cuda')[None])
    assert torch.allclose(v[0], flame.v_template, atol=1e-5)


def test_forward_shapes_and_batch_consistency(flame):
    v1, l1, m1 = flame(torch.zeros(1, 300, device='cuda'), torch.eye(3, device='cuda')[None])
    assert v1.shape == (1, NUM_VERTS, 3)
    assert l1.shape == (1, 68, 3)
    assert m1.shape[0] == 1 and m1.shape[2] == 3

    v2, l2, m2 = flame(torch.zeros(2, 300, device='cuda'), torch.eye(3, device='cuda')[None].expand(2, -1, -1))
    assert torch.allclose(v1, v2[:1], atol=1e-6)
    assert torch.allclose(l1, l2[:1], atol=1e-6)
    assert torch.allclose(m1, m2[:1], atol=1e-6)


def test_eyelid_params_move_only_lid_vertices(flame):
    R = torch.eye(3, device='cuda')[None]
    v0, _, _ = flame(torch.zeros(1, 300, device='cuda'), R)
    v1, _, _ = flame(torch.zeros(1, 300, device='cuda'), R, eyelid_params=torch.tensor([[0.5, 0.0]], device='cuda'))
    assert not torch.allclose(v0, v1)
    moved = (v1[0] - v0[0]).abs().sum(-1) > 0
    expected_moved = flame.l_eyelid[0].abs().sum(-1) > 0
    assert torch.equal(moved, expected_moved)


def test_flametex_pca_path(config):
    from flame.FLAME import FLAMETex
    torch.manual_seed(0)
    tex = FLAMETex(config).to('cuda')
    texcode = torch.randn(1, config.tex_params, device='cuda')
    out = tex(texcode)
    assert out.shape == (1, 3, 512, 512)
    # random PCA codes legitimately push the texture out of [0, 1] (no clamping)
    assert torch.isfinite(out).all()
    assert tex.texture is None


def test_flametex_actor_texture_swap(config, tmp_path):
    from flame.FLAME import FLAMETex
    torch.manual_seed(0)
    tex = FLAMETex(config).to('cuda')
    texcode = torch.randn(1, config.tex_params, device='cuda')
    pca_out = tex(texcode)

    actor = tmp_path / 'actor'
    actor.mkdir()
    rng = np.random.default_rng(0)
    png = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    from PIL import Image
    Image.fromarray(png).save(str(actor / 'texture.png'))  # channel-neutral write

    tex.set_actor(str(actor))
    assert tex.texture is not None
    out = tex(texcode)
    assert out.shape == (1, 3, 512, 512)
    # actor path: no channel flip, just RGB / 255 at 512 (identity resize)
    expected = torch.from_numpy(png).permute(2, 0, 1)[None, :3].float().cuda() / 255.0
    assert torch.allclose(out[0], expected[0], atol=1e-5)

    # switching to an actor without texture.png falls back to the PCA path
    empty = tmp_path / 'empty_actor'
    empty.mkdir()
    tex.set_actor(str(empty))
    assert tex.texture is None
    assert torch.allclose(tex(texcode), pca_out, atol=1e-6)
