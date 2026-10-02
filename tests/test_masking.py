"""Masking: static vertex-mask buffers match on-the-fly construction and keep
the expected one-hot structure."""

import numpy as np
import pytest
import torch

from masking import Masking

NUM_VERTS = 5023


@pytest.fixture(scope="module")
def masking():
    return Masking()


def test_vertex_buffers_shape(masking):
    for name in (
        "mask_face",
        "mask_rendering",
        "mask_depth",
        "mask_eyes_rendering",
        "mask_eyes_region_rendering",
    ):
        assert getattr(masking, name).shape == (1, NUM_VERTS, 3)


def test_face_and_rendering_masks_onehot(masking):
    for name, ids in (
        ("mask_face", masking.get_mask_face()),
        (
            "mask_rendering",
            np.unique(
                np.concatenate([masking.get_mask_face(), masking.get_mask_eyes()])
            ),
        ),
    ):
        buf = getattr(masking, name)
        assert torch.equal(buf, (buf > 0).float())  # strictly 0/1
        assert int((buf[:, :, 0] > 0).sum()) == len(ids)


def test_rendering_mask_matches_on_the_fly(masking):
    ids = np.unique(
        np.concatenate(
            [masking.masks.face, masking.masks.left_eyeball, masking.masks.right_eyeball]
        )
    )
    expected = torch.zeros(1, NUM_VERTS, 3)
    expected[:, ids] = 1.0
    assert torch.equal(masking.get_mask_rendering(), expected)


def test_depth_mask_zeros_boundary_and_ears(masking):
    zeros = set(
        np.unique(
            np.concatenate(
                [masking.masks.boundary, masking.masks.left_ear, masking.masks.right_ear]
            )
        ).tolist()
    )
    m0 = masking.get_mask_depth()[0, :, 0].cpu().numpy()
    for i in range(NUM_VERTS):
        expected = 0.0 if i in zeros else 1.0
        assert m0[i] == expected, f"vertex {i}"


def test_triangle_mask_face(masking):
    # triangles whose 3 vertices are all in the color (face) mask
    t = masking.get_triangle_face_mask()
    f = masking.faces.cpu().numpy()  # (F, 3)
    color = set(masking.get_color_mask().tolist())
    assert len(t) > 0
    for ti in t:
        assert set(f[int(ti)].tolist()) <= color
