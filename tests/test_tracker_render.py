"""Tracker.render_shape regression: load_obj (p3d 0.7.8) returns a Faces
object with a 2-D verts_idx (9976, 3). Batching it must use
expand(B, -1, -1); expand(B, 1, 1) raises a size-mismatch error
(crashed the keyframe checkpoint path with View.SHAPE).
"""

from copy import deepcopy

import pytest
import torch
from pytorch3d.io import load_obj
from pytorch3d.renderer import PerspectiveCameras


@pytest.fixture(scope="session")
def tracker(config, tmp_path_factory):
    from tracker import Tracker
    cfg = deepcopy(config)
    cfg.save_folder = str(tmp_path_factory.mktemp('tracker-out')) + '/'
    cfg.actor = str(tmp_path_factory.mktemp('actor'))
    t = Tracker(cfg, device='cuda:0', share_models=False)
    # render_shape rasterizes with self.cameras; point it at a real camera
    t.cameras = PerspectiveCameras(
        device='cuda',
        focal_length=torch.tensor([[9.5]], device='cuda'),
        principal_point=torch.tensor([[0.0, 0.0]], device='cuda'),
        R=torch.eye(3, device='cuda')[None],
        T=torch.tensor([[0.0, -1.47, 2.0]], device='cuda'),
        image_size=torch.tensor([[512, 512]], device='cuda'),
    )
    return t


def test_faces_verts_idx_is_2d():
    faces = load_obj('data/head_template_mesh.obj')[1]
    assert faces.verts_idx.dim() == 2
    assert faces.verts_idx.shape == (9976, 3)
    # the pattern render_shape must use
    out = faces.verts_idx.to('cuda')[None].expand(3, -1, -1)
    assert out.shape == (3, 9976, 3)


def test_render_shape(tracker):
    verts, _, _ = load_obj('data/head_template_mesh.obj')
    vertices = verts.to('cuda').float()[None]

    out = tracker.render_shape(vertices, white=False)
    assert out.shape == (1, 3, 512, 512)
    assert out.min() >= 0.0 and out.max() <= 1.0
    # the head renders: a solid chunk of non-background pixels.
    # (min |out-1| must be 0: the soft-rasterizer boundary blends exactly
    # into the white background, so count strongly non-bg pixels instead)
    assert ((out[0].abs() - 1.0).abs() > 1e-3).sum() > 10_000

    out_b2 = tracker.render_shape(vertices.expand(2, -1, -1), white=True)
    assert out_b2.shape == (2, 3, 512, 512)
