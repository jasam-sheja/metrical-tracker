"""TrackerRasterizer: fresh interpolation matches the reference math, and the
stale-fragment cache is only refreshed on reset()."""

import pytest
import torch
from pytorch3d.io import load_obj
from pytorch3d.renderer import PerspectiveCameras
from pytorch3d.structures import Meshes

from tracker_rasterizer import TrackerRasterizer


def _mesh_and_camera(size=(64, 64)):
    verts, faces, _ = load_obj('data/head_template_mesh.obj')
    meshes = Meshes(verts=[verts.to('cuda') + 0.0], faces=[faces.verts_idx.to('cuda')])
    # the head template is centered at (0, ~1.47, ~0); frame it with T and focal.
    # NDC-regime camera (in_ndc=True default): fl=9.5 puts the head's x-extent
    # at +-0.67 NDC at z_view=1.5, i.e. a solid portion of the 64x64 frame.
    cameras = PerspectiveCameras(
        device='cuda',
        focal_length=torch.tensor([[9.5]], device='cuda'),
        principal_point=torch.tensor([[0.0, 0.0]], device='cuda'),
        R=torch.eye(3, device='cuda')[None],
        T=torch.tensor([[0.0, -1.47, 1.5]], device='cuda'),
        image_size=torch.tensor([[size[0], size[1]]], device='cuda'),
    )
    return meshes, cameras


def _reference_interpolation(raster, attributes):
    N, H, W, K, _ = raster.bary_coords.shape
    D = attributes.shape[-1]
    pix = raster.pix_to_face
    mask = pix == -1
    pix0 = pix.clamp(min=0)
    idx = pix0.view(N * H * W * K, 1, 1).expand(N * H * W * K, 3, D)
    vals = attributes.view(attributes.shape[0] * attributes.shape[1], 3, D).gather(0, idx)
    vals = vals.view(N, H, W, K, 3, D)
    ref = (raster.bary_coords[..., None] * vals).sum(dim=-2)
    ref[mask] = 0
    ref = ref[:, :, :, 0].permute(0, 3, 1, 2)
    vis = (pix > -1).float()[:, :, :, 0][:, None, :, :]
    return torch.cat([ref, vis], dim=1)


def test_fresh_rasterization_matches_reference():
    torch.manual_seed(0)
    meshes, cameras = _mesh_and_camera()
    raster = TrackerRasterizer((64, 64), None)

    # attributes must be FACE-based (B, F, 3, D): the rasterizer gathers rows
    # by face id, so a vertex-shaped tensor goes out of range.
    attrs = torch.randn(1, meshes.faces_padded().shape[1], 3, 15, device='cuda')
    out, zbuffer = raster(meshes, attrs, cameras=cameras)

    assert raster.is_rasterize() is False
    ref = _reference_interpolation(raster, attrs)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5)
    assert zbuffer is raster.zbuffer


def test_stale_cache_reuses_fragments_with_new_attributes():
    torch.manual_seed(0)
    meshes, cameras = _mesh_and_camera()
    raster = TrackerRasterizer((64, 64), None)

    attrs1 = torch.randn(1, meshes.faces_padded().shape[1], 3, 15, device='cuda')
    out1, _ = raster(meshes, attrs1, cameras=cameras)
    frag1 = raster.pix_to_face

    # move the mesh, do NOT reset: fragments stay stale by design
    meshes2 = Meshes(
        verts=[meshes.verts_padded()[0] + 0.01],
        faces=[meshes.faces_padded()[0]],
    )
    attrs2 = torch.randn(1, meshes.faces_padded().shape[1], 3, 15, device='cuda')
    out2, _ = raster(meshes2, attrs2, cameras=cameras)

    assert raster.pix_to_face is frag1  # cache not refreshed without reset()
    # but the new attributes ARE interpolated with the stale bary coords
    ref2 = _reference_interpolation(raster, attrs2)
    assert torch.allclose(out2, ref2, atol=1e-5)
    assert not torch.allclose(out1, out2, atol=1e-3)

    # reset() forces a fresh rasterization
    raster.reset()
    out3, _ = raster(meshes2, attrs2, cameras=cameras)
    assert raster.pix_to_face is not frag1
    assert torch.allclose(out3, _reference_interpolation(raster, attrs2), atol=1e-5)
