"""Renderer: 15-channel attribute layout, output contract, depth path, set_size."""

import torch
from pytorch3d.io import load_obj
from pytorch3d.renderer import PerspectiveCameras


def _camera(size=(512, 512), t_z=2.0):
    # the head template is centered at (0, ~1.47, ~0); frame it with T and focal.
    # Cameras are in NDC units (in_ndc=True, the p3d 0.7.8 default and the
    # original production regime): fl~1-10, pp=(0,0). fl=9.5 puts the head's
    # +-0.104 x-extent at +-0.5 NDC with the head at z_view = t_z - 1.47 + 1.47.
    return PerspectiveCameras(
        device="cuda",
        focal_length=torch.tensor([[9.5]], device="cuda"),
        principal_point=torch.tensor([[0.0, 0.0]], device="cuda"),
        R=torch.eye(3, device="cuda")[None],
        T=torch.tensor([[0.0, -1.47, t_z]], device="cuda"),
        # must be 2-D (1, 2): a 1-D size is interpreted as a batch of 2 cameras
        image_size=torch.tensor([[size[0], size[1]]], device="cuda"),
    )


def _vertices():
    verts, _, _ = load_obj("data/head_template_mesh.obj")
    return verts.to("cuda").float()[None]


def test_forward_contract(renderer):
    albedos = torch.rand(1, 3, 512, 512, device="cuda")
    # pure DC light: shading = 1/sqrt(4*pi) in [0, 1], so the image stays in
    # [0, 1]; arbitrary SH coefficients can make the shading negative
    lights = torch.zeros(1, 9, 3, device="cuda")
    lights[:, 0] = 1.0
    out = renderer(_vertices(), albedos, lights, _camera())

    assert out["images"].shape == (1, 3, 512, 512)
    assert out["alpha_images"].shape == (1, 1, 512, 512)
    assert out["position_images"].shape == (1, 3, 512, 512)
    assert out["grid"].shape == (1, 512, 512, 2)
    assert out["albedo_images"].shape == (1, 3, 512, 512)
    # all mask images are 3-channel (the UV eye mask has 3 channels, as in the original)
    assert out["mask_images"].shape == (1, 3, 512, 512)
    assert out["mask_images_mesh"].shape == (1, 3, 512, 512)
    assert out["mask_images_rendering"].shape == (1, 3, 512, 512)

    assert out["images"].min() >= 0.0 and out["images"].max() <= 1.0
    assert out["alpha_images"][0, 0].max() == 1.0  # the head is rendered
    # face mask is a per-vertex subset of the rendering mask
    assert (out["mask_images_mesh"] <= out["mask_images_rendering"]).all()
    # NOTE: with data/head_template_mesh.obj (a z-mirrored copy of v_template)
    # the FLAME_masks vertex ids land on the back of the rendered head, so the
    # rasterized mask channels are zero on the visible front — exactly as in
    # the original renderer (verified against .bench/orig). The UV eye mask
    # (mask_images) is independent of that alignment.


def test_no_render_when_head_out_of_frame(renderer):
    # NDC-regime cameras (in_ndc=True) do NOT cull geometry behind the camera:
    # the rational projection wraps it to the opposite side (the original code
    # has the same property). A reliable "nothing renders" scenario in this
    # regime is the head projected far outside the frame: offset the camera
    # laterally so the head lands at x_ndc ~ 9.5 * 20 / 2 = 95.
    cam = PerspectiveCameras(
        device="cuda",
        focal_length=torch.tensor([[9.5]], device="cuda"),
        principal_point=torch.tensor([[0.0, 0.0]], device="cuda"),
        R=torch.eye(3, device="cuda")[None],
        T=torch.tensor([[20.0, -1.47, 2.0]], device="cuda"),
        image_size=torch.tensor([[512, 512]], device="cuda"),
    )
    lights = torch.zeros(1, 9, 3, device="cuda")
    lights[:, 0] = 1.0
    # the session-scoped renderer caches fragments from earlier tests
    renderer.rasterizer.reset()
    out = renderer(_vertices(), torch.rand(1, 3, 512, 512, device="cuda"),
                   lights, cam)
    assert out["alpha_images"][0, 0].max() == 0.0
    assert out["images"].abs().max() == 0.0


def test_mask_attrs_layout(renderer):
    assert renderer.mask_attrs.shape == (1, renderer.faces.shape[1], 3, 6)
    face_m = renderer.mask_attrs[:, :, :, 0:3]
    render_m = renderer.mask_attrs[:, :, :, 3:6]
    assert (face_m <= render_m).all()
    assert torch.equal(face_m, (face_m > 0).float())
    assert torch.equal(render_m, (render_m > 0).float())


def test_set_size(renderer):
    try:
        renderer.set_size((256, 256))
        assert tuple(renderer.rasterizer.raster_settings.image_size) == (256, 256)
    finally:
        renderer.set_size(tuple(renderer.image_size))


def test_render_depth(renderer):
    depth = renderer.render_depth(_vertices(), _camera())
    assert depth.shape == (1, 3, 512, 512)
    assert (depth == 0).any()
    assert (depth != 0).any()
