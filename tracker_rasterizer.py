# -*- coding: utf-8 -*-

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use the computer
# program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2023 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# Contact: mica@tue.mpg.de

import torch

import util
from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
from pytorch3d.structures import Meshes


@util.compile_fn
def _interp_fragments(attributes, bary_coords, pix_to_face, vismask):
    """Fragment->pixel attribute interpolation as ONE compiled region.

    Runs on every hot-loop iter (the rasterize refresh is amortized over
    config.raster_update iters), so its ~10 eager dispatches and the
    gather-scatter backward chain (~5-6 nodes) are a fixed per-iter CPU
    cost. One AOT call instead.

    The barycentric gather+sum is util.DetFragmentInterp: the plain
    gather's index_add atomicAdd backward is a racy scatter (~26 pixels
    share each (face, corner) slot at 512^2 -> 1-ulp flips in the ndc-slot
    gradients, landing on R/t/fl/pp/shape/exp/eyes/eyelids/jaw — the
    residual race after sources #4-#6; probe12 signature: sh/tex clean,
    every geometry param diverging). Forward is bit-identical; see the
    Function docstring and .bench/CUDA_GRAPH_BENCH.md (source #7).
    """
    mask = pix_to_face == -1
    pixel_vals = util.DetFragmentInterp.apply(attributes, bary_coords, pix_to_face)
    pixel_vals[mask] = 0
    pixel_vals = pixel_vals[:, :, :, 0].permute(0, 3, 1, 2)
    return torch.cat([pixel_vals, vismask[:, :, :, 0][:, None, :, :]], dim=1)


class TrackerRasterizer(MeshRasterizer):
    def __init__(self, image_size, cameras) -> None:
        if torch.is_tensor(image_size):
            image_size = tuple(int(v) for v in image_size.flatten().tolist())
        settings = RasterizationSettings()
        settings.image_size = (image_size[0], image_size[1])
        settings.perspective_correct = True
        settings.cull_backfaces = True

        super().__init__(cameras, settings)
        self.reset()
        # Graph mode: persistent fragment buffers. When attached, refresh()
        # writes INTO them (copy_) instead of re-binding, so CUDA-graph
        # replays always see the same storage (P1b probe). Eager mode never
        # attaches and keeps the direct-assign behavior.
        self._frag_bufs = None

    def attach_frag_bufs(self, bufs):
        """Attach persistent (bary, p2f, zbuf, vismask) buffers for graph mode.

        After this, refresh() copy_-writes into `bufs` and re-binds the cached
        attributes to them, so `forward` (non-refresh iters) reads the graph-
        updated fragments from stable pointers. Idempotent per size.
        """
        self._frag_bufs = bufs

    def reset(self):
        self.bary_coords = None
        self.pix_to_face = None
        self.zbuffer = None
        self._vismask = None

    def is_rasterize(self):
        return self.bary_coords is None and self.pix_to_face is None and self.zbuffer is None

    def refresh(self, meshes_ndc):
        """Refresh the cached fragments from NDC-space vertices, skipping the
        world->NDC transform that `super().forward` (p3d
        MeshRasterizer.forward) would recompute from the cameras object.

        `meshes_ndc` is produced by the compiled `renderer._world_to_ndc`,
        which replicates p3d's MeshRasterizer.transform op-for-op (~1e-7
        relative drift, v6 parity probe — see .bench/OPT_COLOR_BENCH.md
        §7.5). The `rasterize_meshes` arguments below mirror EXACTLY what
        MeshRasterizer.forward derives from raster_settings + cameras
        (verified against p3d 0.7.8: blur_radius=0.0, faces_per_pixel=1,
        bin_size=None, max_faces_per_bin=None, perspective_correct=True,
        clip_barycentric_coords=None->False, cull_backfaces=True,
        z_clip_value=None because the tracker's cameras have znear=None,
        cull_to_frustum=False), so the fragments match the p3d path except
        for the ~1e-7 NDC input drift.
        """
        settings = self.raster_settings
        clip_barycentric_coords = settings.clip_barycentric_coords
        if clip_barycentric_coords is None:
            clip_barycentric_coords = settings.blur_radius > 0.0
        cameras = self.cameras
        perspective_correct = settings.perspective_correct
        if perspective_correct is None:
            perspective_correct = cameras.is_perspective() if cameras is not None else False
        if settings.z_clip_value is not None:
            z_clip = settings.z_clip_value
        else:
            znear = cameras.get_znear() if cameras is not None else None
            if isinstance(znear, torch.Tensor):
                znear = znear.min().item()
            z_clip = None if not perspective_correct or znear is None else znear / 2

        # Determinism source #9 (NOTES_det.md): never the stock p3d
        # rasterize_meshes — its bin_size=None heuristic takes the
        # coarse-to-fine path whose per-bin face list is atomicAdd-
        # ordered (schedule-dependent), so the fine pass's z-tie winner
        # per pixel is nondeterministic (1-2 edge pixels per refresh ->
        # uv/nrm/ndc seed -> trajectory fork, both eager and compiled).
        # util.rasterize_meshes_det splits the two p3d C++ phases and
        # sorts each bin's faces by index: same kernels/args, bit-
        # identical output except tied pixels now resolve to the lowest
        # face index. Requires no clipping (the tracker's settings).
        assert z_clip is None and not settings.cull_to_frustum, \
            'rasterize_meshes_det supports the no-clip tracker path only'
        pix_to_face, zbuf, bary_coords, _ = util.rasterize_meshes_det(
            meshes_ndc,
            image_size=settings.image_size,
            blur_radius=settings.blur_radius,
            faces_per_pixel=settings.faces_per_pixel,
            bin_size=settings.bin_size,
            max_faces_per_bin=settings.max_faces_per_bin,
            clip_barycentric_coords=clip_barycentric_coords,
            perspective_correct=perspective_correct,
            cull_backfaces=settings.cull_backfaces,
        )
        if self._frag_bufs is not None:
            # Graph mode: write into the persistent buffers (stable pointers
            # baked into the captured NR/R graphs) and re-bind the cached
            # attributes to them. Values are identical to the direct-assign
            # path (same rasterize outputs; copy_ of the same tensors).
            bary_buf, p2f_buf, zb_buf, vis_buf = self._frag_bufs
            bary_buf.copy_(bary_coords.detach())
            p2f_buf.copy_(pix_to_face.detach())
            zb_buf.copy_(zbuf.permute(0, 3, 1, 2).detach())
            # Visibility only changes when the rasterization is refreshed
            vis_buf.copy_((p2f_buf > -1).float())
            self.bary_coords = bary_buf
            self.pix_to_face = p2f_buf
            self.zbuffer = zb_buf
            self._vismask = vis_buf
        else:
            self.bary_coords = bary_coords.detach()
            self.pix_to_face = pix_to_face.detach()
            self.zbuffer = zbuf.permute(0, 3, 1, 2).detach()
            # Visibility only changes when the rasterization is refreshed
            self._vismask = (self.pix_to_face > -1).float()

    def forward(self, meshes, attributes, ndc_meshes=None, **kwargs):
        if self.is_rasterize():
            if ndc_meshes is None:
                # Source #9: never super().forward (stock p3d rasterize —
                # nondeterministic z-tie winner, see refresh()). p3d's
                # exact world->NDC transform (identical to what
                # super().forward derives) + our deterministic refresh:
                # bit-identical inputs, deterministic rasterization.
                cameras = kwargs.get('cameras', self.cameras)
                ndc_meshes = self.transform(meshes, cameras=cameras)
            # Hot path: NDC vertices precomputed (compiled _world_to_ndc)
            # or transformed above — one deterministic refresh path.
            self.refresh(ndc_meshes)

        # Fragment->pixel interpolation as one compiled region (runs every
        # hot-loop iter; see _interp_fragments).
        pixel_vals = _interp_fragments(
            attributes, self.bary_coords, self.pix_to_face, self._vismask
        )

        return pixel_vals, self.zbuffer
