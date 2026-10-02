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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo import mark_dynamic as _mark_dynamic
from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from skimage.io import imread

import util
from masking import Masking
from tracker_rasterizer import TrackerRasterizer


@util.compile_fn
def _world_to_ndc(verts, E, Kp):
    """World->NDC vertices as ONE compiled region (E = world->view, Kp = view->ndc).

    Replicates p3d MeshRasterizer.transform for the in_ndc=True cameras the
    tracker uses, op-for-op:
      verts_view = get_world_to_view_transform().transform_points(verts)
      verts_ndc  = get_projection_transform().transform_points(verts_view)
      verts_ndc[..., 2] = verts_view[..., 2]
    where transform_points (eps=None) is append-ones, row-vector bmm, divide
    by the homogeneous w. Replaces the eager p3d chain (a full
    get_full_projection_transform rebuild + ~20 small kernels per call) —
    same math, ~1e-7 drift, one AOT node in the backward graph.
    """
    ones = torch.ones(verts.shape[0], verts.shape[1], 1, device=verts.device, dtype=verts.dtype)
    pv = torch.cat([verts, ones], dim=-1) @ E
    denom = pv[..., 3:]
    view = pv[..., :3] / denom
    pn = torch.cat([view, torch.ones_like(denom)], dim=-1) @ Kp
    out = pn[..., :3] / pn[..., 3:]
    out[..., 2] = view[..., 2]
    return out


def sh_lighting(normal_images, sh_coeff, constant_factor):
    """9-term spherical-harmonic shading (plain eager math).

    Eager reference implementation, op-for-op the forward of
    util.DetSHLighting (which the differentiable _dense_tail path uses for a
    deterministic backward). Still served by ``Renderer.add_SHlight``.
    ``normal_images`` carries no gradient (the renderer detaches the
    interpolated normals), so only the final ``sh_coeff * sh`` multiply and
    the channel sum build backward nodes.
    """
    N = normal_images
    sh = torch.stack([
        N[:, 0] * 0. + 1., N[:, 0], N[:, 1],
        N[:, 2], N[:, 0] * N[:, 1], N[:, 0] * N[:, 2],
        N[:, 1] * N[:, 2], N[:, 0] ** 2 - N[:, 1] ** 2, 3 * (N[:, 2] ** 2) - 1
    ], 1)  # [bz, 9, h, w]
    sh = sh * constant_factor[None, :, None, None]
    shading = torch.sum(sh_coeff[:, :, :, None, None] * sh[:, :, None, :, :], 1)  # [bz, 9, 3, h, w]
    return shading


@util.compile_fn
def _dense_tail(albedos, uv_mask, normal_images, sh_coeff, uvcoords_images, constant_factor):
    """Dense photometric tail as ONE compiled region.

    The per-iter eager tail (uv->albedo grid_sample, uv->mask grid_sample,
    9-term SH stack, albedo*shading multiply) is ~7 dispatches plus a few
    backward nodes (albedo grid_sample, SH mul/sum, the images multiply).
    One AOT call instead. ``uv_mask`` is expanded, not repeated: for B == 1
    (the tracker's only case) that is value-identical without the mask copy.
    """
    B = albedos.shape[0]
    grid = uvcoords_images.permute(0, 2, 3, 1)[:, :, :, :2]
    # Deterministic-backward sample (util.DetBilinearSample): aten's
    # grid_sampler backward scatters per-pixel grads into texels with
    # atomicAdd -> a scheduling race -> ~1-ulp-different `tex` gradients
    # run-to-run -> non-reproducible exports. Forward is bit-identical.
    albedo_images = util.DetBilinearSample.apply(albedos, grid).float()
    # self.mask is (1, 3, H, W) — already batched; expand (not repeat) is
    # value-identical for B == 1 without the copy.
    mask_images = F.grid_sample(uv_mask, grid, align_corners=False).expand(B, -1, -1, -1).float()
    # Deterministic-backward SH shading (util.DetSHLighting): the inductor-
    # fused 786432->27 reduction in the plain math is a scheduling race in
    # this compiled region (probe9: `sh` is the only diverging grad). Forward
    # is bit-identical; the backward is a cuBLAS bmm.
    shading_images = util.DetSHLighting.apply(normal_images, sh_coeff, constant_factor)
    return albedo_images * shading_images, albedo_images, mask_images, grid


class Renderer(nn.Module):
    def __init__(self, image_size, obj_filename, uv_size=512, flip=False, uv_mask_size=2048):
        super(Renderer, self).__init__()
        if torch.is_tensor(image_size):
            image_size = tuple(int(v) for v in image_size.flatten().tolist())
        self.image_size = image_size
        self.uv_size = uv_size

        verts, faces, aux = load_obj(obj_filename)
        uvcoords = aux.verts_uvs[None, ...]  # (N, V, 2)
        uvfaces = faces.textures_idx[None, ...]  # (N, F, 3)
        faces = faces.verts_idx[None, ...]

        # Load the UV mask
        mask = torch.from_numpy(imread('data/uv_mask_eyes.png') / 255.).permute(2, 0, 1)[0:3, :, :]
        mask = mask > 0.
        mask = F.interpolate(mask[None].float(), [uv_mask_size, uv_mask_size], mode='bilinear')

        self.register_buffer('mask', mask)

        self.rasterizer = TrackerRasterizer(image_size, None)
        self.masking = Masking()

        # faces
        self.register_buffer('faces', faces)
        self.register_buffer('raw_uvcoords', uvcoords)

        # Static vertex->incident-faces adjacency for deterministic vertex
        # normals (see the face_normals computation in forward). p3d's
        # Meshes.verts_normals_packed accumulates each face normal into its 3
        # vertices with 3x index_add, which is nondeterministic on CUDA
        # (atomicAdd ordering for duplicate indices): ~1-ulp normal_images
        # bit-flips run-to-run, desyncing the photometric loss. With the
        # topology fixed, each vertex's incident face list can be computed
        # once; the per-iter sum then runs in a fixed (ascending-face) order.
        faces_np = faces[0].cpu().numpy()
        nv = int(faces_np.max()) + 1  # vertex count from topology (the obj's
        fan = {}                      # vt/vt-set sizes can differ from v-set)
        for fi in range(faces_np.shape[0]):
            for c in range(3):
                fan.setdefault(int(faces_np[fi, c]), []).append(fi)
        maxfan = max(len(fl) for fl in fan.values())
        adj = np.full((nv, maxfan), -1, dtype=np.int64)
        for v, fl in fan.items():
            adj[v, :len(fl)] = fl  # fi ascending -> sorted
        self.register_buffer('vert_face_adj', torch.from_numpy(adj))

        # Per-vertex (face*3 + corner) contribution indices, ascending face
        # order: the gather pattern of util.DetFaceVertices' deterministic
        # backward (face_vertices' index_add backward is a racy atomicAdd
        # scatter on the duplicate vertex indices). Requires the clean
        # topology assumption: a vertex appears at most once per face.
        contrib = np.full((nv, maxfan), -1, dtype=np.int64)
        for v, fl in fan.items():
            for j, fi in enumerate(fl):
                hits = np.flatnonzero(faces_np[fi] == v)
                assert len(hits) == 1
                contrib[v, j] = fi * 3 + int(hits[0])
        self.register_buffer('vert_contrib', torch.from_numpy(contrib))

        # uv coords
        uvcoords = torch.cat([uvcoords, uvcoords[:, :, 0:1] * 0. + 1.], -1)  # [bz, ntv, 3]
        uvcoords = uvcoords * 2 - 1
        uvcoords[..., 1] = -uvcoords[..., 1]
        face_uvcoords = util.face_vertices(uvcoords, uvfaces)
        self.register_buffer('uvcoords', uvcoords)
        self.register_buffer('uvfaces', uvfaces)
        self.register_buffer('face_uvcoords', face_uvcoords)

        # Static per-face masks, precomputed once (face + rendering masks).
        # Together with face_uvcoords they make up the attribute channels that
        # never change, so they are gathered once here instead of on every forward.
        face_mask = util.face_vertices(self.masking.to_render_mask(self.masking.get_mask_face()), faces)
        render_mask = util.face_vertices(self.masking.get_mask_rendering(), faces)
        self.register_buffer('mask_attrs', torch.cat([face_mask, render_mask], -1))

        # shape colors
        colors = torch.tensor([74, 120, 168])[None, None, :].repeat(1, faces.max() + 1, 1).float() / 255.
        face_colors = util.face_vertices(colors, faces)
        self.register_buffer('face_colors', face_colors)

        ## lighting
        pi = np.pi
        sh_const = torch.tensor(
            [
                1 / np.sqrt(4 * pi),
                ((2 * pi) / 3) * (np.sqrt(3 / (4 * pi))),
                ((2 * pi) / 3) * (np.sqrt(3 / (4 * pi))),
                ((2 * pi) / 3) * (np.sqrt(3 / (4 * pi))),
                (pi / 4) * (3) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (3) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (3) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (3 / 2) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (1 / 2) * (np.sqrt(5 / (4 * pi))),
            ],
            dtype=torch.float32,
        )
        self.register_buffer('constant_factor', sh_const)

    def set_size(self, size):
        self.rasterizer.raster_settings.image_size = size

    def add_SHlight(self, normal_images, sh_coeff):
        '''
            sh_coeff: [bz, 9, 3]
        '''
        return sh_lighting(normal_images, sh_coeff, self.constant_factor)

    def render_depth(self, vertices_world, cameras, faces=None):
        self.rasterizer.reset()
        B = vertices_world.shape[0]
        if faces is None:
            faces = self.faces.expand(B, -1, -1)
        meshes_world = Meshes(verts=vertices_world.float(), faces=faces.long())
        face_vertices_view = util.face_vertices(cameras.get_world_to_view_transform().transform_points(vertices_world), faces)
        depth_mask = util.face_vertices(self.masking.get_mask_depth(), faces)
        attributes = torch.cat([face_vertices_view, depth_mask], -1)
        rendering = self.rasterizer(meshes_world, attributes, cameras=cameras)[0]
        view_vertices_images = rendering[:, 0:3, :, :].detach()
        mask = rendering[:, 3:6, :, :].detach() > 0

        return view_vertices_images * mask

    def _cg_meshes(self, vertices_sample):
        """Persistent detached Meshes pair (world verts, NDC verts) for
        CUDA-graph capture. p3d 0.7.8 Meshes.__init__ performs GPU->CPU syncs
        (faces validation: .any()/.max()/.unique()), so it must never run
        inside a capture. The fragment path consumes the vertex storage as
        plain values (rasterize outputs are detached), so updating it in
        place with a non-grad copy keeps the differentiable path (which
        flows through the `vertices_ndc` tensor, not the Meshes objects)
        untouched. Lazily built on the first (eager warmup) body call."""
        bufs = getattr(self, '_cg_meshes_bufs', None)
        if bufs is None:
            faces = self.faces.expand(1, -1, -1).long()
            empty = lambda: torch.empty(vertices_sample.shape,
                                        device=vertices_sample.device,
                                        dtype=vertices_sample.dtype)
            bufs = (Meshes(verts=empty(), faces=faces),
                    Meshes(verts=empty(), faces=faces))
            self._cg_meshes_bufs = bufs
        return bufs

    def forward(self, vertices_world, albedos, lights, cameras, ndc_matrices=None,
                cg_meshes=None):
        B = vertices_world.shape[0]
        faces = self.faces.expand(B, -1, -1)

        if cg_meshes is not None:
            # CUDA-graph path: reuse the persistent Meshes objects (built
            # eagerly — see _cg_meshes) and refresh their vertex storage in
            # place; a non-grad copy is exact here because the fragment
            # output is detached (the eager path below keeps building fresh
            # grad-holding Meshes, byte-unchanged).
            assert ndc_matrices is not None, 'cg_meshes requires ndc_matrices'
            E, Kp = ndc_matrices
            vertices_ndc = _world_to_ndc(vertices_world.float(), E, Kp)
            meshes_world, ndc_meshes_buf = cg_meshes
            meshes_world._verts_padded.data.copy_(vertices_world)
            if self.rasterizer.is_rasterize():
                ndc_meshes_buf._verts_padded.data.copy_(vertices_ndc)
                # p3d 0.7.8 caches _verts_packed as a SEPARATE tensor
                # (struct_utils.list_to_packed copies; _compute_packed
                # never refreshes from _verts_padded), so the persistent
                # ndc Meshes would rasterize the FIRST-USE vertices
                # forever: exact while the camera is static (color ctx;
                # fit1 p0 shares the post-optimize_camera state), wrong
                # from the first camera-moving refresh (probe57: fit1 L0
                # p8 frag == p0-refresh frag, pho-only loss delta
                # -0.286). B == 1: packed is padded[0]. The storage ptr
                # is stable for the object's lifetime, so the captured
                # rasterize kernels (which read verts_packed) see this
                # in-place update on every refresh replay. First-use
                # (_verts_packed is None until the warmup refresh's
                # verts_packed() call) is already correct: _compute_
                # packed builds it from the just-updated padded.
                _pk = ndc_meshes_buf._verts_packed
                if _pk is not None:
                    _pk.data.copy_(vertices_ndc[0])
                ndc_meshes = ndc_meshes_buf
            else:
                ndc_meshes = None
        else:
            meshes_world = Meshes(verts=vertices_world.float(), faces=faces.long())
            if ndc_matrices is not None:
                # Fast path: compiled world->ndc transform (op-for-op p3d,
                # ~1e-7 drift) instead of the per-iter p3d Transform3d rebuild.
                E, Kp = ndc_matrices
                vertices_ndc = _world_to_ndc(vertices_world.float(), E, Kp)
            else:
                meshes_ndc = self.rasterizer.transform(meshes_world, cameras=cameras)
                vertices_ndc = meshes_ndc.verts_padded()

        # Deterministic-backward gather (util.DetFaceVertices): the plain
        # face_vertices' index_add backward is a racy atomicAdd scatter on
        # the duplicate vertex indices (source #6 — intermittent 1-ulp pose
        # drift in eager mode). Forward is bit-identical; vert_contrib holds
        # the static per-vertex (face, corner) list.
        face_vertices_ndc = util.DetFaceVertices.apply(vertices_ndc, faces, self.vert_contrib)
        # The rasterizer's refresh (every config.raster_update iters) can run
        # the raw p3d rasterize kernel on these NDC vertices directly,
        # skipping the world->NDC transform MeshRasterizer.forward would
        # recompute from the cameras object (same ~1e-7 drift class as the
        # attribute NDC above). Built only on the refresh iter:
        # is_rasterize() is a 3x `is None` check, non-refresh iters pay
        # nothing. Only on the compiled-NDC path (ndc_matrices given); the
        # p3d-transform path (checkpoint/visualization) keeps p3d behavior.
        # (The cg_meshes branch above already resolved ndc_meshes: the
        # Meshes() constructor syncs the GPU, so it is off-limits in-capture.)
        if cg_meshes is None:
            ndc_meshes = None
            if ndc_matrices is not None and self.rasterizer.is_rasterize():
                ndc_meshes = Meshes(verts=vertices_ndc, faces=faces)
        # face_normals feed only the (detached) normal_images output, so their
        # backward gradient is structurally zero. Detaching here drops the dead
        # cross/normalize/sum chain (~6 bwd nodes, ~0.4 ms/iter of zero-grad
        # kernel launches) from the autograd graph; forward values are
        # unchanged. The normals are computed from the static vert_face_adj
        # (same summands as p3d's index_add version, fixed ascending-face
        # order) because p3d's Meshes.verts_normals_packed is nondeterministic
        # on CUDA — see the buffer docstring in __init__ and
        # .bench/CUDA_GRAPH_BENCH.md §pipeline-nondeterminism.
        assert vertices_world.shape[0] == 1  # the tracker's only batch size
        v = vertices_world[0]
        f = self.faces[0]
        vf = v[f]
        fn = torch.cross(vf[:, 2] - vf[:, 1], vf[:, 0] - vf[:, 1], dim=-1)
        adj = self.vert_face_adj
        face_normals = F.normalize(
            (fn[adj.clamp(min=0)] * (adj >= 0).unsqueeze(-1)).sum(dim=1),
            eps=1e-6, dim=1,
        )[f][None].detach()

        # Attribute layout (15 channels; the depth/eyes-region/eyes/view channels
        # of the old implementation were never consumed by the tracker):
        #   0:3  uv,  3:6  ndc,  6:9  normals,  9:12  face mask,  12:15  rendering mask
        attributes = torch.cat(
            [
                self.face_uvcoords.expand(B, -1, -1, -1),
                face_vertices_ndc,
                face_normals,
                self.mask_attrs.expand(B, -1, -1, -1),
            ],
            -1,
        )
        rendering, zbuffer = self.rasterizer(meshes_world, attributes, cameras=cameras, ndc_meshes=ndc_meshes)

        uvcoords_images = rendering[:, 0:3, :, :].detach()
        ndc_vertices_images = rendering[:, 3:6, :, :]
        normal_images = rendering[:, 6:9, :, :].detach()
        mask_images_mesh = rendering[:, 9:12, :, :].detach()
        mask_images_rendering = rendering[:, 12:15, :, :].detach()
        alpha_images = rendering[:, -1, :, :][:, None, :, :].detach()

        # Dense photometric tail (uv->albedo/mask grid_sample + SH shading +
        # multiply) as one compiled region: ~7 eager dispatches per dense
        # iter collapse to a single AOT call.
        # Determinism (source #8, part 3): mark the per-level H/W dims
        # dynamic so the first trace emits the single dynamic-size frame.
        # Unmarked, the first 512^2 call pins a static frame and the first
        # small-size call re-traces a second frame with a different
        # inductor fusion (1-2 ulp), with history-dependent dispatch.
        # The hint is per-tensor, consumed at trace time; no-op in eager.
        for _t in (albedos, normal_images, uvcoords_images):
            _mark_dynamic(_t, 2)
            _mark_dynamic(_t, 3)
        images, albedo_images, mask_images, grid = _dense_tail(
            albedos, self.mask, normal_images, lights, uvcoords_images, self.constant_factor
        )

        outputs = {
            'grid': grid,
            'images': images * alpha_images,
            'albedo_images': albedo_images,
            'alpha_images': alpha_images,
            'mask_images': (mask_images * alpha_images > 0).float(),
            'mask_images_mesh': (mask_images_mesh > 0).float(),
            'mask_images_rendering': (mask_images_rendering > 0).float(),
            'position_images': ndc_vertices_images,
            'zbuffer': zbuffer
        }

        return outputs
