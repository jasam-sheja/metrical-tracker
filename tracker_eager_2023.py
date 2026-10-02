"""Standalone PURE-EAGER Tracker — no ``tracker.py``, no ``util.py``, no config.

A self-contained re-implementation of the tracker's orchestration,
optimization, loss and rendering logic as plain eager torch / pytorch3d.
It does NOT subclass ``tracker.Tracker`` and does NOT import ``util`` (or
``renderer`` / ``tracker_rasterizer``, which pull ``util`` in at runtime):
everything optimization-related that those modules provide is ported inline
below, verbatim in math, without any of the CUDA-graph / torch.compile /
deterministic-ops machinery.

Design
------
* No yacs config object: every knob is an explicit ``Tracker`` keyword
  argument (defaults = the production config defaults).
* No I/O beyond the model files and the video itself: the tracker neither
  saves predictions nor intermediate artifacts — ``run`` RETURNS the
  per-frame fit parameters; persisting them is the caller's job (see
  "Returned payload" below). No tensorboard, no tar, no canonical mesh,
  no visualization.
* One ``Tracker`` == one model bundle, for the life of the object. Call
  ``run`` once per video on the same instance: per-video state (frame
  counter, global step, parameters) is reset at the start of every run, the
  bundle persists, so VRAM stays flat across many videos. There is no
  module-level per-tracker state anywhere in this file.
* The init-phase camera fit is the ``CameraOptimization`` nn.Module:
  created once per Tracker in ``__init__`` and holding direct references
  to the four optimized camera parameters (``t``, ``R``,
  ``focal_length``, ``principal_point``). Those parameter objects are
  canonical for the Tracker's life — every video only resets their values
  in place (``reset_parameters``; ``update`` syncs in place too) — so the
  same module instance serves every ``run``.
* The per-frame pyramid fit is the ``FrameOptimization`` nn.Module: created
  once per Tracker in ``__init__`` and holding direct references to the
  eleven optimized parameters (``shape``, ``exp``, ``eyes``, ``eyelids``,
  ``jaw``, ``tex``, ``sh``, ``t``, ``R``, ``focal_length``,
  ``principal_point``). The same canonical-object invariant applies — every
  video only resets their values in place — so the same module instance
  serves every ``run``. Pyramid construction stays on the Tracker because
  the per-level iteration counts are phase-dependent.
* A config-free :class:`VideoDataset` is defined in this file (a verbatim
  port of ``datasets.image_dataset.VideoDataset`` with the config replaced
  by explicit variables). ``run`` takes exactly one as input; the tracker
  never constructs a dataset itself. Failures raise typed exceptions
  (``FileNotFoundError`` / ``ValueError`` / ``VideoDecodeError``) — the
  library never calls ``exit()``.
* ``Tracker.__init__`` validates its config and checks that every asset
  file (FLAME geometry, landmark embedding, texture space, head template
  mesh) exists, before any GPU allocation — a mis-deployed data directory
  fails fast with the missing path, not deep inside FLAME/pickle.

Why this exists
---------------
``tracker-gen-dataset.py`` over thousands of videos must not run in
CUDA-graph ("fast") mode: ``tracker.py``'s module-level ``_CG`` state is
append-only for the life of the process (``cg['trackers']`` strong refs +
``cg['graphs']`` entries pinning the shared graph pool), so every video's
Tracker and its captured graphs stay alive forever and VRAM grows per
video. This module has NO module-level per-tracker state at all — the only
module globals are one-shot constants and the one-shot landmark id tables —
so a Tracker plus its bundle is freed by ``del tracker;
torch.cuda.empty_cache(); gc.collect()`` and VRAM returns to baseline.

Dependency boundary (deliberate)
--------------------------------
REUSED from the repo (model / mask plumbing, none of which imports
``tracker`` or ``util``):

  * ``flame.FLAME``      — the FLAME / FLAMETex models (+ ``flame.lbs``);
  * ``flame.mediapipe.landmarks`` — static MediaPipe landmark id constants;
  * ``masking``          — the FLAME mask data plumbing (``Masking``).

NOT used: ``tracker``, ``util``, ``renderer``, ``tracker_rasterizer``,
``configs`` or anything under ``datasets``. No ``torch.compile``, no
``torch.cuda.CUDAGraph``, no graph pools, no persistent optimizer/param
buffers anywhere in this file.

Public API
----------
    from tracker_eager_2023 import Tracker, VideoDataset, seed

    seed()
    tracker = Tracker()             # all kwargs optional; see below
    ds = VideoDataset(video_path, identity, lmks68, lmks_dense,
                      image_size=(512, 512))
    preds = tracker.run(ds)         # {'00000': {...}, ...}; decoder auto-closed
    # ... loop: build the next VideoDataset, tracker.run(ds), persist preds ...
    tracker.close()

Tracker keyword arguments (defaults in parentheses):

    device ('cuda:0')
    image_size ((512, 512))                 # (h, w); videos pre-cropped to it
    num_shape_params (300), num_exp_params (100), tex_params (140)
    uv_mask_size (2048)
    flame_geom_path ('data/FLAME2023/flame2023.pkl')
    flame_lmk_path ('data/landmark_embedding.npy')
    tex_space_path ('data/FLAME2023/TextureSpace/FLAME_texture.npz')
    pyr_levels ((1.0, 160), (0.25, 40), (0.5, 40), (1.0, 70))
            # (scaling, iters per level); the first level is sparse-only
    raster_update (8)
            # dense-term rasterize refresh period (the fragment cache; the
            # rasterized fragments are refreshed every raster_update iters
            # and the cached, detached fragments are reused in between)
    kernel_size (7), sigma (9.0, -1 disables the blur)
    keyframes ((0,))                        # dataset frame indices
    w_pho (350), w_lmks (7000), w_lmks_68 (1000), w_lmks_lid (1000),
    w_lmks_mouth (15000), w_lmks_iris (1000), w_lmks_oval (2000)
    w_exp (0.02), w_shape (0.3), w_tex (0.04), w_jaw (0.05)
    rotation_lr (0.2), translation_lr (0.003)
    optimize_shape (False), optimize_jaw (False)

Returned payload
----------------
``run`` returns ``{frame_id: frame}`` where ``frame_id`` is the zero-padded
video-phase frame counter (``'00000'...``, 0-based; the init-phase fits only
seed the parameters and are not returned) and each ``frame`` holds the fit
parameters as CPU float32 numpy arrays:

    exp (1, 100)      shape (1, 300)     tex (1, 140)      sh (1, 9, 3)
    eyes (1, 12)      eyelids (1, 2)     jaw (1, 6)
    camera_R (1, 6)   # 6D rotation
    camera_t (1, 3)   camera_fl (1, 1)   camera_pp (1, 2)
    global_step: int  # optimize_color iterations accumulated for this video
                      # (0-based; reset at the start of every run)

To rebuild the production per-video ``.tar`` payload, add ``img_size`` and
the opencv matrices (``pytorch3d.utils.opencv_from_cameras_projection`` of a
``PerspectiveCameras`` built from camera_R / camera_t / camera_fl /
camera_pp, image_size in NDC units) and call
``datasets.prediction_io.write_frames_tar``.

Removed vs the original tracker (I/O and viz only — no math):
config (yacs), GeneratorDataset, ``save_predictions_tar`` /
``save_checkpoint`` / ``save_canonical`` / ``create_output_folders`` /
``save_tensor``, intermediates (``intermediates_root``), config_name /
actor_name / save_folder, tensorboard, all visualization (render_shape,
get_heatmap, render_depth, mesh PLY/camera/pyramid dumps, the debug
renderer), the per-tracker shared-models cache (``share_models``), and the
``set_actor`` texture hook (it never fires in this pipeline: the actor path
is a video file, so ``<actor>/texture.png`` does not exist).

Numerics
--------
Same loss terms, weights, optimizer and iteration schedule as the
production tracker's eager branch (fresh fused Adam per level, 11 params,
per-iter camera matrices built op-for-op by the ported
``camera_matrices``, and the production ``raster_update`` fragment cache:
the dense term re-rasters every ``raster_update`` iters and interpolates
the cached, DETACHED fragments in between — the photometric gradient
therefore flows only through the per-vertex attribute channels, exactly as
in the production ``TrackerRasterizer``). Documented differences vs the
production eager path:

  1. Fresh ``LandmarksLoss`` / ``RegularizationLoss`` instances per level
     per frame (the original behavior). The production per-tracker instance
     cache exists only to keep torch.compile guards stable — there is no
     compile here, so nothing to stabilize; values are identical.
  2. Stock p3d ``rasterize_meshes`` (``bin_size=None`` heuristic) for the
     fragment refresh, instead of the deterministic z-tie-sort variant:
     the original racy z-tie winner class (1-2 edge pixels per refresh).
     The refresh cadence and the fragment detach are identical to
     production — only the refresh kernel differs.
  3. Plain gather / index_add backward (fragment interpolation, face
     vertices, vertex normals) instead of the fixed-order deterministic
     backward variants: the original 1-ulp cross-process race class.
  4. NDC vertices via p3d ``MeshRasterizer.transform`` (the reference
     chain) instead of the compiled ``_world_to_ndc`` replica.
  5. No torch.compile anywhere (equivalent to the production
     ``METRICAL_COMPILE=0`` axis).

Consequently cross-process bit-reproducibility is NOT claimed: the pipeline
carries the same documented 1-2 ulp wobble class as the original, and the
~5000-step Adam dynamics are chaotic (a 1e-5 perturbation blows up to O(1)
final-parameter differences). Acceptance is at the loss level, as for the
original.
"""

import os
import time
from pathlib import Path
from types import SimpleNamespace

# Must be set before cv2 is imported (OpenEXR video support).
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from pytorch3d.io import load_obj
from pytorch3d.renderer import (
    RasterizationSettings, PointLights, MeshRasterizer,
    rasterize_meshes, look_at_view_transform, PerspectiveCameras,
)
from pytorch3d.renderer.cameras import get_ndc_to_screen_transform
from pytorch3d.structures import Meshes
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from skimage.io import imread
from torch.utils.data import Dataset
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm

from flame.FLAME import FLAME, FLAMETex
from flame.mediapipe.landmarks import LIPS_LANDMARK_IDS, get_idx, NOSE_LANDMARK_IDS
from masking import Masking

MESH_FILE = 'data/head_template_mesh.obj'

# No module-level CUDA tensors in this file: anything device-bound is
# created on the active device at call time (the tracker's device or the
# input tensors' device), so the module imports and runs on whichever
# device the caller chooses (cpu / cuda:N).
# Plain numeric array in the npz — no pickle needed (verified); a missing
# file fails at import with a FileNotFoundError naming this exact path.
mediapipe_idx = np.load('flame/mediapipe/mediapipe_landmark_embedding.npz', allow_pickle=False, encoding='latin1')['landmark_indices'].astype(int)
left_iris_mp = [468, 469, 470, 471, 472]
right_iris_mp = [473, 474, 475, 476, 477]

# MediaPipe 105-pt set: nose region weight x8 (the original util constants,
# ported verbatim). Built per-device in LandmarksLoss.__init__ (the 68-pt
# masks and face_mask_mp belong to the legacy naive-forward path, which the
# tracker does not use).


def seed(rank=42):
    torch.manual_seed(rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(rank)
    cudnn.deterministic = True
    cudnn.benchmark = False
    np.random.seed(rank)


# ---------------------------------------------------------------------------
# Inlined math helpers (the util.py equivalents, plain eager, no compile)
# ---------------------------------------------------------------------------

def scale_lmks(opt_lmks, target_lmks, image_size):
    h, w = image_size
    size = torch.tensor([1 / w, 1 / h], device=opt_lmks.device).float()[None, None, ...]
    opt_lmks = opt_lmks * size
    target_lmks = target_lmks * size
    return opt_lmks, target_lmks


def lmk_loss(opt_lmks, target_lmks, image_size, lmk_mask):
    opt_lmks, target_lmks = scale_lmks(opt_lmks, target_lmks, image_size)
    diff = torch.pow(opt_lmks - target_lmks, 2)
    return (diff * lmk_mask).mean()


def camera_matrices(R6d, t, fl, pp, image_size):
    """Per-iter camera matrices (verbatim port of the op-for-op util math).

    Returns (M, E, Kp, R, Rinv):
      M    — world->screen (1,4,4); E — world->view (1,4,4), row-vector
              convention x @ E = x R + t (translation in the LAST ROW);
      Kp   — view->ndc projection, transposed for row vectors (1,4,4);
      R    — rotation_6d_to_matrix(R6d) (1,3,3);
      Rinv — R.transpose(1, 2), materialized contiguous.
    """
    R = rotation_6d_to_matrix(R6d)
    N = R.shape[0]
    dev, dt = R.device, R.dtype
    E = torch.zeros(N, 4, 4, device=dev, dtype=dt)
    E[:, :3, :3] = R
    E[:, 3, :3] = t
    E[:, 3, 3] = 1.0
    fl2 = fl if fl.shape[-1] == 2 else fl.expand(-1, 2)
    K = torch.zeros(N, 4, 4, device=dev, dtype=dt)
    K[:, 0, 0] = fl2[:, 0]
    K[:, 1, 1] = fl2[:, 1]
    K[:, 0, 2] = pp[:, 0]
    K[:, 1, 2] = pp[:, 1]
    K[:, 3, 2] = 1.0
    K[:, 2, 3] = 1.0
    Kp = K.transpose(1, 2).contiguous()
    P = E @ Kp
    size = image_size.view(-1, 2)
    height, width = size.unbind(1)
    scale = (size.min(dim=1).values - 0.0) / 2.0
    K2 = torch.zeros(N, 4, 4, device=dev, dtype=dt)
    K2[:, 0, 0] = scale
    K2[:, 1, 1] = scale
    K2[:, 0, 3] = -1.0 * (width - 0.0) / 2.0
    K2[:, 1, 3] = -1.0 * (height - 0.0) / 2.0
    K2[:, 2, 2] = 1.0
    K2[:, 3, 3] = 1.0
    K2s = K2.transpose(1, 2).contiguous()
    xyflip = torch.eye(4, device=dev, dtype=dt)
    xyflip[0, 0] = -1.0
    xyflip[1, 1] = -1.0
    K2s = K2s @ xyflip.view(1, 4, 4)
    M = P @ K2s
    Rinv = R.transpose(1, 2).contiguous()
    return M, E, Kp, R, Rinv


def pixel_loss(opt_img, target_img, mask=None):
    loss = (opt_img - target_img).abs()
    if mask is None:
        n_pixels = opt_img.size(2) * opt_img.size(3)
    else:
        loss = loss * mask
        n_pixels = torch.sum((mask[:, :1] > 0).float(), dim=[2, 3], keepdim=True)
        # Empty-mask guard: a batch element with no valid mask pixels
        # contributes 0 — the plain division would be 0/0 -> NaN and poison
        # the optimizer for the rest of the video. Numerically identical
        # (and sync-free) when the mask is non-empty.
        return torch.sum(loss) / torch.clamp_min(n_pixels, 1.0) * (n_pixels > 0).float()
    loss = torch.sum(loss) / n_pixels
    return loss


def get_gaussian_pyramid(levels, input, kernel_size, sigma):
    pyramid = []
    images = input.clone()
    for k, level in enumerate(reversed(levels)):
        image_size, iters = level
        size = [int(image_size[0]), int(image_size[1])]
        images = F.interpolate(images, size, mode="bilinear", align_corners=False)
        images = gaussian_blur(
            images,
            [kernel_size, kernel_size],
            sigma=[sigma, sigma] if sigma is not None else None,
        )
        pyramid.append((images, iters, size, image_size))

    return list(reversed(pyramid))


def round_up_to_odd(f):
    return int(np.ceil(f) // 2 * 2 + 1)


def get_aspect_ratio(images):
    h, w = images.shape[2:4]
    ratio = w / h
    if ratio > 1.0:
        return torch.tensor([1.0 / ratio, 1.0], device=images.device).float()[None]
    return torch.tensor([1.0, ratio], device=images.device).float()[None]


def sh_lighting(normal_images, sh_coeff, constant_factor):
    """9-term spherical-harmonic shading (plain eager math)."""
    N = normal_images
    sh = torch.stack([
        N[:, 0] * 0. + 1., N[:, 0], N[:, 1],
        N[:, 2], N[:, 0] * N[:, 1], N[:, 0] * N[:, 2],
        N[:, 1] * N[:, 2], N[:, 0] ** 2 - N[:, 1] ** 2, 3 * (N[:, 2] ** 2) - 1
    ], 1)  # [bz, 9, h, w]
    sh = sh * constant_factor[None, :, None, None]
    shading = torch.sum(sh_coeff[:, :, :, None, None] * sh[:, :, None, :, :], 1)  # [bz, 9, 3, h, w]
    return shading


def face_vertices(vertices, faces):
    """
    :param vertices: [batch size, number of vertices, 3]
    :param faces: [batch size, number of faces, 3]
    :return: [batch size, number of faces, 3, 3]
    """
    assert vertices.ndimension() == 3
    assert faces.ndimension() == 3
    assert vertices.shape[0] == faces.shape[0]
    assert vertices.shape[2] == 3
    assert faces.shape[2] == 3

    bs, nv = vertices.shape[:2]
    device = vertices.device
    faces = faces + (torch.arange(bs, dtype=torch.int32).to(device) * nv)[:, None, None]
    vertices = vertices.reshape((bs * nv, 3))
    # pytorch only supports long and byte tensors for indexing
    return vertices[faces.long()]


def vertex_normals(vertices, faces):
    """
    :param vertices: [batch size, number of vertices, 3]
    :param faces: [batch size, number of faces, 3]
    :return: [batch size, number of vertices, 3]
    """
    assert vertices.ndimension() == 3
    assert faces.ndimension() == 3
    assert vertices.shape[0] == faces.shape[0]
    assert vertices.shape[2] == 3
    assert faces.shape[2] == 3

    bs, nv = vertices.shape[:2]
    device = vertices.device
    normals = torch.zeros(bs * nv, 3).to(device)

    faces = (
        faces + (torch.arange(bs, dtype=torch.int32).to(device) * nv)[:, None, None]
    )  # expanded faces
    vertices_faces = vertices.reshape((bs * nv, 3))[faces.long()]

    faces = faces.view(-1, 3)
    vertices_faces = vertices_faces.view(-1, 3, 3)

    normals.index_add_(
        0,
        faces[:, 1].long(),
        torch.cross(
            vertices_faces[:, 2] - vertices_faces[:, 1],
            vertices_faces[:, 0] - vertices_faces[:, 1],
        ),
    )
    normals.index_add_(
        0,
        faces[:, 2].long(),
        torch.cross(
            vertices_faces[:, 0] - vertices_faces[:, 2],
            vertices_faces[:, 1] - vertices_faces[:, 2],
        ),
    )
    normals.index_add_(
        0,
        faces[:, 0].long(),
        torch.cross(
            vertices_faces[:, 1] - vertices_faces[:, 0],
            vertices_faces[:, 2] - vertices_faces[:, 0],
        ),
    )

    normals = F.normalize(normals, eps=1e-6, dim=1)
    normals = normals.reshape((bs, nv, 3))
    # pytorch only supports long and byte tensors for indexing
    return normals


# ---------------------------------------------------------------------------
# Losses (the util.py LandmarksLoss / RegularizationLoss bodies, plain eager;
# the weights are explicit arguments instead of a config object — see the
# module docstring)
# ---------------------------------------------------------------------------

class LandmarksLoss(nn.Module):
    left_iris_flame = [4597, 4542, 4510, 4603, 4570]
    right_iris_flame = [4051, 3996, 3964, 3932, 4028]

    def __init__(
        self,
        image_size,
        w_lmks_oval,
        w_lmks_68,
        w_lmks,
        w_lmks_mouth,
        w_lmks_lid,
        w_lmks_iris,
        image_lmksMP,
        image_lmks68,
        left_iris,
        right_iris,
        lmk_dense_mask,
        lmk_mask,
        mask_left_iris,
        mask_right_iris,
        device='cuda',
    ):
        super(LandmarksLoss, self).__init__()
        image_size = tuple(image_size)
        self.image_size = image_size
        self.w_lmks_oval = w_lmks_oval
        self.w_lmks_68 = w_lmks_68
        self.w_lmks = w_lmks
        self.w_lmks_mouth = w_lmks_mouth
        self.w_lmks_lid = w_lmks_lid
        self.w_lmks_iris = w_lmks_iris
        self.image_lmksMP = image_lmksMP
        self.image_lmks68 = image_lmks68
        self.left_iris = left_iris
        self.right_iris = right_iris
        self.lmk_dense_mask = lmk_dense_mask
        self.lmk_mask = lmk_mask
        self.mask_left_iris = mask_left_iris
        self.mask_right_iris = mask_right_iris

        # precompute (all constants on the active device, see ``device``)
        self._size = torch.tensor(
            [1 / image_size[1], 1 / image_size[0]], device=device
        ).float()[None, None, ...]
        self._target_lmks68 = image_lmks68 * self._size
        self._target_lmksMP = image_lmksMP * self._size
        self._oval_ids = torch.arange(17, device=device)
        self._upper_eyelid_lmk_ids = torch.tensor(
            [47, 46, 45, 29, 30, 31], device=device
        )
        self._lower_eyelid_lmk_ids = torch.tensor(
            [39, 40, 41, 25, 24, 23], device=device
        )
        self._target_diff_eyeMP = (
            self._target_lmksMP[:, self._upper_eyelid_lmk_ids, :]
            - self._target_lmksMP[:, self._lower_eyelid_lmk_ids, :]
        )
        self._mouth_ids = torch.tensor(get_idx(LIPS_LANDMARK_IDS), device=device)
        self._iris_flame_idx = torch.tensor(
            [self.left_iris_flame, self.right_iris_flame], device=device
        )
        # MediaPipe 105-pt set: nose region weight x8 (the original util
        # constants, ported verbatim), on the active device.
        self._nose_mask_mp = torch.ones([1, 105, 2], device=device).float()
        self._nose_mask_mp[:, get_idx(NOSE_LANDMARK_IDS), :] *= 8.0
        self._left_iris = left_iris * self._size
        self._right_iris = right_iris * self._size

    def forward(self, vertices, lmk68, lmkMP, cameras, M=None):
        # The camera is reduced to one plain (1, 4, 4) world->screen matrix:
        # tensor arguments keep the math identical to the original p3d
        # transform_points (append-ones, row-vector bmm, divide by w).
        # Call sites without a precomputed M keep the original p3d chain.
        if M is None:
            M = (
                cameras.get_full_projection_transform().get_matrix()
                @ get_ndc_to_screen_transform(cameras, True, self.image_size).get_matrix()
            )
        n_iris = self._iris_flame_idx.numel()
        n68 = lmk68.shape[1]
        points = torch.cat(
            [vertices[:, self._iris_flame_idx.view(-1), ...], lmk68, lmkMP], dim=1
        )
        # p3d Transform3d.transform_points, op-for-op (row-vector convention)
        ones = torch.ones(points.shape[0], points.shape[1], 1, device=points.device, dtype=points.dtype)
        proj = torch.cat([points, ones], dim=-1) @ M
        proj = proj / proj[..., 3:4].expand_as(proj)
        proj_points = proj[..., :2] * self._size

        proj_vertices = proj_points[:, :n_iris, ...]
        proj_lmks68 = proj_points[:, n_iris:n_iris + n68, ...]
        proj_lmksMP = proj_points[:, n_iris + n68:, ...]

        losses = {}

        # 68 landmarks
        diff68 = torch.pow(proj_lmks68 - self._target_lmks68, 2)
        diff68 = diff68 * self.lmk_mask
        losses["loss/lmk_oval"] = (
            diff68[:, self._oval_ids, :].mean() * self.w_lmks_oval
        )
        losses["loss/lmk_68"] = diff68.mean() * self.w_lmks_68

        # Mediapipe landmarks
        diffMP = torch.pow(proj_lmksMP - self._target_lmksMP, 2)
        diffMP = diffMP * self.lmk_dense_mask
        losses["loss/lmk_MP"] = diffMP.mul(self._nose_mask_mp).mean() * self.w_lmks
        losses["loss/lmk_mouth"] = (
            diffMP[:, self._mouth_ids, :].mean() * self.w_lmks_mouth
        )
        diff_eye = (
            proj_lmksMP[:, self._upper_eyelid_lmk_ids, :]
            - proj_lmksMP[:, self._lower_eyelid_lmk_ids, :]
        )
        diff_eye = torch.pow(diff_eye - self._target_diff_eyeMP, 2)
        diff_eye = diff_eye * self.lmk_dense_mask[:, self._upper_eyelid_lmk_ids, :]
        losses["loss/lmk_eye"] = diff_eye.mean() * self.w_lmks_lid

        # Vertices
        left_iris_flame = proj_vertices[:, : self._iris_flame_idx.shape[-1], ...]
        _diff = torch.pow(left_iris_flame - self._left_iris, 2)
        losses["loss/lmk_iris_left"] = (
            _diff.mul(self.mask_left_iris).mean() * self.w_lmks_iris
        )
        right_iris_flame = proj_vertices[:, self._iris_flame_idx.shape[-1]:, ...]
        _diff = torch.pow(right_iris_flame - self._right_iris, 2)
        losses["loss/lmk_iris_right"] = (
            _diff.mul(self.mask_right_iris).mean() * self.w_lmks_iris
        )
        return losses


class RegularizationLoss(nn.Module):
    def __init__(self, w_exp, w_jaw, w_shape, w_tex, mica_shape, device='cuda'):
        super().__init__()
        self.w_exp = w_exp
        self.w_jaw = w_jaw
        self.w_shape = w_shape
        self.w_tex = w_tex
        self.mica_shape = mica_shape
        self.I = torch.eye(3, device=device)[None].detach()
        self.I6D = matrix_to_rotation_6d(self.I)

    def forward(self, shape, exp, tex, eyes, jaw, eyelids, pp):
        right_eye, left_eye = eyes[:, :6], eyes[:, 6:]
        losses = {}
        losses['reg/exp'] = torch.sum(exp ** 2) * self.w_exp
        losses['reg/sym'] = torch.sum((right_eye - left_eye) ** 2) * 8.0
        losses['reg/jaw'] = torch.sum((self.I6D - jaw) ** 2) * self.w_jaw
        losses['reg/eye_lids'] = torch.sum((eyelids[:, 0] - eyelids[:, 1]) ** 2)
        losses['reg/eye_left'] = torch.sum((self.I6D - left_eye) ** 2)
        losses['reg/eye_right'] = torch.sum((self.I6D - right_eye) ** 2)
        losses['reg/shape'] = torch.sum((shape - self.mica_shape) ** 2) * self.w_shape
        losses['reg/tex'] = torch.sum(tex ** 2) * self.w_tex
        losses['reg/pp'] = torch.sum(pp ** 2)
        return losses


# ---------------------------------------------------------------------------
# Rasterizer / Renderer (plain p3d, original numerics — see module docstring)
# ---------------------------------------------------------------------------

def _interp_fragments(attributes, bary_coords, pix_to_face):
    """Plain barycentric fragment->pixel interpolation.

    pixel_vals[n, h, w, k, d] = sum_c bary[n, h, w, k, c]
                                * attributes[face(n, h, w, k), c, d]
    (op-for-op with the original gather formulation; B == 1 only, as in the
    original code — the gather rows are face-indexed, not batch-offset).
    Autograd supplies the plain gather/index_add backward (the original
    racy class, documented).
    """
    B, F_, three, D = attributes.shape
    assert B == 1 and three == 3 and bary_coords.shape[-1] == 3
    N, H, W, K, _ = bary_coords.shape
    p2f = pix_to_face.clamp(min=0)
    idx = p2f.view(N * H * W * K, 1, 1).expand(N * H * W * K, 3, D)
    pixel_face_vals = attributes.view(B * F_, 3, D).gather(0, idx).view(N, H, W, K, 3, D)
    return (bary_coords[..., None] * pixel_face_vals).sum(dim=-2)  # (N,H,W,K,D)


class EagerRasterizer(nn.Module):
    """Plain p3d rasterization + barycentric interpolation, with the
    production fragment cache.

    Mirrors ``tracker_rasterizer.TrackerRasterizer`` semantics: the rasterized
    fragments (barycentric coords, pix-to-face, zbuffer, visibility mask) are
    computed on a refresh and then REUSED for the following iters until the
    tracker calls ``reset()`` (every ``raster_update`` iters — see
    ``Tracker.optimize_color``). This is the original MICA behavior: the
    rasterize is the expensive part and is amortized over
    ``raster_update`` optimizer steps, so 7 of 8 dense iters interpolate the
    current attributes with up-to-7-steps-stale fragment weights.

    The cached fragments are DETACHED, exactly as in the production
    ``refresh()``: the dense photometric gradient therefore flows only
    through the per-vertex attribute channels (uv -> albedo, normals -> SH,
    NDC -> the grid_sample grid), never through the rasterize op's
    soft-differentiable bary/pix-to-face path. Rasterizing without detaching
    would add a whole extra photometric gradient into the geometry that the
    production tracker does not have.

    The refresh itself uses stock p3d ``rasterize_meshes`` (``bin_size=None``
    heuristic — the documented z-tie difference #2) with the tracker's exact
    settings (verified against the production path: blur_radius=0.0,
    faces_per_pixel=1, bin_size=None, max_faces_per_bin=None,
    perspective_correct=True, clip_barycentric_coords=False,
    cull_backfaces=True, z_clip_value=None, cull_to_frustum=False).
    """

    def __init__(self, image_size):
        super(EagerRasterizer, self).__init__()
        if torch.is_tensor(image_size):
            image_size = tuple(int(v) for v in image_size.flatten().tolist())
        settings = RasterizationSettings(
            image_size=(int(image_size[0]), int(image_size[1])),
            perspective_correct=True,
            cull_backfaces=True,
        )
        self.rasterizer = MeshRasterizer(raster_settings=settings)
        self.reset()

    def set_size(self, size):
        self.rasterizer.raster_settings.image_size = (int(size[0]), int(size[1]))

    def reset(self):
        """Invalidate the cached fragments; the next forward re-rasters.

        (The production reset site is the per-iter ``p % raster_update == 0``
        check in ``Tracker.optimize_color``; every pyramid level restarts its
        p-loop at 0, so a size change is always preceded by a reset.)
        """
        self.bary_coords = None
        self.pix_to_face = None
        self.zbuffer = None
        self._vismask = None

    def is_rasterize(self):
        return (
            self.bary_coords is None
            and self.pix_to_face is None
            and self.zbuffer is None
        )

    def transform(self, meshes_world, cameras):
        """World->NDC mesh transform (the p3d reference chain; delegates to
        the inner MeshRasterizer)."""
        return self.rasterizer.transform(meshes_world, cameras=cameras)

    def forward(self, meshes_world, attributes, cameras, ndc_meshes=None):
        if self.is_rasterize():
            if ndc_meshes is None:
                ndc_meshes = self.transform(meshes_world, cameras)
            settings = self.rasterizer.raster_settings
            pix_to_face, zbuf, bary_coords, _ = rasterize_meshes(
                ndc_meshes,
                image_size=settings.image_size,
                blur_radius=0.0,
                faces_per_pixel=1,
                bin_size=None,
                max_faces_per_bin=None,
                perspective_correct=True,
                clip_barycentric_coords=False,
                cull_backfaces=True,
                z_clip_value=None,
                cull_to_frustum=False,
            )
            # Cache the fragments DETACHED (op-for-op with the production
            # refresh()): the photometric backward sees them as constants.
            self.pix_to_face = pix_to_face.detach()
            self.bary_coords = bary_coords.detach()
            self.zbuffer = zbuf.permute(0, 3, 1, 2).detach()
            # Visibility only changes when the rasterization is refreshed.
            self._vismask = (self.pix_to_face > -1).float()

        pixel_vals = _interp_fragments(attributes, self.bary_coords, self.pix_to_face)
        mask = self.pix_to_face == -1
        pixel_vals[mask] = 0
        pixel_vals = pixel_vals[:, :, :, 0].permute(0, 3, 1, 2)
        out = torch.cat([pixel_vals, self._vismask[:, :, :, 0][:, None, :, :]], dim=1)
        return out, self.zbuffer


class Renderer(nn.Module):
    """Differentiable FLAME renderer (the original MICA formulation).

    Attribute layout (15 channels):
      0:3 uv,  3:6 ndc,  6:9 normals,  9:12 face mask,  12:15 rendering mask
    (+ the vismask channel appended by the rasterizer, read as alpha).
    """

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

        self.rasterizer = EagerRasterizer(image_size)
        self.masking = Masking()

        # faces
        self.register_buffer('faces', faces)
        self.register_buffer('raw_uvcoords', uvcoords)

        # uv coords
        uvcoords = torch.cat([uvcoords, uvcoords[:, :, 0:1] * 0. + 1.], -1)  # [bz, ntv, 3]
        uvcoords = uvcoords * 2 - 1
        uvcoords[..., 1] = -uvcoords[..., 1]
        face_uvcoords = face_vertices(uvcoords, uvfaces)
        self.register_buffer('uvcoords', uvcoords)
        self.register_buffer('uvfaces', uvfaces)
        self.register_buffer('face_uvcoords', face_uvcoords)

        # Static per-face masks, precomputed once (face + rendering masks).
        face_mask = face_vertices(self.masking.to_render_mask(self.masking.get_mask_face()), faces)
        render_mask = face_vertices(self.masking.get_mask_rendering(), faces)
        self.register_buffer('mask_attrs', torch.cat([face_mask, render_mask], -1))

        # shape colors
        colors = torch.tensor([74, 120, 168])[None, None, :].repeat(1, faces.max() + 1, 1).float() / 255.
        face_colors = face_vertices(colors, faces)
        self.register_buffer('face_colors', face_colors)

        ## lighting
        pi = np.pi
        sh_const = torch.tensor(
            [
                1 / np.sqrt(4 * pi),
                ((2 * pi) / 3) * (np.sqrt(3 / (4 * pi))),
                ((2 * pi) / 3) * (np.sqrt(3 / (4 * pi))),
                ((2 * pi) / 3) * (np.sqrt(3 / (4 * pi))),
                (pi / 4) * (3 / 2) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (3 / 2) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (3 / 2) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (3 / 2) * (np.sqrt(5 / (12 * pi))),
                (pi / 4) * (1 / 2) * (np.sqrt(5 / (4 * pi))),
            ],
            dtype=torch.float32,
        )
        self.register_buffer('constant_factor', sh_const)

    def set_size(self, size):
        self.rasterizer.set_size(size)

    def forward(self, vertices_world, albedos, lights, cameras):
        B = vertices_world.shape[0]
        assert B == 1  # the tracker's only batch size
        faces = self.faces.expand(B, -1, -1)

        meshes_world = Meshes(verts=vertices_world.float(), faces=faces.long())
        # p3d world->NDC transform (the reference chain)
        meshes_ndc = self.rasterizer.transform(meshes_world, cameras=cameras)
        vertices_ndc = meshes_ndc.verts_padded()
        face_vertices_ndc = face_vertices(vertices_ndc, faces)

        # Per-vertex normals (the original index_add formulation), gathered
        # to face corners. They feed only the (detached) normal_images
        # output, so no gradient flows through them in practice.
        face_normals = face_vertices(vertex_normals(vertices_world.float(), faces), faces)

        attributes = torch.cat(
            [
                self.face_uvcoords.expand(B, -1, -1, -1),
                face_vertices_ndc,
                face_normals,
                self.mask_attrs.expand(B, -1, -1, -1),
            ],
            -1,
        )
        rendering, zbuffer = self.rasterizer(meshes_world, attributes, cameras=cameras, ndc_meshes=meshes_ndc)

        uvcoords_images = rendering[:, 0:3, :, :].detach()
        ndc_vertices_images = rendering[:, 3:6, :, :]
        normal_images = rendering[:, 6:9, :, :].detach()
        mask_images_mesh = rendering[:, 9:12, :, :].detach()
        mask_images_rendering = rendering[:, 12:15, :, :].detach()
        alpha_images = rendering[:, -1, :, :][:, None, :, :].detach()

        # Dense photometric tail (uv->albedo/mask grid_sample + SH shading)
        grid = uvcoords_images.permute(0, 2, 3, 1)[:, :, :, :2]
        albedo_images = F.grid_sample(albedos, grid, align_corners=False).float()
        # self.mask is (1, 3, H, W) — expand (not repeat) is value-identical
        # for B == 1 without the copy.
        mask_images = F.grid_sample(self.mask, grid, align_corners=False).expand(B, -1, -1, -1).float()
        shading_images = sh_lighting(normal_images, lights, self.constant_factor)
        images = albedo_images * shading_images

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


# ---------------------------------------------------------------------------
# VideoDataset (the standalone, config-free port of
# datasets/image_dataset.py's class — see the module docstring)
# ---------------------------------------------------------------------------

class VideoDecodeError(RuntimeError):
    """A video frame could not be decoded (corrupt or truncated video).

    Raised by :class:`VideoDataset` so a batch worker can record the
    failed video and continue with the next one instead of losing the
    whole process (the legacy behavior was ``exit(1)``).
    """


class VideoDataset(Dataset):
    """Frames of a video that is already cropped and resized to
    ``image_size``.

    All small inputs (identity, 68-pt and MediaPipe-478 dense landmarks)
    are preloaded tensors; the video frames themselves are the only
    on-disk input and are decoded on demand (never cached). No
    crop/resize is applied anywhere — the input to ``__getitem__`` is
    exactly the decoded frame.

    Failures never call ``exit()`` — they raise so a batch worker can
    record the bad video and move on: ``FileNotFoundError`` if the video
    cannot be opened, ``ValueError`` if its dimensions differ from
    ``image_size``, the landmark/identity tensors have the wrong shape or
    do not cover the selected frames, or ``begin_frames``/``end_frames``
    leave no frames, ``VideoDecodeError`` if a frame cannot be decoded.
    """

    def __init__(self, video_path, identity, lmks68, lmks_dense,
                 image_size, begin_frames=0, end_frames=0):
        # Input validation up front: malformed tensors would otherwise
        # surface later as opaque indexing/CUDA errors mid-run.
        if identity.ndim != 1:
            raise ValueError(
                f'identity must be a 1-D tensor, got shape {tuple(identity.shape)}')
        if lmks68.ndim != 3 or tuple(lmks68.shape[1:]) != (68, 2):
            raise ValueError(
                f'lmks68 must have shape (T, 68, 2), got {tuple(lmks68.shape)}')
        if lmks_dense.ndim != 3 or tuple(lmks_dense.shape[1:]) != (478, 2):
            raise ValueError(
                f'lmks_dense must have shape (T, 478, 2), got {tuple(lmks_dense.shape)}')
        if begin_frames < 0 or end_frames < 0:
            raise ValueError(
                f'begin_frames/end_frames must be >= 0, got '
                f'{begin_frames}/{end_frames}')

        self.video_path = Path(video_path)
        self.identity = identity            # (300,) float tensor
        self.lmks = lmks68                  # (T, 68, 2) float tensor
        self.dense_lmks = lmks_dense        # (T, 478, 2) float tensor
        image_size = (int(image_size[0]), int(image_size[1]))  # (h, w)
        self.image_size = image_size

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            logger.error(f'[VideoDataset] Cannot open video: {self.video_path}')
            raise FileNotFoundError(f'Cannot open video: {self.video_path}')
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.num_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ih, iw = self.image_size
        if (w, h) != (iw, ih):
            logger.error(f'[VideoDataset] Video is {w}x{h} but image_size is '
                         f'[{ih}, {iw}]; provide a pre-cropped/pre-resized video.')
            raise ValueError(
                f'video {self.video_path} is {w}x{h} but image_size is '
                f'[{ih}, {iw}]; provide a pre-cropped/pre-resized video')
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._last = -1

        # Same begin/end slicing semantics as the file-based dataset
        if end_frames == 0:
            self.indices = list(range(begin_frames, self.num_frames))
        else:
            self.indices = list(range(begin_frames, self.num_frames - end_frames))
        if len(self.indices) == 0:
            raise ValueError(
                f'video {self.video_path} ({self.num_frames} frames): '
                f'begin_frames={begin_frames} end_frames={end_frames} leave no '
                f'frames to track')
        # __getitem__ indexes the landmark tensors directly by decoded frame
        # id, so they must cover every selected frame — check up front with
        # an actionable message instead of an opaque index error mid-run.
        max_frame = self.indices[-1]
        if lmks68.shape[0] <= max_frame or lmks_dense.shape[0] <= max_frame:
            raise ValueError(
                f'video {self.video_path} needs landmarks up to frame '
                f'{max_frame}, but lmks68 has {lmks68.shape[0]} rows and '
                f'lmks_dense has {lmks_dense.shape[0]} rows')
        logger.info(f'[VideoDataset] Initialized with {len(self.indices)} frames...')

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __len__(self):
        return len(self.indices)

    def _read(self, orig):
        # Sequential reads keep the decoder streaming; anything else seeks.
        if orig == self._last + 1:
            ret, image = self._cap.read()
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, orig)
            ret, image = self._cap.read()
        if not ret:
            logger.error(f'[VideoDataset] Failed to read frame {orig} from {self.video_path}')
            raise VideoDecodeError(
                f'Failed to read frame {orig} from {self.video_path}')
        self._last = orig
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index):
        orig = self.indices[index]
        image = self._read(orig)
        image = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)
        return {
            'image': image,
            'lmk': self.lmks[orig],
            'dense_lmk': self.dense_lmks[orig],
            'shape': self.identity,
        }


class CameraOptimization(nn.Module):
    """The init-phase camera fit, extracted from ``Tracker.optimize_camera``.

    Holds DIRECT REFERENCES to the four optimized camera parameters
    (``t``, ``R``, ``focal_length``, ``principal_point``) — canonical
    objects for the Tracker's lifetime (created once in
    ``Tracker.__init__``; every video only resets their VALUES in place
    via ``Tracker.reset_parameters``) — so one instance is applicable to
    every video the Tracker runs. Everything else it needs (the FLAME
    model, the fixed shape/exp/eyes/jaw parameters, the image size, the
    frame counter) is read through the Tracker reference at call time.

    Do not call ``.to()`` / ``.cuda()`` on this module: the shared
    parameters are already on the Tracker's device (assigning them to
    this nn.Module's attributes registers them in ``_parameters``).
    """

    def __init__(self, tracker, t, R, focal_length, principal_point):
        super().__init__()
        self.tracker = tracker
        # The optimized parameters (nn.Parameter refs; auto-registered by
        # nn.Module.__setattr__ — they are exactly this module's params).
        self.t = t
        self.R = R
        self.focal_length = focal_length
        self.principal_point = principal_point

    def forward(self, batch, steps=1000):
        tkr = self.tracker
        images, landmarks, landmarks_dense, lmk_dense_mask, lmk_mask, *_ = tkr.parse_batch(batch)

        h, w = tkr.image_size

        params = [{'params': [self.t, self.R, self.focal_length, self.principal_point], 'lr': 0.05}]

        optimizer = torch.optim.Adam(params, fused=True)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.1)

        frame = tkr.frame
        for it in range(steps):
            tkr.cameras = PerspectiveCameras(
                device=tkr.device,
                principal_point=self.principal_point,
                focal_length=self.focal_length,
                R=rotation_6d_to_matrix(self.R), T=self.t,
                image_size=tkr.image_size_t
            )
            _, lmk68, lmkMP = tkr.flame(cameras=torch.inverse(tkr.cameras.R), shape_params=tkr.shape, expression_params=tkr.exp, eye_pose_params=tkr.eyes, jaw_pose_params=tkr.jaw)
            points68 = tkr.cameras.transform_points_screen(lmk68)[..., :2]
            pointsMP = tkr.cameras.transform_points_screen(lmkMP)[..., :2]

            losses = {}
            losses['pp_reg'] = torch.sum(self.principal_point ** 2)
            losses['lmk68'] = lmk_loss(points68, landmarks[..., :2], [h, w], lmk_mask) * tkr.w_lmks
            losses['lmkMP'] = lmk_loss(pointsMP, landmarks_dense[..., :2], [h, w], lmk_dense_mask) * tkr.w_lmks

            all_loss = 0.
            for key in losses.keys():
                all_loss = all_loss + losses[key]
            losses['all_loss'] = all_loss

            # Failure detection: fail fast with context instead of stepping
            # a non-finite loss (which would poison the optimizer).
            if not torch.isfinite(all_loss):
                raise FloatingPointError(
                    f'non-finite all_loss {all_loss.item():.6g} in camera fit '
                    f'(keyframe {frame}, iter {it})')
            optimizer.zero_grad()
            all_loss.backward()
            optimizer.step()
            scheduler.step()
            tkr.frame += 1

        tkr.frame = 0


class FrameOptimization(nn.Module):
    """The per-frame pyramid fit, extracted from ``Tracker.optimize_color``.

    Holds DIRECT REFERENCES to the eleven optimized parameters
    (``shape``, ``exp``, ``eyes``, ``eyelids``, ``jaw``, ``tex``, ``sh``,
    ``t``, ``R``, ``focal_length``, ``principal_point``) — canonical objects
    for the Tracker's lifetime (created once in ``Tracker.__init__``; every
    video only resets their VALUES in place via
    ``Tracker.reset_parameters``, and ``Tracker.update`` syncs them in place
    too) — so one instance is applicable to every video the Tracker runs.
    Everything else it needs (the FLAME model, the diff renderer, the
    camera, the loss weights, the ``mica_shape`` regularization anchor, the
    ``is_initializing`` flag, the global-step counter) is read through the
    Tracker reference at call time. Pyramid construction stays on the
    Tracker because the per-level iteration counts are phase-dependent
    (``steps * 2`` in the init phase, ``steps`` in the video phase).

    Do not call ``.to()`` / ``.cuda()`` on this module: the shared
    parameters are already on the Tracker's device (assigning them to
    this nn.Module's attributes registers them in ``_parameters``).
    """

    def __init__(self, tracker, shape, exp, eyes, eyelids, jaw, tex, sh,
                 t, R, focal_length, principal_point):
        super().__init__()
        self.tracker = tracker
        # The optimized parameters (nn.Parameter refs; auto-registered by
        # nn.Module.__setattr__ — they are exactly this module's params).
        self.shape = shape
        self.exp = exp
        self.eyes = eyes
        self.eyelids = eyelids
        self.jaw = jaw
        self.tex = tex
        self.sh = sh
        self.t = t
        self.R = R
        self.focal_length = focal_length
        self.principal_point = principal_point

    def _get_param(self, name, param_groups):
        for param in param_groups:
            if name in param['name']:
                return param['params'][param['name'].index(name)]
        return getattr(self, name)

    def forward(self, batch, pyramid, params_func):
        """One pyramid fit. Pure eager: a fresh fused Adam per level, fresh
        loss instances per level per frame (the original behavior), per-iter
        camera matrices from the ported camera_matrices, stock p3d
        rendering for the dense term."""
        tkr = self.tracker
        (images, landmarks, landmarks_dense, lmk_dense_mask, lmk_mask,
         left_iris, right_iris, mask_left_iris, mask_right_iris) = tkr.parse_batch(batch)

        aspect_ratio = get_aspect_ratio(images)
        h, w = images.shape[2:4]
        square = h == w

        for k, level in enumerate(pyramid):
            img, iters, size, image_size = level

            # Optimizer per step. fused=True: single CUDA kernel for the ~10
            # tiny params, and it avoids the foreach path's per-step GPU->CPU
            # syncs.
            optimizer = torch.optim.Adam(params_func(), fused=True)
            params = optimizer.param_groups

            shape = self._get_param('shape', params)
            exp = self._get_param('exp', params)
            eyes = self._get_param('eyes', params)
            eyelids = self._get_param('eyelids', params)
            jaw = self._get_param('jaw', params)
            tex = self._get_param('tex', params)
            sh = self._get_param('sh', params)
            t = self._get_param('t', params)
            R = self._get_param('R', params)
            fl = self._get_param('focal_length', params)
            pp = self._get_param('principal_point', params)
            flipped = torch.flip(img, [2, 3])

            scale = image_size[0] / h
            tkr.diff_renderer.set_size(size)

            image_lmks68 = landmarks * scale
            image_lmksMP = landmarks_dense * scale
            left_iris = left_iris * scale
            right_iris = right_iris * scale
            mask_left_iris = mask_left_iris * scale
            mask_right_iris = mask_right_iris * scale

            # Fresh loss instances per level per frame (the original
            # behavior; no compile guards to stabilize, values identical).
            landmark_loss = LandmarksLoss(
                image_size=image_size,
                w_lmks_oval=tkr.w_lmks_oval,
                w_lmks_68=tkr.w_lmks_68,
                w_lmks=tkr.w_lmks,
                w_lmks_mouth=tkr.w_lmks_mouth,
                w_lmks_lid=tkr.w_lmks_lid,
                w_lmks_iris=tkr.w_lmks_iris,
                image_lmksMP=image_lmksMP,
                image_lmks68=image_lmks68,
                left_iris=left_iris,
                right_iris=right_iris,
                lmk_dense_mask=lmk_dense_mask,
                lmk_mask=lmk_mask,
                mask_left_iris=mask_left_iris,
                mask_right_iris=mask_right_iris,
                device=tkr.device
            )
            regularization_loss = RegularizationLoss(
                tkr.w_exp, tkr.w_jaw, tkr.w_shape, tkr.w_tex,
                mica_shape=tkr.mica_shape, device=tkr.device)

            # Build the camera once per level instead of per iter. p3d
            # stores T / focal_length / principal_point as storage-sharing
            # views over the tensors we pass in, so Adam's in-place steps on
            # t/fl/pp are visible to the camera every iter without
            # rebuilding it. R is the one tensor whose identity changes each
            # step (rotation_6d_to_matrix allocates fresh), so only R is
            # reassigned per iter.
            size_list = image_size.tolist()
            tkr.cameras = PerspectiveCameras(
                device=tkr.device,
                principal_point=pp,
                focal_length=fl,
                R=rotation_6d_to_matrix(R), T=t,
                image_size=(size_list,)
            )
            image_size_t = torch.tensor(size_list, device=tkr.device)

            dense = k > 0 or tkr.is_initializing

            for p in range(iters):
                # Production schedule (tracker.py, eager branch): refresh the
                # rasterized fragments every raster_update iters; the dense
                # term interpolates the cached (detached) fragments in
                # between. Runs even on the non-dense level (harmless: no
                # rasterizer call there), exactly as in production.
                if p % tkr.raster_update == 0:
                    tkr.diff_renderer.rasterizer.reset()
                # Per-iter camera math as one op-for-op region. Rmat keeps
                # the hoisted camera object current for the p3d
                # rasterization.
                M, E, Kp, Rmat, Rinv = tkr._camera_matrices(R, t, fl, pp, image_size_t)
                tkr.cameras.R = Rmat
                vertices, lmk68, lmkMP = tkr.flame(
                    cameras=Rinv,
                    shape_params=shape,
                    expression_params=exp,
                    eye_pose_params=eyes,
                    jaw_pose_params=jaw,
                    eyelid_params=eyelids
                )
                losses = {}
                losses.update(landmark_loss(vertices, lmk68, lmkMP, tkr.cameras, M=M))
                losses.update(regularization_loss(shape, exp, tex, eyes, jaw, eyelids, pp))

                # Dense term (look at the pyr_levels kwarg)
                if dense:
                    albedos = tkr.flametex(tex)
                    ops = tkr.diff_renderer(vertices, albedos, sh, tkr.cameras)

                    # Photometric dense term
                    grid = ops['position_images'].permute(0, 2, 3, 1)[:, :, :, :2]
                    if square:
                        sampled_image = F.grid_sample(flipped, grid, align_corners=False)
                    else:
                        sampled_image = F.grid_sample(flipped, grid * aspect_ratio, align_corners=False)

                    losses['loss/pho'] = pixel_loss(ops['images'], sampled_image, tkr.parse_mask(ops)) * tkr.w_pho

                all_loss = tkr.reduce_loss(losses)
                # Failure detection: a non-finite loss would poison the
                # optimizer (and the rest of the video) if stepped. Fail
                # fast with the frame/level/iter context instead.
                if not torch.isfinite(all_loss):
                    raise FloatingPointError(
                        f'non-finite all_loss {all_loss.item():.6g} at frame '
                        f'{tkr.frame}, level {k}, iter {p}')
                optimizer.zero_grad()
                all_loss.backward()
                optimizer.step()

                tkr.global_step += 1

            # Level end: export the final iter's post-step state via the
            # self.update at the end of every level (the original semantics).
            tkr.update(optimizer.param_groups)

        # The last level's final-iter all_loss (the pre-step value the
        # optimizer last saw) — the frame's loss for run() metrics.
        return all_loss.item()


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class Tracker(object):
    """Pure-eager, config-free FLAME tracker (standalone; see the module
    docstring for the full API and payload contract).

    One Tracker owns one model bundle for its whole life. ``run`` takes one
    :class:`VideoDataset` (this module's class), tracks the video, releases
    the decoder, and returns the per-frame fit parameters as CPU numpy
    arrays. Call ``run`` again with the next video on the same instance:
    the per-video state is reset at the start of each run, so a single
    Tracker can process many videos at a flat VRAM footprint.
    """

    def __init__(self, device='cuda:0',
                 image_size=(512, 512),
                 num_shape_params=300, num_exp_params=100, tex_params=140,
                 uv_mask_size=2048,
                 flame_geom_path='data/FLAME2023/flame2023.pkl',
                 flame_lmk_path='data/landmark_embedding.npy',
                 tex_space_path='data/FLAME2023/TextureSpace/FLAME_texture.npz',
                 pyr_levels=((1.0, 160), (0.25, 40), (0.5, 40), (1.0, 70)),
                 raster_update=8,
                  kernel_size=7, sigma=9.0, keyframes=(0,),
                 w_pho=350, w_lmks=7000, w_lmks_68=1000, w_lmks_lid=1000,
                 w_lmks_mouth=15000, w_lmks_iris=1000, w_lmks_oval=2000,
                 w_exp=0.02, w_shape=0.3, w_tex=0.04, w_jaw=0.05,
                 rotation_lr=0.2, translation_lr=0.003,
                 optimize_shape=False, optimize_jaw=False,
                  progress=True):
        self.device = device
        # (h, w)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.num_shape_params = num_shape_params
        self.num_exp_params = num_exp_params
        self.tex_params = tex_params
        self.uv_mask_size = int(uv_mask_size)
        self.flame_geom_path = flame_geom_path
        self.flame_lmk_path = flame_lmk_path
        self.tex_space_path = tex_space_path
        self.pyr_levels = pyr_levels
        self.raster_update = int(raster_update)
        if self.raster_update < 1:
            raise ValueError(
                f'raster_update must be >= 1 (it is a modulo divisor), '
                f'got {raster_update!r}')
        if self.image_size[0] < 1 or self.image_size[1] < 1:
            raise ValueError(
                f'image_size must be positive (h, w), got {image_size!r}')
        if len(pyr_levels) == 0 or any(
                not (scale > 0 and int(steps) > 0) for scale, steps in pyr_levels):
            raise ValueError(
                'pyr_levels must be a non-empty sequence of (scale, iters) '
                f'pairs with scale > 0 and iters > 0, got {pyr_levels!r}')
        if (not isinstance(kernel_size, (int, np.integer)) or kernel_size < 1
                or kernel_size % 2 == 0):
            raise ValueError(
                f'kernel_size must be an odd positive integer, got {kernel_size!r}')
        if sigma != -1 and sigma <= 0:
            raise ValueError(
                f'sigma must be positive or -1 (no blur), got {sigma!r}')
        # Deployment-safe startup check: every asset file must exist before
        # any GPU allocation or model construction.
        for label, path in (
                ('FLAME geometry (flame_geom_path)', self.flame_geom_path),
                ('FLAME landmark embedding (flame_lmk_path)', self.flame_lmk_path),
                ('FLAME texture space (tex_space_path)', self.tex_space_path),
                ('head template mesh (MESH_FILE)', MESH_FILE)):
            if not os.path.isfile(path):
                raise FileNotFoundError(f'{label} not found: {path!r}')
        self.kernel_size = kernel_size
        self.sigma = None if sigma == -1 else sigma
        self.keyframes = tuple(keyframes)
        self.w_pho = w_pho
        self.w_lmks = w_lmks
        self.w_lmks_68 = w_lmks_68
        self.w_lmks_lid = w_lmks_lid
        self.w_lmks_mouth = w_lmks_mouth
        self.w_lmks_iris = w_lmks_iris
        self.w_lmks_oval = w_lmks_oval
        self.w_exp = w_exp
        self.w_shape = w_shape
        self.w_tex = w_tex
        self.w_jaw = w_jaw
        self.rotation_lr = rotation_lr
        self.translation_lr = translation_lr
        self.optimize_shape = optimize_shape
        self.optimize_jaw = optimize_jaw
        # Optional per-frame tqdm bar in run() (disable for headless jobs).
        self.progress = bool(progress)

        # NOTE: cameras use the p3d 0.7.8 default in_ndc=True — fl/pp are in
        # NDC units (fl initialized to 5000/image_size, pp=(0,0)), matching
        # the production environment exactly. Do NOT pass in_ndc=False.
        self.cameras = PerspectiveCameras()
        self.image_size_t = torch.tensor(
            [[self.image_size[0], self.image_size[1]]], device=device
        )

        h, w = self.image_size
        # FLAME / FLAMETex read exactly these fields from their config
        # object; the adapter below is that object (flame/FLAME.py is
        # unchanged, no yacs involved).
        flame_config = SimpleNamespace(
            flame_geom_path=flame_geom_path,
            flame_lmk_path=flame_lmk_path,
            tex_space_path=tex_space_path,
            num_shape_params=num_shape_params,
            num_exp_params=num_exp_params,
            tex_params=tex_params,
            image_size=(h, w),
        )
        # The model bundle: built once, shared by every run() on this
        # instance (one bundle per Tracker — flat VRAM across videos).
        self.flame = FLAME(flame_config).to(device)
        self.flametex = FLAMETex(flame_config).to(device)
        self.diff_renderer = Renderer(
            (h, w), obj_filename=MESH_FILE, uv_mask_size=self.uv_mask_size,
        ).to(device)
        self.faces = load_obj(MESH_FILE)[1]
        self.lights = PointLights(
            device=device,
            location=((0.0, 0.0, 5.0),),
            ambient_color=((0.5, 0.5, 0.5),),
            diffuse_color=((0.5, 0.5, 0.5),),
        )

        # Per-iter camera math (ported camera_matrices): plain eager function
        # (no compile), the same op-for-op matrices.
        self._camera_matrices = camera_matrices

        # Canonical parameter objects: created exactly ONCE here (with a
        # placeholder identity — the per-video identity is copied in place
        # in optimize_camera). Every run() resets their VALUES in place at
        # video start (reset_parameters), so every video starts from
        # exactly the same initial parameters and the objects stay stable
        # for this Tracker's life (CameraOptimization and FrameOptimization
        # reference them).
        self.mica_shape = torch.zeros(1, self.num_shape_params, device=device)
        self.create_parameters()
        # The init-phase camera fit as a standalone module: one instance
        # serves every run() (see the class docstring).
        self.camera_optimization = CameraOptimization(
            self, self.t, self.R, self.focal_length, self.principal_point)
        # The per-frame pyramid fit as a standalone module: one instance
        # serves every run() (see the class docstring).
        self.frame_optimization = FrameOptimization(
            self, self.shape, self.exp, self.eyes, self.eyelids, self.jaw,
            self.tex, self.sh, self.t, self.R, self.focal_length,
            self.principal_point)

        # Per-video state (reset at the start of every run).
        self.frame = 0
        self.global_step = 0
        self.is_initializing = False

    def run(self, video: VideoDataset):
        """Track one video and RETURN its per-frame fit parameters.

        Returns ``{frame_id: frame-dict}`` (see the module docstring,
        "Returned payload"). Nothing is written to disk. The video decoder
        is closed when the run finishes (or fails). Per-video state
        (frame counter, global step, parameters) is reset at the start, so
        the same Tracker can be reused for the next video. An empty
        ``keyframes``, keyframes outside the dataset's frame range, or an
        identity whose length does not match ``num_shape_params`` raise
        ``ValueError``.

        Structured per-video metrics are stored in
        ``self.last_run_metrics`` — keys ``video``, ``num_frames``,
        ``frames``, ``elapsed_s``, ``final_loss``, ``avg_loss``,
        ``global_step``, ``gpu_peak_mb`` (None on CPU), ``failed_frame``
        and ``reason`` (the last two None on success) — and logged as one
        summary line. The per-frame tqdm bar runs when the Tracker was
        created with ``progress=True`` (the default).
        """
        if not isinstance(video, VideoDataset):
            raise TypeError(
                f'run() expects a tracker_eager_2023.VideoDataset, got {type(video).__name__}'
            )
        # Config/input validation (the dataset validates its own tensors):
        # keyframes must be valid frame ids of THIS dataset, and the
        # identity length must match this Tracker's num_shape_params.
        if any(not isinstance(j, (int, np.integer)) or not (0 <= j < len(video))
               for j in self.keyframes):
            raise ValueError(
                f'keyframes {self.keyframes} contain entries outside the '
                f'dataset frame range 0..{len(video) - 1}')
        if video.identity.shape[0] != self.num_shape_params:
            raise ValueError(
                f'identity has {video.identity.shape[0]} shape parameters but '
                f'this Tracker was configured with '
                f'num_shape_params={self.num_shape_params}')
        self.frame = 0
        self.global_step = 0
        preds = {}
        frame_losses = []
        is_cuda = torch.device(self.device).type == 'cuda'
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.monotonic()
        try:
            self._initialize_tracking(video)
            # The video phase re-fits every frame from 0 and records exactly
            # those fits (frame ids 0..N-1). The init-phase fits are used
            # only to seed the parameters, so they are not recorded.
            self.frame = 0
            self._optimize_video(video, preds, frame_losses)
        except Exception as e:
            # Record the failure in last_run_metrics (same key set as the
            # success metrics; loss fields are None), then re-raise (this
            # module never swallows errors).
            self.last_run_metrics = {
                'video': str(video.video_path),
                'num_frames': len(video),
                'frames': len(preds),
                'elapsed_s': round(time.monotonic() - t0, 3),
                'final_loss': None,
                'avg_loss': None,
                'global_step': self.global_step,
                'gpu_peak_mb': (
                    torch.cuda.max_memory_allocated(self.device) / 2 ** 20
                    if is_cuda else None),
                'failed_frame': self.frame,
                'reason': f'{type(e).__name__}: {e}',
            }
            raise
        finally:
            video.close()
        self.last_run_metrics = {
            'video': str(video.video_path),
            'num_frames': len(video),
            'frames': len(preds),
            'elapsed_s': round(time.monotonic() - t0, 3),
            'final_loss': frame_losses[-1],
            'avg_loss': float(sum(frame_losses) / len(frame_losses)),
            'global_step': self.global_step,
            'gpu_peak_mb': (
                torch.cuda.max_memory_allocated(self.device) / 2 ** 20
                if is_cuda else None),
            'failed_frame': None,
            'reason': None,
        }
        logger.info(
            f'[run] {self.last_run_metrics["video"]}: {len(preds)} frames '
            f'in {self.last_run_metrics["elapsed_s"]}s, avg all_loss '
            f'{self.last_run_metrics["avg_loss"]:.6f}, gpu peak '
            f'{self.last_run_metrics["gpu_peak_mb"]:.0f} MB'
        )
        return preds

    def close(self):
        """API-symmetric no-op. ``run`` already closed the video decoder
        (its ``finally`` block), and the model bundle lives for the life
        of this Tracker by design — release it with ``del tracker;
        torch.cuda.empty_cache(); gc.collect()``."""

    def _record_frame(self):
        """The current frame's fit parameters as CPU float32 numpy arrays
        (the run() payload)."""
        return {
            'exp': self.exp.detach().cpu().numpy(),
            'shape': self.shape.detach().cpu().numpy(),
            'tex': self.tex.detach().cpu().numpy(),
            'sh': self.sh.detach().cpu().numpy(),
            'eyes': self.eyes.detach().cpu().numpy(),
            'eyelids': self.eyelids.detach().cpu().numpy(),
            'jaw': self.jaw.detach().cpu().numpy(),
            'camera_R': self.R.detach().cpu().numpy(),
            'camera_t': self.t.detach().cpu().numpy(),
            'camera_fl': self.focal_length.detach().cpu().numpy(),
            'camera_pp': self.principal_point.detach().cpu().numpy(),
            'global_step': self.global_step,
        }

    def to_cuda(self, batch, unsqueeze=False):
        for key in batch.keys():
            if torch.is_tensor(batch[key]):
                batch[key] = batch[key].to(self.device)
                if unsqueeze:
                    batch[key] = batch[key][None]

        return batch

    def create_parameters(self):
        bz = 1
        I = torch.eye(3, device=self.device)[None].detach()
        R, T = look_at_view_transform(dist=1.0)
        self.R = nn.Parameter(matrix_to_rotation_6d(R).to(self.device))
        self.t = nn.Parameter(T.to(self.device))
        # Note: shape starts equal to mica_shape; reset_parameters()
        # re-copies it in place per video (same object). It is only
        # optimized through cloned parameters in the optimizer groups.
        # mica_shape stays a plain requires_grad=False tensor for the
        # Tracker's life (the fixed shape-regularization target, never an
        # optimization parameter), so shape gets its own storage via
        # clone().
        self.shape = nn.Parameter(self.mica_shape.clone())
        self.tex = nn.Parameter(torch.zeros(bz, self.tex_params).float().to(self.device))
        self.exp = nn.Parameter(torch.zeros(bz, self.num_exp_params).float().to(self.device))
        self.sh = nn.Parameter(torch.zeros(bz, 9, 3).float().to(self.device))
        self.focal_length = nn.Parameter(torch.tensor([[5000 / self.image_size[0]]]).to(self.device))
        self.principal_point = nn.Parameter(torch.zeros(bz, 2).float().to(self.device))
        self.eyes = nn.Parameter(torch.cat([matrix_to_rotation_6d(I), matrix_to_rotation_6d(I)], dim=1))
        self.jaw = nn.Parameter(matrix_to_rotation_6d(I))
        self.eyelids = nn.Parameter(torch.zeros(bz, 2).float().to(self.device))

    def reset_parameters(self):
        # In-place value resets (no .data): the canonical parameter objects
        # and their storage stay fixed for the Tracker's lifetime — that is
        # what keeps the extracted modules' __init__ references valid across
        # videos.
        I = torch.eye(3, device=self.device)[None].detach()
        R, T = look_at_view_transform(dist=1.0, device=self.device)
        with torch.no_grad():
            self.R.copy_(matrix_to_rotation_6d(R))
            self.t.copy_(T)
            self.shape.copy_(self.mica_shape)
            self.tex.zero_()
            self.exp.zero_()
            self.sh.zero_()
            self.focal_length.copy_(
                torch.tensor([[5000 / self.image_size[0]]]).to(self.device))
            self.principal_point.zero_()
            self.eyes.copy_(
                torch.cat([matrix_to_rotation_6d(I), matrix_to_rotation_6d(I)], dim=1))
            self.jaw.copy_(matrix_to_rotation_6d(I))
            self.eyelids.zero_()

    def parse_mask(self, ops):
        return ops['mask_images_rendering'].detach()

    def update(self, param_groups):
        # In-place sync: same values as the old per-level re-assignment, but
        # the canonical parameter objects stay stable for the Tracker's
        # lifetime — that is what lets CameraOptimization and
        # FrameOptimization keep their __init__ references valid across
        # videos.
        with torch.no_grad():
            for param in param_groups:
                for i, name in enumerate(param['name']):
                    getattr(self, name).copy_(param['params'][i])

    def clone_params_tracking(self):
        params = [
            {'params': [nn.Parameter(self.exp.clone())], 'lr': 0.025, 'name': ['exp']},
            {'params': [nn.Parameter(self.eyes.clone())], 'lr': 0.001, 'name': ['eyes']},
            {'params': [nn.Parameter(self.eyelids.clone())], 'lr': 0.001, 'name': ['eyelids']},
            {'params': [nn.Parameter(self.R.clone())], 'lr': self.rotation_lr, 'name': ['R']},
            {'params': [nn.Parameter(self.t.clone())], 'lr': self.translation_lr, 'name': ['t']},
            {'params': [nn.Parameter(self.sh.clone())], 'lr': 0.001, 'name': ['sh']}
        ]

        if self.optimize_jaw:
            params.append({'params': [nn.Parameter(self.jaw.clone().detach())], 'lr': 0.001, 'name': ['jaw']})

        return params

    def clone_params_initialization(self):
        params = [
            {'params': [nn.Parameter(self.exp.clone())], 'lr': 0.025, 'name': ['exp']},
            {'params': [nn.Parameter(self.eyes.clone())], 'lr': 0.001, 'name': ['eyes']},
            {'params': [nn.Parameter(self.eyelids.clone())], 'lr': 0.01, 'name': ['eyelids']},
            {'params': [nn.Parameter(self.sh.clone())], 'lr': 0.01, 'name': ['sh']},
            {'params': [nn.Parameter(self.t.clone())], 'lr': 0.005, 'name': ['t']},
            {'params': [nn.Parameter(self.R.clone())], 'lr': 0.005, 'name': ['R']},
            {'params': [nn.Parameter(self.principal_point.clone())], 'lr': 0.001, 'name': ['principal_point']},
            {'params': [nn.Parameter(self.focal_length.clone())], 'lr': 0.001, 'name': ['focal_length']}
        ]

        if self.optimize_shape:
            params.append({'params': [nn.Parameter(self.shape.clone().detach())], 'lr': 0.025, 'name': ['shape']})

        if self.optimize_jaw:
            params.append({'params': [nn.Parameter(self.jaw.clone().detach())], 'lr': 0.001, 'name': ['jaw']})

        return params

    def clone_params_color(self):
        params = [
            {'params': [nn.Parameter(self.sh.clone())], 'lr': 0.05, 'name': ['sh']},
            {'params': [nn.Parameter(self.tex.clone())], 'lr': 0.05, 'name': ['tex']},
        ]

        return params

    @staticmethod
    def reduce_loss(losses):
        all_loss = 0.
        for key in losses.keys():
            all_loss = all_loss + losses[key]
        losses['all_loss'] = all_loss
        return all_loss

    def optimize_camera(self, batch, steps=1000):
        """Per-video camera init: set this video's identity, reset the
        canonical parameters in place, run the once-created
        ``CameraOptimization`` on this batch."""
        with torch.no_grad():
            self.mica_shape.copy_(batch['shape'])  # Save it for regularization
        self.reset_parameters()  # Reset the parameters to their initial state for this video
        self.camera_optimization(batch, steps)

    def optimize_color(self, batch, pyramid, params_func):
        """One pyramid fit — delegates to the ``FrameOptimization`` module
        (created once in ``__init__``; see its docstring)."""
        return self.frame_optimization(batch, pyramid, params_func)

    def optimize_frame(self, batch, preds):
        batch = self.to_cuda(batch)
        images = self.parse_batch(batch)[0]
        h, w = images.shape[2:4]
        pyramid_size = np.array([h, w])
        pyramid = get_gaussian_pyramid([(pyramid_size * size, round_up_to_odd(steps)) for size, steps in self.pyr_levels], images, self.kernel_size, self.sigma)
        loss = self.optimize_color(batch, pyramid, self.clone_params_tracking)
        preds[str(self.frame).zfill(5)] = self._record_frame()
        return loss

    def _optimize_video(self, video, preds, frame_losses):
        self.is_initializing = False
        for i in tqdm(range(self.frame, len(video)),
                      disable=not self.progress):
            batch = self.to_cuda(video[i], unsqueeze=True)
            frame_losses.append(self.optimize_frame(batch, preds))
            self.frame += 1

    def parse_batch(self, batch):
        images = batch['image']
        landmarks = batch['lmk']
        landmarks_dense = batch['dense_lmk']

        lmk_mask = ~(landmarks.sum(2, keepdim=True) == 0)
        lmk_dense_mask = ~(landmarks_dense.sum(2, keepdim=True) == 0)

        left_iris = landmarks_dense[:, left_iris_mp, :]
        right_iris = landmarks_dense[:, right_iris_mp, :]
        mask_left_iris = lmk_dense_mask[:, left_iris_mp, :]
        mask_right_iris = lmk_dense_mask[:, right_iris_mp, :]

        return (images, landmarks, landmarks_dense[:, mediapipe_idx, :2],
                lmk_dense_mask[:, mediapipe_idx, :], lmk_mask,
                left_iris, right_iris, mask_left_iris, mask_right_iris)

    def _initialize_tracking(self, video):
        self.is_initializing = True
        # Copy: the caller's keyframes sequence must not be mutated (the
        # original mutated its per-video yacs clone in place).
        keyframes = list(self.keyframes)
        if len(keyframes) == 0:
            logger.error('[ERROR] Keyframes are empty!')
            raise ValueError(
                'keyframes is empty; Tracker(keyframes=...) must list at least '
                'one video frame index')
        keyframes.insert(0, keyframes[0])
        for i, j in enumerate(keyframes):
            batch = self.to_cuda(video[j], unsqueeze=True)
            images = self.parse_batch(batch)[0]
            h, w = images.shape[2:4]
            pyramid_size = np.array([h, w])
            pyramid = get_gaussian_pyramid([(pyramid_size * size, round_up_to_odd(steps * 2)) for size, steps in self.pyr_levels], images, self.kernel_size, self.sigma)
            params = self.clone_params_initialization
            if i == 0:
                params = self.clone_params_color
                self.optimize_camera(batch)
            self.optimize_color(batch, pyramid, params)
            self.frame += 1
