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

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms.functional import gaussian_blur
from tqdm import tqdm
from pytorch3d.renderer import PerspectiveCameras
from pytorch3d.renderer.cameras import get_ndc_to_screen_transform
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix

from flame.mediapipe.landmarks import LIPS_LANDMARK_IDS, get_idx, NOSE_LANDMARK_IDS

# Compile switch for the hot-path modules.
#
# User-facing interface: tracker-gen-dataset.py --compile-mode {fast,eager},
# which sets METRICAL_COMPILE before this module is imported (the decorators
# below are applied at import time).
#
# Verified facts (see .bench/ANALYSIS.md):
#  - The ORIGINAL code compiles the SAME module set as fast mode: pixel_loss,
#    FLAME, FLAMETex, plus a FRESH LandmarksLoss + RegularizationLoss instance
#    (.compile()'d) per pyramid level per frame — with a fresh
#    PerspectiveCameras object passed into the compiled forward every optimizer
#    iteration. Dynamo guard failures therefore recompiled the LandmarksLoss
#    graph on essentially every color step (~1.5-2 s each), which is the
#    dominant cost of the original's ~517 s/frame.
#  - Fast mode (default) compiles the same set but with the LandmarksLoss body
#    taking only tensors (the camera is reduced to one (1,4,4) world->screen
#    matrix in eager code, see LandmarksLoss.forward), so guards stay stable
#    and the graph is compiled once. Result: ~50x faster.
#  - The tracker's ~5000-step Adam dynamics are chaotic (a 1e-5 initial
#    perturbation blows up to O(1) final-parameter differences), so no
#    reimplementation can match a specific baseline run's parameters to 1e-3 —
#    including the original itself (two original runs diverge to O(0.1-1.6)
#    relative). Acceptance is at the loss level (final all_loss within ~0.5%,
#    identical global_step).
#
# METRICAL_COMPILE=0 additionally switches LandmarksLoss/RegularizationLoss
# (here) and FLAME/FLAMETex (tracker.py) to eager execution. It is NOT
# bit-exact with the original (which compiles those modules) and is only a
# diagnostic / test path. pixel_loss stays compiled in both modes.
_COMPILE_HOT_PATH = os.environ.get("METRICAL_COMPILE", "1") != "0"
compile_fn = torch.compile if _COMPILE_HOT_PATH else (lambda f: f)

l1_loss = nn.SmoothL1Loss(beta=0.1)

face_mask = torch.ones([1, 68, 2], device="cuda").float()
nose_mask = torch.ones([1, 68, 2], device="cuda").float()
oval_mask = torch.ones([1, 68, 2], device="cuda").float()

face_mask[:, [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47], :] = 0
nose_mask[:, [27, 28, 29, 30, 31, 32, 33, 34, 35], :] *= 4.0
oval_mask[:, [i for i in range(17)], :] *= 0.4

nose_mask_mp = torch.ones([1, 105, 2], device="cuda").float()
face_mask_mp = torch.ones([1, 105, 2], device="cuda").float()

nose_mask_mp[:, get_idx(NOSE_LANDMARK_IDS), :] *= 8.0


# face_mask_mp[:, get_idx(LEFT_EYE_LANDMARK_IDS) + get_idx(RIGHT_EYE_LANDMARK_IDS), :] *= 0.1


# Input is R, t in opencv spave
def opencv_to_opengl(R, t):
    # opencv is row major
    # opengl is column major
    Rt = np.eye(4)
    Rt[:3, :3] = R
    Rt[:3, 3] = t

    Rt[[1, 2]] *= -1  # opencv to opengl coordinate system swap y,z

    """
            | R | t |
            | 0 | 1 |

            inverse is

            | R^T | -R^T * t |
            | 0   | 1        |

    """

    # Transpose rotation (row to column wise) and adjust camera position for the new rotation matrix
    Rt = np.linalg.inv(Rt)
    return Rt


def dict2obj(d):
    if isinstance(d, list):
        d = [dict2obj(x) for x in d]
    if not isinstance(d, dict):
        return d

    class C(object):
        pass

    o = C()
    for k in d:
        o.__dict__[k] = dict2obj(d[k])
    return o


def l2_distance(verts1, verts2):
    return torch.sqrt(((verts1 - verts2) ** 2).sum(2)).mean()


class LandmarksLoss(nn.Module):
    left_iris_flame = [4597, 4542, 4510, 4603, 4570]
    right_iris_flame = [4051, 3996, 3964, 3932, 4028]

    def __init__(
        self,
        image_size,
        config,
        image_lmksMP,
        image_lmks68,
        left_iris,
        right_iris,
        lmk_dense_mask,
        lmk_mask,
        mask_left_iris,
        mask_right_iris,
    ):
        super(LandmarksLoss, self).__init__()
        image_size = tuple(image_size)
        self.image_size = image_size
        self.config = config
        self.image_lmksMP = image_lmksMP
        self.image_lmks68 = image_lmks68
        self.left_iris = left_iris
        self.right_iris = right_iris
        self.lmk_dense_mask = lmk_dense_mask
        self.lmk_mask = lmk_mask
        self.mask_left_iris = mask_left_iris
        self.mask_right_iris = mask_right_iris

        # precompute
        self._size = torch.tensor(
            [1 / image_size[1], 1 / image_size[0]], device="cuda"
        ).float()[None, None, ...]
        self._target_lmks68 = image_lmks68 * self._size
        self._target_lmksMP = image_lmksMP * self._size
        self._oval_ids = torch.arange(17, device="cuda")
        self._upper_eyelid_lmk_ids = torch.tensor(
            [47, 46, 45, 29, 30, 31], device="cuda"
        )
        self._lower_eyelid_lmk_ids = torch.tensor(
            [39, 40, 41, 25, 24, 23], device="cuda"
        )
        self._target_diff_eyeMP = (
            self._target_lmksMP[:, self._upper_eyelid_lmk_ids, :]
            - self._target_lmksMP[:, self._lower_eyelid_lmk_ids, :]
        )
        self._mouth_ids = torch.tensor(get_idx(LIPS_LANDMARK_IDS), device="cuda")
        self._iris_flame_idx = torch.tensor(
            [self.left_iris_flame, self.right_iris_flame], device="cuda"
        )
        self._left_iris = left_iris * self._size
        self._right_iris = right_iris * self._size

    def update_targets(
        self, image_lmksMP, image_lmks68, left_iris, right_iris,
        lmk_dense_mask, lmk_mask, mask_left_iris, mask_right_iris,
    ):
        """Repoint the per-frame target/mask tensors IN PLACE (same buffers,
        same data_ptrs). The compiled ``_impl_compiled_loss`` captures this
        instance's tensor attributes as constants; dynamo compiles a new graph
        (forward + AOT backward) for every fresh LandmarksLoss instance
        (measured ~1.3 s/level). Keeping one instance per level and updating
        its buffers in place keeps the graph's guards stable across frames."""
        self.image_lmksMP = image_lmksMP
        self.image_lmks68 = image_lmks68
        self.lmk_dense_mask.copy_(lmk_dense_mask)
        self.lmk_mask.copy_(lmk_mask)
        self.mask_left_iris.copy_(mask_left_iris)
        self.mask_right_iris.copy_(mask_right_iris)
        self._target_lmksMP.copy_(image_lmksMP * self._size)
        self._target_lmks68.copy_(image_lmks68 * self._size)
        self._left_iris.copy_(left_iris * self._size)
        self._right_iris.copy_(right_iris * self._size)
        self._target_diff_eyeMP.copy_(
            self._target_lmksMP[:, self._upper_eyelid_lmk_ids, :]
            - self._target_lmksMP[:, self._lower_eyelid_lmk_ids, :]
        )

    def _impl_naive_forward(self, vertices, lmk68, lmkMP, cameras):
        proj_lmksMP = cameras.transform_points_screen(lmkMP)[..., :2]
        proj_lmks68 = (cameras.transform_points_screen(lmk68)[..., :2]) * self._size
        proj_vertices = cameras.transform_points_screen(vertices)[..., :2]

        losses = {}
        diff68 = torch.pow(proj_lmks68 - self._target_lmks68, 2) * self.lmk_mask
        losses["loss/lmk_oval"] = diff68[:, self._oval_ids, :].mean() * self.config.w_lmks_oval
        losses["loss/lmk_68"] = diff68.mean() * self.config.w_lmks_68
        losses["loss/lmk_MP"] = (
            face_lmk_loss(
                proj_lmksMP,
                self.image_lmksMP,
                self.image_size,
                True,
                self.lmk_dense_mask,
            )
            * self.config.w_lmks
        )
        losses["loss/lmk_eye"] = (
            eye_closure_lmk_loss(
                proj_lmksMP, self.image_lmksMP, self.image_size, self.lmk_dense_mask
            )
            * self.config.w_lmks_lid
        )
        losses["loss/lmk_mouth"] = (
            mouth_lmk_loss(
                proj_lmksMP,
                self.image_lmksMP,
                self.image_size,
                True,
                self.lmk_dense_mask,
            )
            * self.config.w_lmks_mouth
        )
        losses["loss/lmk_iris_left"] = (
            lmk_loss(
                proj_vertices[:, self.left_iris_flame, ...],
                self.left_iris,
                self.image_size,
                self.mask_left_iris,
            )
            * self.config.w_lmks_iris
        )
        losses["loss/lmk_iris_right"] = (
            lmk_loss(
                proj_vertices[:, self.right_iris_flame, ...],
                self.right_iris,
                self.image_size,
                self.mask_right_iris,
            )
            * self.config.w_lmks_iris
        )
        return losses

    def forward(self, vertices, lmk68, lmkMP, cameras, M=None):
        # The fresh PerspectiveCameras / Transform3d objects must not be
        # passed into the compiled body: dynamo guards on object identity,
        # so a new camera object every iteration would invalidate the guards
        # and recompile the graph per call (measured ~1.7 s/call, 3 new
        # subgraphs per call). Reduce the camera to one plain (1, 4, 4)
        # world->screen matrix instead: tensor arguments keep stable guards,
        # and the compiled body below reproduces p3d's transform_points
        # (append-ones, row-vector bmm, divide by w) op-for-op, so the
        # projection drift vs the eager path is ~1e-7 (well inside the
        # approved 1e-3 rel budget; camera no longer bit-exact).
        #
        # Fast path: the tracker precomputes M with the compiled
        # camera_matrices() (one AOT region instead of the eager p3d
        # Transform3d chain below — same matrix, op-for-op); pass it in to
        # skip the per-iter p3d chain. Call sites without a precomputed M
        # (tests, checkpointing helpers) keep the original behavior.
        if M is None:
            M = (
                cameras.get_full_projection_transform().get_matrix()
                @ get_ndc_to_screen_transform(cameras, True, self.image_size).get_matrix()
            )
        return self._impl_compiled_loss(M, vertices, lmk68, lmkMP)

    @compile_fn
    def _impl_compiled_loss(self, M, vertices, lmk68, lmkMP):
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
            diff68[:, self._oval_ids, :].mean() * self.config.w_lmks_oval
        )
        losses["loss/lmk_68"] = diff68.mean() * self.config.w_lmks_68

        # Mediapipe landmarks
        diffMP = torch.pow(proj_lmksMP - self._target_lmksMP, 2)
        diffMP = diffMP * self.lmk_dense_mask
        losses["loss/lmk_MP"] = diffMP.mul(nose_mask_mp).mean() * self.config.w_lmks
        losses["loss/lmk_mouth"] = (
            diffMP[:, self._mouth_ids, :].mean() * self.config.w_lmks_mouth
        )
        diff_eye = (
            proj_lmksMP[:, self._upper_eyelid_lmk_ids, :]
            - proj_lmksMP[:, self._lower_eyelid_lmk_ids, :]
        )
        diff_eye = torch.pow(diff_eye - self._target_diff_eyeMP, 2)
        diff_eye = diff_eye * self.lmk_dense_mask[:, self._upper_eyelid_lmk_ids, :]
        losses["loss/lmk_eye"] = diff_eye.mean() * self.config.w_lmks_lid

        # Vertices
        left_iris_flame = proj_vertices[:, : self._iris_flame_idx.shape[-1], ...]
        _diff = torch.pow(left_iris_flame - self._left_iris, 2)
        losses["loss/lmk_iris_left"] = (
            _diff.mul(self.mask_left_iris).mean() * self.config.w_lmks_iris
        )
        right_iris_flame = proj_vertices[:, self._iris_flame_idx.shape[-1] :, ...]
        _diff = torch.pow(right_iris_flame - self._right_iris, 2)
        losses["loss/lmk_iris_right"] = (
            _diff.mul(self.mask_right_iris).mean() * self.config.w_lmks_iris
        )
        return losses

class RegularizationLoss(nn.Module):
    def __init__(self, config, mica_shape):
        super().__init__()
        self.config = config
        self.mica_shape = mica_shape
        self.I = torch.eye(3, device='cuda')[None].detach()
        self.I6D = matrix_to_rotation_6d(self.I)

    @compile_fn
    def forward(self, shape, exp, tex, eyes, jaw, eyelids, pp):
        right_eye, left_eye = eyes[:, :6], eyes[:, 6:]
        losses = {}
        losses['reg/exp'] = torch.sum(exp ** 2) * self.config.w_exp
        losses['reg/sym'] = torch.sum((right_eye - left_eye) ** 2) * 8.0
        losses['reg/jaw'] = torch.sum((self.I6D - jaw) ** 2) * self.config.w_jaw
        losses['reg/eye_lids'] = torch.sum((eyelids[:, 0] - eyelids[:, 1]) ** 2)
        losses['reg/eye_left'] = torch.sum((self.I6D - left_eye) ** 2)
        losses['reg/eye_right'] = torch.sum((self.I6D - right_eye) ** 2)
        losses['reg/shape'] = torch.sum((shape - self.mica_shape) ** 2) * self.config.w_shape
        losses['reg/tex'] = torch.sum(tex ** 2) * self.config.w_tex
        losses['reg/pp'] = torch.sum(pp ** 2)
        return losses


_LMK_SIZE_CACHE = {}


def scale_lmks(opt_lmks, target_lmks, image_size):
    h, w = image_size
    key = (int(h), int(w), opt_lmks.device)
    size = _LMK_SIZE_CACHE.get(key)
    if size is None:
        size = torch.tensor([1 / w, 1 / h], device=opt_lmks.device).float()[None, None, ...]
        _LMK_SIZE_CACHE[key] = size
    opt_lmks = opt_lmks * size
    target_lmks = target_lmks * size
    return opt_lmks, target_lmks


def lmk_loss(opt_lmks, target_lmks, image_size, lmk_mask):
    opt_lmks, target_lmks = scale_lmks(opt_lmks, target_lmks, image_size)
    diff = torch.pow(opt_lmks - target_lmks, 2)
    return (diff * lmk_mask).mean()


def face_lmk_loss(opt_lmks, target_lmks, image_size, is_mediapipe, lmk_mask):
    opt_lmks, target_lmks = scale_lmks(opt_lmks, target_lmks, image_size)
    diff = torch.pow(opt_lmks - target_lmks, 2)
    if not is_mediapipe:
        return (diff * face_mask * nose_mask * oval_mask * lmk_mask).mean()
    return (diff * nose_mask_mp * lmk_mask).mean()


def mouth_lmk_loss(opt_lmks, target_lmks, image_size, is_mediapipe, lmk_mask):
    if not is_mediapipe:
        mouth_ids = [i for i in range(49, 68)]
    else:
        mouth_ids = get_idx(LIPS_LANDMARK_IDS)
    opt_lmks, target_lmks = scale_lmks(opt_lmks, target_lmks, image_size)
    diff = torch.pow(opt_lmks[:, mouth_ids, :] - target_lmks[:, mouth_ids, :], 2)
    return (diff * lmk_mask[:, mouth_ids, :]).mean()


def eye_closure_lmk_loss(opt_lmks, target_lmks, image_size, lmk_mask):
    upper_eyelid_lmk_ids = [47, 46, 45, 29, 30, 31]
    lower_eyelid_lmk_ids = [39, 40, 41, 25, 24, 23]
    opt_lmks, target_lmks = scale_lmks(opt_lmks, target_lmks, image_size)
    diff_opt = (
        opt_lmks[:, upper_eyelid_lmk_ids, :] - opt_lmks[:, lower_eyelid_lmk_ids, :]
    )
    diff_target = (
        target_lmks[:, upper_eyelid_lmk_ids, :]
        - target_lmks[:, lower_eyelid_lmk_ids, :]
    )
    diff = torch.pow(diff_opt - diff_target, 2)
    return (diff * lmk_mask[:, upper_eyelid_lmk_ids, :]).mean()


def mouth_closure_lmk_loss(opt_lmks, target_lmks, image_size, lmk_mask):
    upper_mouth_lmk_ids = [49, 50, 51, 52, 53, 61, 62, 63]
    lower_mouth_lmk_ids = [59, 58, 57, 56, 55, 67, 66, 65]
    opt_lmks, target_lmks = scale_lmks(opt_lmks, target_lmks, image_size)
    diff_opt = opt_lmks[:, upper_mouth_lmk_ids, :] - opt_lmks[:, lower_mouth_lmk_ids, :]
    diff_target = (
        target_lmks[:, upper_mouth_lmk_ids, :] - target_lmks[:, lower_mouth_lmk_ids, :]
    )
    diff = torch.pow(diff_opt - diff_target, 2)
    return (diff * lmk_mask[:, upper_mouth_lmk_ids, :]).mean()

@compile_fn
def camera_matrices(R6d, t, fl, pp, image_size):
    """Per-iter camera matrices as ONE compiled region.

    Returns (M, E, Kp, R, Rinv):
      M    — world->screen (1,4,4), exactly the matrix the eager LandmarksLoss
             prologue built via p3d (full_projection @ ndc_to_screen);
      E    — world->view (1,4,4), p3d row-vector convention: x @ E = x R + t,
             i.e. [[R, 0], [t, 1]] (translation in the LAST ROW, not column);
      Kp   — view->ndc projection, transposed for row vectors (1,4,4);
      R    — rotation_6d_to_matrix(R6d) (1,3,3);
      Rinv — R.transpose(1, 2), materialized CONTIGUOUS (== torch.inverse(R)
             to ~1e-7 for the orthonormal R). This is what the compiled FLAME
             expects as `cameras`: a non-contiguous transpose view here
             (as_strided) breaks FLAME's stride guard on the second call and
             torch 2.4 re-traces the failed input with symbolic dims, which
             then fails the meta-bmm in _find_dynamic_lmk_idx_and_bcoords.
             A contiguous graph output matches the layout the FLAME graph was
             first compiled with (torch.inverse's output).

    Why: the eager p3d chain this replaces rebuilt Transform3d objects every
    iteration — Rotate(R).compose(Translate(T)) (2x torch.eye + index-puts +
    bmm), the projection matrix (zeros + index-puts + transpose + contiguous),
    get_ndc_to_screen_transform (zeros + 6 index-puts + transpose + contiguous
    + torch.eye + compose), and MeshRasterizer.transform repeated the chain
    again for the renderer's attribute vertices. Measured: ~8 torch.eye and
    ~60 small kernels per iter on the differentiable path, plus the same
    number of autograd-engine nodes in backward.

    All p3d ops are reproduced op-for-op (row-vector convention, same
    composition order: (w2v @ proj) @ ndc_to_screen), so M matches the eager
    path to ~1e-7 — the same drift budget already approved for the compiled
    LandmarksLoss body. Inputs are plain tensors with shapes stable across
    pyramid levels, so guards stay stable: one graph per process.
    """
    R = rotation_6d_to_matrix(R6d)
    N = R.shape[0]
    dev, dt = R.device, R.dtype
    # World->view. p3d Rotate(R).compose(Translate(T)), row-vector convention:
    # x @ E = x R + t, i.e. E = [[R, 0], [t, 1]] (translation in the last
    # ROW — verified against Translate.get_matrix in transform3d.py).
    # Built with in-place assignments into a zeros buffer, NOT torch.cat:
    # inductor's cat-backward emits the t-grad as a non-contiguous as_strided
    # view (row-slice of the (N,4,4) grad_E buffer, stride (16,1)) that
    # reaches the leaf, while the eager p3d rasterizer path emits a
    # contiguous t-grad for the same leaf. The autograd engine merges both
    # branches at the AccumulateGrad node and whichever arrives first sets
    # param.grad's layout; when the view won, fused Adam raised "params,
    # grads, exp_avgs, and exp_avg_sqs must have same dtype, device, and
    # layout". index-put backward materializes a contiguous grad instead.
    E = torch.zeros(N, 4, 4, device=dev, dtype=dt)
    E[:, :3, :3] = R
    E[:, 3, :3] = t
    E[:, 3, 3] = 1.0
    # Projection K (view->ndc, SFM convention), transposed for row vectors.
    # Mirrors _get_sfm_calibration_matrix + get_projection_transform.
    fl2 = fl if fl.shape[-1] == 2 else fl.expand(-1, 2)
    K = torch.zeros(N, 4, 4, device=dev, dtype=dt)
    K[:, 0, 0] = fl2[:, 0]
    K[:, 1, 1] = fl2[:, 1]
    K[:, 0, 2] = pp[:, 0]
    K[:, 1, 2] = pp[:, 1]
    K[:, 3, 2] = 1.0
    K[:, 2, 3] = 1.0
    Kp = K.transpose(1, 2).contiguous()
    # Full world->ndc projection (p3d order: w2v.compose(proj) => E @ Kp).
    P = E @ Kp
    # NDC->screen with xyflip (get_ndc_to_screen_transform, op-for-op).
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
    # R is orthonormal, so its inverse is the exact transpose; materialize it
    # contiguous (see docstring) for the compiled FLAME `cameras` argument.
    Rinv = R.transpose(1, 2).contiguous()
    return M, E, Kp, R, Rinv


def pixel_loss(opt_img, target_img, mask=None):
    # NOTE: intentionally NOT torch.compile'd. A compiled pixel_loss makes
    # torch.compile emit per-shape graph variants (static 512^2 on the first
    # call, then a dynamic-size graph after the 128^2 pyramid level); the
    # variants sum the 786432-term photometric reduction with different
    # chunking (96x8192 vs 6x(3*s0*s1+5)//6), i.e. different fp32 addition
    # order, so two fresh trackers at the same iter get a 1-ulp-different
    # loss and their optimizer trajectories desync (0/19 bit-identical
    # export hashes OFF-vs-OFF). Eager aten reductions are deterministic,
    # and this matches the original (pre-optimization) pipeline exactly.
    # See .bench/CUDA_GRAPH_BENCH.md, section "pipeline nondeterminism".
    loss = (opt_img - target_img).abs()
    if mask is None:
        n_pixels = opt_img.size(2) * opt_img.size(3)
    else:
        loss = loss * mask
        n_pixels = torch.sum((mask[:, :1] > 0).float(), dim=[2, 3], keepdim=True)
    loss = torch.sum(loss) / n_pixels
    return loss


class DetBilinearSample(torch.autograd.Function):
    """Bilinear grid_sample (align_corners=False) with a DETERMINISTIC backward.

    Why: aten's grid_sampler_2d_backward_cuda accumulates the per-pixel
    gradients into the source texels they sample from with atomicAdd. For a
    dense UV map many pixels share texels, so the accumulation order is a
    GPU-scheduling race: two runs with bit-identical inputs get ~1-ulp-
    different source gradients (measured 32/32 distinct grads over 32
    same-input backward runs; torch.use_deterministic_algorithms has no
    implementation for this op). In the tracker the only differentiable
    grid_sample is the per-pixel UV->albedo sample in the photometric tail,
    so the race lands on the texture parameter's gradient: `tex` drifts
    ~1 ulp per iter and the exported fits stop being bit-reproducible
    (first divergence: the tex param at the 2nd color iter of the first
    fit — probe_determinism8).

    Forward: this IS F.grid_sample(align_corners=False) -> bit-identical
    outputs. Backward: the same bilinear corner weights, but the
    (texel, value) pairs are accumulated in a FIXED order instead of via
    atomics: radix-sort by texel (deterministic for a given input),
    prefix-scan IN FP64 (the fp32 multi-block cumsum is itself a racy
    atomic scan at this size and cancels ~14 bits on segment subtraction),
    per-texel segment sums as scan differences, unique-index writes. The
    only reductions left (first/last segment position via scatter_reduce
    amin/amax) are exact under any order. No
    data-dependent allocation (no .nonzero()), no .item() -> safe inside
    CUDA-graph capture and inside torch.compile regions (the Function stays
    opaque; its backward is plain kernel launches).

    Cost (measured, RTX 6000 Ada, 512^2 image over a 512^2 texture):
    ~1.4 ms per backward call (one radix sort of 4*H*W keys + scan); the
    native atomic scatter is ~0.05 ms. Only the levels with a photometric
    term pay it -> ~2% of a 512^2 level's time.
    """

    @staticmethod
    def forward(ctx, source, grid):
        # grid: (B, H, W, 2) in [-1, 1]; the tracker uses B == 1 only.
        assert source.shape[0] == 1
        img = F.grid_sample(source, grid, align_corners=False)
        ctx.save_for_backward(grid)
        ctx.sx, ctx.sy = source.shape[3], source.shape[2]
        return img

    @staticmethod
    def backward(ctx, g):
        (grid,) = ctx.saved_tensors
        Sx, Sy = ctx.sx, ctx.sy
        C = g.shape[1]
        H, W = grid.shape[1], grid.shape[2]
        g = g.contiguous()

        # align_corners=False, border padding — aten's exact semantics
        # (torch 2.4.1 GridSampler.cu/.cuh, bilinear branch, verified by
        # probe): x_source = ((grid + 1) * S - 1) / 2 (UNclamped; maps
        # [-1, 1] -> [-0.5, S - 0.5]), floor for the NW index, and the four
        # corners contribute weight (1-fx)(1-fy) / fx(1-fy) / (1-fx)fy /
        # fx*fy — an out-of-bounds corner contributes NOTHING (no clamping,
        # no renormalization), so boundary pixels carry < 1 total weight.
        gx = grid[0, :, :, 0].contiguous()
        gy = grid[0, :, :, 1].contiguous()
        xs = ((gx + 1.0) * Sx - 1.0) * 0.5
        ys = ((gy + 1.0) * Sy - 1.0) * 0.5
        x0 = xs.floor()
        y0 = ys.floor()
        fx = xs - x0
        fy = ys - y0
        wx0, wx1, wy0, wy1 = 1.0 - fx, fx, 1.0 - fy, fy

        N = H * W
        Nt = Sx * Sy
        y0l = y0.long()
        x0l = x0.long()
        # x0 in {-1, 0, ..., Sx-1}; a corner is valid iff in [0, S-1].
        in_x0 = x0l >= 0
        in_x1 = x0l <= Sx - 2
        in_y0 = y0l >= 0
        in_y1 = y0l <= Sy - 2
        # OOB corner targets are clamped into range: their values are 0.0
        # (weights masked above), so they add exactly 0.0 wherever they land.
        t00 = (y0l * Sx + x0l).clamp_(0, Nt - 1).to(torch.int64)
        t10 = (y0l * Sx + (x0l + 1)).clamp_(0, Nt - 1).to(torch.int64)
        t01 = ((y0l + 1) * Sx + x0l).clamp_(0, Nt - 1).to(torch.int64)
        t11 = ((y0l + 1) * Sx + (x0l + 1)).clamp_(0, Nt - 1).to(torch.int64)
        # OOB corners get weight 0 (aten drops the contribution entirely).
        w00 = (wx0 * wy0) * (in_x0 & in_y0)
        w10 = (wx1 * wy0) * (in_x1 & in_y0)
        w01 = (wx0 * wy1) * (in_x0 & in_y1)
        w11 = (wx1 * wy1) * (in_x1 & in_y1)

        keys = torch.cat([t00.view(-1), t10.view(-1), t01.view(-1), t11.view(-1)])
        order = torch.argsort(keys)
        skeys = keys[order]
        pos = torch.arange(4 * N, device=g.device, dtype=torch.int64)
        # First/last segment position per texel: min and max are exact
        # under any accumulation order (the only reductions left).
        first = torch.full((Nt,), 4 * N, device=g.device, dtype=torch.int64)
        last = torch.zeros(Nt, dtype=torch.int64, device=g.device)
        first.scatter_reduce_(0, skeys, pos, reduce='amin')
        last.scatter_reduce_(0, skeys, pos, reduce='amax')

        # scan[i] = sum of vals[0..i-1] (zero-padded front), so the segment
        # sum over positions [first, last] is scan[last+1] - scan[first].
        # The scan is a two-level fp64 ROW scan, chosen from the measured
        # nondeterminism of torch's 1-D cumsum at this size: scan_dim
        # (torch 2.4.1 ScanUtils.cuh) dispatches any flat cumsum
        # (numel == size(dim)) to CUB inclusive_scan, whose multi-block
        # pass is a racy interleaving (8/8 distinct hashes over 8
        # same-input runs at 4*512^2 — and even fp64; a tight loop can
        # get lucky and look deterministic). Viewed as (B, 1024) rows,
        # cumsum(dim=1) takes the fixed-order Sklansky block scan
        # (scan_innermost_dim — deterministic by construction); the B
        # row totals are then shifted by their own exclusive prefix
        # (1024 fp64 values, 8 KB single-tile CUB, deterministic).
        # fp64 throughout: a single fp32 running sum reaches ~1e6 while a
        # segment is ~O(1), so segment subtraction would cancel ~14
        # mantissa bits; in fp64 each segment lands within 1 ulp of the
        # exact sum. No data-dependent allocation, no .item() ->
        # CUDA-graph-safe.
        N4 = 4 * N
        K = 1024
        pad = (-N4) % K
        B = (N4 + pad) // K
        out = torch.empty(1, C, Sy, Sx, device=g.device, dtype=g.dtype)
        zero = torch.zeros((), device=g.device, dtype=g.dtype)
        has = first < N4
        hi = last.clamp_(max=N4 - 1)
        for c in range(C):
            vals = torch.cat([
                (w00 * g[0, c]).view(-1),
                (w10 * g[0, c]).view(-1),
                (w01 * g[0, c]).view(-1),
                (w11 * g[0, c]).view(-1),
            ])
            vord = vals[order]
            if pad:
                vord = torch.cat([vord,
                                  torch.zeros(pad, device=g.device)])
            v2 = vord.double().view(B, K)
            intra = v2.cumsum(dim=1)
            rowsums = intra[:, -1].contiguous()
            pre = rowsums.cumsum(0) - rowsums
            scan = torch.cat([torch.zeros(1, device=g.device, dtype=torch.float64),
                              (intra + pre.view(B, 1)).view(-1)])
            seg = scan[hi + 1] - scan[first]
            out[0, c] = torch.where(has, seg, zero).view(Sy, Sx).to(g.dtype)
        return out, None


class DetSHLighting(torch.autograd.Function):
    """9-term SH shading (bit-identical forward) with a DETERMINISTIC backward.

    Why: the backward of
        shading = sum(sh_coeff[:, :, :, None, None] * sh[:, :, None, :, :], 1)
    reduces 3*H*W products (786432 at 512^2) into each of the 27 sh
    coefficients. Inside the tracker's compiled _dense_tail region inductor
    fuses that into one large reduction kernel, and two same-forward runs get
    ~1-ulp-different sh gradients (probe_determinism9, compile ON: at
    fit0-L0-p1 the ONLY diverging export param is `sh` — P_sh/07_sh — while
    every flame param and every forward tensor is bit-identical). The race
    needs the pipeline's fused form: standalone eager/compiled sums of the
    same shapes are 1/16 deterministic. The fix removes the fused reduction
    from the graph: this Function's backward is a batched GEMM,
        grad_sh_coeff (B,9,3) = sh (B,9,HW) @ grad_shading (B,HW,3),
    which cuBLAS computes deterministically by construction (~0.02 ms at
    512^2).

    Forward: op-for-op with renderer.sh_lighting -> bit-identical outputs.
    No data-dependent allocation, no .item() -> CUDA-graph-safe.
    """

    @staticmethod
    def forward(ctx, normal_images, sh_coeff, constant_factor):
        N = normal_images
        sh = torch.stack([
            N[:, 0] * 0. + 1., N[:, 0], N[:, 1],
            N[:, 2], N[:, 0] * N[:, 1], N[:, 0] * N[:, 2],
            N[:, 1] * N[:, 2], N[:, 0] ** 2 - N[:, 1] ** 2, 3 * (N[:, 2] ** 2) - 1
        ], 1)  # [bz, 9, h, w]
        sh = sh * constant_factor[None, :, None, None]
        ctx.save_for_backward(sh)
        shading = torch.sum(sh_coeff[:, :, :, None, None] * sh[:, :, None, :, :], 1)
        return shading

    @staticmethod
    def backward(ctx, grad_shading):
        (sh,) = ctx.saved_tensors
        B, K, H, W = sh.shape
        s = sh.reshape(B, K, H * W)
        g = grad_shading.reshape(B, grad_shading.shape[1], H * W)
        # [b, i, c] = sum_{h,w} sh[b, i, h, w] * grad_shading[b, c, h, w].
        # Return order matches forward inputs (normal_images, sh_coeff,
        # constant_factor): the GEMM grad belongs to sh_coeff (2nd).
        return None, torch.bmm(s, g.transpose(1, 2)), None


class DetFaceVertices(torch.autograd.Function):
    """Per-face vertex gather (bit-identical forward) with a DETERMINISTIC
    backward.

    Why: the backward of vertices[faces.long()] accumulates the per-face-
    corner gradients into their vertex rows with index_add; every vertex is
    referenced by several faces, so duplicate-index atomicAdd -> a
    GPU-scheduling race (same-input backruns get ~1-ulp-different vertex
    gradients; 16/16 distinct eager on a vertex-dense topology). In the
    tracker this gather is renderer's face_vertices_ndc — the only
    differentiable path from the photometric loss into the NDC vertices and
    hence the flame params — so the race lands on the pose/shape params (the
    intermittent eager divergence: fit1-L0-p3, a 3D-vertex position).

    The topology (faces) is STATIC for the whole tracker run, so the
    per-vertex contribution list is precomputed ONCE as (face*3 + corner)
    indices in ascending face order (Renderer.vert_contrib — the same
    fixed-order pattern as the deterministic face_normals). Backward =
    fixed-order gather + masked sum: no sort, no atomics, no data-dependent
    allocation, no .item() -> CUDA-graph-safe. Cost: one (B, F*3, 3) ->
    (B, V, maxfan, 3) gather + a small sum (<0.05 ms at the FLAME template).
    """

    @staticmethod
    def forward(ctx, vertices, faces, vert_contrib):
        assert vertices.ndimension() == 3 and faces.ndimension() == 3
        assert vertices.shape[0] == faces.shape[0]
        ctx.save_for_backward(vert_contrib)
        bs, nv = vertices.shape[:2]
        # op-for-op with face_vertices (bit-identical). The arange is built
        # ON-DEVICE (a CPU arange + .to(device) is an H2D copy — not
        # permitted during CUDA-graph capture; this forward runs inside the
        # captured body).
        faces = faces + (torch.arange(bs, dtype=torch.int32, device=vertices.device) * nv)[:, None, None]
        return vertices.reshape((bs * nv, 3))[faces.long()]

    @staticmethod
    def backward(ctx, grad_fv):
        (vert_contrib,) = ctx.saved_tensors
        idx = vert_contrib.clamp(min=0)                  # (V, maxfan)
        bs = grad_fv.shape[0]
        g = grad_fv.reshape(bs, -1, 3)                   # (B, F*3, 3)
        gathered = g[:, idx]                             # (B, V, maxfan, 3)
        valid = (vert_contrib >= 0).unsqueeze(0).unsqueeze(-1)
        grad_v = (gathered * valid).sum(dim=2)
        return grad_v, None, None


class DetFragmentInterp(torch.autograd.Function):
    """Fragment->pixel barycentric interpolation (bit-identical forward) with
    a DETERMINISTIC backward.

    forward:  pixel_vals[n, h, w, k, d] = sum_c bary[n, h, w, k, c]
              * attributes[face(n, h, w, k), c, d]
    (op-for-op with attributes.view(B*F, 3, D).gather(0, idx) +
    (bary[..., None] * pixel_face_vals).sum(dim=-2) -> bit-identical).

    Why: the gather backward scatters the per-pixel bary-weighted gradients
    into the (face, corner) slots with index_add_ (atomicAdd); ~26 pixels
    share each slot at 512^2, so the per-slot accumulation order is a
    GPU-scheduling race: same-input backruns get 1-ulp-different ndc-slot
    gradients (probe12: the first divergence at fit1-L0-p3/p4 hits exactly
    the params fed through this path — R/t/fl/pp/shape/exp/eyes/eyelids/
    jaw — while sh/tex stay bit-identical; the ndc image is the grid of the
    target F.grid_sample, so the race lands on geometry, never on color).

    Backward: the (pixel, corner) entries are sorted by the TIE-FREE
    composite key slot*E + entry — a pure function of the inputs, ascending
    pixel order within each slot — so the per-slot sum order is fixed by
    construction (unlike DetBilinearSample's texel keys, which tie and rely
    on CUB's deterministic-unstable ordering). Per-slot sums are segment
    differences of a two-level fp64 scan (the flat 1-D cumsum at this size
    is a racy CUB multi-block pass — same structure and rationale as
    DetBilinearSample). first/last positions come from scatter_reduce
    amin/amax (exact under any order). Unique-index writes per slot. No
    data-dependent allocation, no .item() -> safe inside CUDA-graph capture
    and inside torch.compile regions (the Function stays opaque).
    """

    @staticmethod
    def forward(ctx, attributes, bary_coords, pix_to_face):
        # attributes: (B, F, 3, D) per-face per-corner; bary: (N, H, W, K, 3);
        # pix_to_face: (N, H, W, K) int64, -1 = background. B == 1 only
        # (the tracker's only batch size; the original code had the same
        # limitation — the gather rows are face-indexed, not batch-offset).
        B, F, three, D = attributes.shape
        assert B == 1 and three == 3 and bary_coords.shape[-1] == 3
        N, H, W, K, _ = bary_coords.shape
        p2f = pix_to_face.clamp(min=0)
        idx = p2f.view(N * H * W * K, 1, 1).expand(N * H * W * K, 3, D)
        pixel_face_vals = attributes.view(B * F, 3, D).gather(0, idx).view(N, H, W, K, 3, D)
        pixel_vals = (bary_coords[..., None] * pixel_face_vals).sum(dim=-2)  # (N,H,W,K,D)
        ctx.save_for_backward(bary_coords, p2f)
        ctx.nf, ctx.d, ctx.n_pix = F, D, N * H * W * K
        return pixel_vals

    @staticmethod
    def backward(ctx, g):
        (bary, p2f) = ctx.saved_tensors
        F3, D, Np = ctx.nf * 3, ctx.d, ctx.n_pix
        E = 3 * Np                      # (pixel, corner) entries
        dev = g.device
        # Entry e = (flat pixel p, corner c) in row-major order of
        # (N, H, W, K, 3, D) == the gather's row order; its slot is
        # (face, corner) = p2f[p] * 3 + c, and its value is
        # bary[entry] * g[entry].
        contrib = (bary.view(Np, 3).unsqueeze(2) * g.view(Np, D).unsqueeze(1)).view(E, D)
        slot = (p2f.view(Np, 1) * 3 + torch.arange(3, device=dev, dtype=torch.int64)).view(E)
        # Tie-free composite key: (slot, entry) -> unique int64. argsort of
        # unique keys is the exact inverse permutation — a pure function of
        # the inputs regardless of sort stability.
        keys = slot * E + torch.arange(E, device=dev, dtype=torch.int64)
        order = torch.argsort(keys)
        skeys = keys[order]
        sslot = skeys // E
        pos = torch.arange(E, device=dev, dtype=torch.int64)
        # First/last segment position per slot: min and max are exact under
        # any accumulation order (the only reductions left besides the scan).
        first = torch.full((F3,), E, device=dev, dtype=torch.int64)
        last = torch.zeros(F3, dtype=torch.int64, device=dev)
        first.scatter_reduce_(0, sslot, pos, reduce='amin')
        last.scatter_reduce_(0, sslot, pos, reduce='amax')
        # scan[i] = sum of sorted values [0..i-1] (zero-padded front), so the
        # slot sum over positions [first, last] is scan[last+1] - scan[first].
        # Two-level fp64 ROW scan (same as DetBilinearSample): cumsum(dim=1)
        # is the fixed-order Sklansky block scan by construction; the per-row
        # prefix (<= 1024 fp64 values) is a single-tile scan. fp64 so the
        # segment subtraction cancels no mantissa bits: for these magnitudes
        # (bary <= 1, grid grads ~ 1e-6..1e-4, ~26 terms/slot at 512^2) each
        # segment lands exactly in fp64 and the fp32 cast is exact.
        Kc = 1024
        pad = (-E) % Kc
        Bn = (E + pad) // Kc
        assert Bn <= 1024, "larger images need a wider scan row"
        vord = contrib[order].double()
        if pad:
            vord = torch.cat([vord, torch.zeros(pad, D, device=dev, dtype=torch.float64)])
        v2 = vord.view(Bn, Kc, D)
        intra = v2.cumsum(dim=1)
        rowsums = intra[:, -1].contiguous()
        pre = rowsums.cumsum(0) - rowsums
        scan = torch.cat([torch.zeros(1, D, device=dev, dtype=torch.float64),
                          (intra + pre.view(Bn, 1, D)).view(-1, D)])
        has = first < E
        hi = last.clamp_(max=E - 1)
        seg = scan[hi + 1] - scan[first]          # (F3, D) fp64
        zero = torch.zeros((), device=dev, dtype=g.dtype)
        grad_attrs = torch.where(has.unsqueeze(1), seg, zero).to(g.dtype)
        return grad_attrs.view(1, ctx.nf, 3, D), None, None


def reg_loss(params):
    return torch.mean(torch.sum(torch.square(params), dim=1))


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
    bs, nf = faces.shape[:2]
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
    bs, nf = faces.shape[:2]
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


def tensor_vis_landmarks(images, landmarks, color="g"):
    vis_landmarks = []
    images = images.cpu().numpy()
    predicted_landmarks = landmarks.detach().cpu().numpy()

    for i in range(images.shape[0]):
        image = images[i]
        image = image.transpose(1, 2, 0)[:, :, [2, 1, 0]].copy()
        image = image * 255
        predicted_landmark = predicted_landmarks[i]
        image_landmarks = plot_all_kpts(image, predicted_landmark, color)
        vis_landmarks.append(image_landmarks)

    vis_landmarks = np.stack(vis_landmarks)
    vis_landmarks = (
        torch.from_numpy(vis_landmarks[:, :, :, [2, 1, 0]].transpose(0, 3, 1, 2))
        / 255.0
    )  # , dtype=torch.float32)
    return vis_landmarks


end_list = np.array([17, 22, 27, 42, 48, 31, 36, 68], dtype=np.int32) - 1


def plot_kpts(image, kpts, color="r"):
    """Draw 68 key points
    Args:
        image: the input image
        kpt: (68, 3).
    """
    c = (0, 100, 255)
    if color == "r":
        c = (0, 0, 255)
    elif color == "g":
        c = (0, 255, 0)
    elif color == "b":
        c = (255, 0, 0)

    image = image.copy()
    kpts = kpts.copy()

    # for j in range(kpts.shape[0] - 17):
    for j in range(kpts.shape[0]):
        # i = j + 17
        st = kpts[j, :2]
        image = cv2.circle(image, (int(st[0]), int(st[1])), 1, c, 2)
        if j in end_list:
            continue
        ed = kpts[j + 1, :2]
        image = cv2.line(
            image,
            (int(st[0]), int(st[1])),
            (int(ed[0]), int(ed[1])),
            (255, 255, 255),
            1,
        )

    return image


def plot_all_kpts(image, kpts, color="b"):
    if color == "r":
        c = (0, 0, 255)
    elif color == "g":
        c = (0, 255, 0)
    elif color == "b":
        c = (255, 0, 0)
    elif color == "p":
        c = (255, 100, 100)

    image = image.copy()
    kpts = kpts.copy()

    for i in range(kpts.shape[0]):
        st = kpts[i, :2]
        image = cv2.circle(image, (int(st[0]), int(st[1])), 1, c, 2)

    return image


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


def generate_triangles(h, w, margin_x=2, margin_y=5, mask=None):
    # quad layout:
    # 0 1 ... w-1
    # w w+1
    # .
    # w*h
    triangles = []
    for x in range(margin_x, w - 1 - margin_x):
        for y in range(margin_y, h - 1 - margin_y):
            triangle0 = [y * w + x, y * w + x + 1, (y + 1) * w + x]
            triangle1 = [y * w + x + 1, (y + 1) * w + x + 1, (y + 1) * w + x]
            triangles.append(triangle0)
            triangles.append(triangle1)
    triangles = np.array(triangles)
    triangles = triangles[:, [0, 2, 1]]
    return triangles


_ASPECT_RATIO_CACHE = {}


def get_aspect_ratio(images):
    h, w = images.shape[2:4]
    key = (int(h), int(w))
    aspect_ratio = _ASPECT_RATIO_CACHE.get(key)
    if aspect_ratio is None:
        ratio = w / h
        if ratio > 1.0:
            aspect_ratio = torch.tensor([1.0 / ratio, 1.0], device="cuda").float()[None]
        else:
            aspect_ratio = torch.tensor([1.0, ratio], device="cuda").float()[None]
        _ASPECT_RATIO_CACHE[key] = aspect_ratio
    return aspect_ratio


def is_optimizable(name, param_groups):
    for param in param_groups:
        if name.strip() in param["name"]:
            return True
    return False


def merge_views(views):
    grid = []
    for view in views:
        grid.append(np.concatenate(view, axis=2))
    grid = np.concatenate(grid, axis=1)

    # tonemapping
    return to_image(grid)


def to_image(img):
    img = (img.transpose(1, 2, 0) * 255)[:, :, [2, 1, 0]]
    img = np.minimum(np.maximum(img, 0), 255).astype(np.uint8)
    return img


def tensor2im(input_image, imtype=np.uint8):
    if isinstance(input_image, torch.Tensor):
        input_image = torch.clamp(input_image, -1.0, 1.0)
        image_tensor = input_image.data
    else:
        return input_image.reshape(3, 512, 512).transpose()
    image_numpy = image_tensor[0].cpu().float().numpy()
    if image_numpy.shape[0] == 1:
        image_numpy = np.tile(image_numpy, (3, 1, 1))
    image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    return image_numpy.astype(imtype)


def dump_point_cloud(name, view):
    _, _, h, w = view.shape
    np.savetxt(
        f"pc_{name}.xyz",
        view.permute(0, 2, 3, 1).reshape(h * w, 3).detach().cpu().numpy(),
        fmt="%f",
    )


def round_up_to_odd(f):
    return int(np.ceil(f) // 2 * 2 + 1)


def grid_sample(image, optical, align_corners=False):
    N, C, IH, IW = image.shape
    _, H, W, _ = optical.shape

    ix = optical[..., 0]
    iy = optical[..., 1]

    ix = ((ix + 1) / 2) * (IW - 1)
    iy = ((iy + 1) / 2) * (IH - 1)
    with torch.no_grad():
        ix_nw = torch.floor(ix)
        iy_nw = torch.floor(iy)
        ix_ne = ix_nw + 1
        iy_ne = iy_nw
        ix_sw = ix_nw
        iy_sw = iy_nw + 1
        ix_se = ix_nw + 1
        iy_se = iy_nw + 1

    nw = (ix_se - ix) * (iy_se - iy)
    ne = (ix - ix_sw) * (iy_sw - iy)
    sw = (ix_ne - ix) * (iy - iy_ne)
    se = (ix - ix_nw) * (iy - iy_nw)

    with torch.no_grad():
        torch.clamp(ix_nw, 0, IW - 1, out=ix_nw)
        torch.clamp(iy_nw, 0, IH - 1, out=iy_nw)

        torch.clamp(ix_ne, 0, IW - 1, out=ix_ne)
        torch.clamp(iy_ne, 0, IH - 1, out=iy_ne)

        torch.clamp(ix_sw, 0, IW - 1, out=ix_sw)
        torch.clamp(iy_sw, 0, IH - 1, out=iy_sw)

        torch.clamp(ix_se, 0, IW - 1, out=ix_se)
        torch.clamp(iy_se, 0, IH - 1, out=iy_se)

    image = image.view(N, C, IH * IW)

    nw_val = torch.gather(
        image, 2, (iy_nw * IW + ix_nw).long().view(N, 1, H * W).repeat(1, C, 1)
    )
    ne_val = torch.gather(
        image, 2, (iy_ne * IW + ix_ne).long().view(N, 1, H * W).repeat(1, C, 1)
    )
    sw_val = torch.gather(
        image, 2, (iy_sw * IW + ix_sw).long().view(N, 1, H * W).repeat(1, C, 1)
    )
    se_val = torch.gather(
        image, 2, (iy_se * IW + ix_se).long().view(N, 1, H * W).repeat(1, C, 1)
    )

    out_val = (
        nw_val.view(N, C, H, W) * nw.view(N, 1, H, W)
        + ne_val.view(N, C, H, W) * ne.view(N, 1, H, W)
        + sw_val.view(N, C, H, W) * sw.view(N, 1, H, W)
        + se_val.view(N, C, H, W) * se.view(N, 1, H, W)
    )

    return out_val


_EXTRA_FACES = None


def get_flame_extra_faces():
    global _EXTRA_FACES
    if _EXTRA_FACES is None:
        _EXTRA_FACES = _build_extra_faces().cuda()[None, ...]
    return _EXTRA_FACES


def _build_extra_faces():
    return torch.from_numpy(
            np.array(
                [
                [1573, 1572, 1860],
                [1742, 1862, 1572],
                [1830, 1739, 1665],
                [2857, 2862, 2730],
                [2708, 2857, 2730],
                [1862, 1742, 1739],
                [1830, 1862, 1739],
                [1852, 1835, 1666],
                [1835, 1665, 1666],
                [2862, 2861, 2731],
                [1747, 1742, 1594],
                [3497, 1852, 3514],
                [1595, 1747, 1594],
                [1746, 1747, 1595],
                [1742, 1572, 1594],
                [2941, 3514, 2783],
                [2708, 2945, 2857],
                [2941, 3497, 3514],
                [1852, 1666, 3514],
                [2930, 2933, 2782],
                [2933, 2941, 2783],
                [2862, 2731, 2730],
                [2945, 2930, 2854],
                [1835, 1830, 1665],
                [2857, 2945, 2854],
                [1572, 1862, 1860],
                [2854, 2930, 2782],
                [2708, 2709, 2943],
                [2782, 2933, 2783],
                [2708, 2943, 2945],
            ]
        )
    )


def rasterize_meshes_det(meshes, image_size, blur_radius=0.0, faces_per_pixel=1,
                         bin_size=None, max_faces_per_bin=None,
                         perspective_correct=True, clip_barycentric_coords=False,
                         cull_backfaces=True):
    """Deterministic variant of pytorch3d's rasterize_meshes (determinism
    source #9 — .bench/CUDA_GRAPH_BENCH.md / NOTES_det.md).

    p3d's bin_size=None heuristic uses the COARSE-TO-FINE path: the
    per-bin face list (bin_faces) is built with atomicAdd in the coarse
    CUDA pass (rasterize_coarse.cu: `start = atomicAdd(elems_per_bin...)`),
    so the face ORDER within each bin is GPU-schedule-dependent. The fine
    pass (rasterize_meshes.cu RasterizeMeshesFineCudaKernel) keeps the
    top-K faces per pixel with a STRICT `pz < q_max_z` replacement, so
    when the minimum z is TIED (bit-identical depth from two faces at one
    pixel) the winner = the first-processed of the tied faces =
    schedule-dependent. Tied pixels then take (face, bary) from either
    triangle -> interpolated attributes (uv/nrm/ndc) differ run-to-run ->
    photometric-loss seed -> trajectory fork (the cross-process X/Y
    lineage wobble and the intermittent fit-1 gate divergence, present in
    BOTH eager and compiled mode — the p3d kernel is mode-independent).

    Fix: p3d exposes the two phases separately
    (_C._rasterize_meshes_coarse / _rasterize_meshes_fine; the C++ driver
    is literally coarse -> fine with nothing in between). We split them
    and SORT each bin's face list by face index before the fine pass.
    The atomicAdd only affected order, never the per-bin face SET, so the
    candidate set — and therefore every non-tied pixel's output — is
    bit-identical to the stock path; tied pixels now resolve to the
    lowest face index, a pure function of the geometry. Same kernels and
    arguments, +one int32 torch.sort per refresh (~0.5 ms at 512^2,
    static shape, CUDA-graph-capturable).

    No clipping is supported (the tracker's cameras run with
    z_clip_value=None, cull_to_frustum=False — the tracker never clips).
    """
    from pytorch3d import _C
    from pytorch3d.renderer.mesh.rasterize_meshes import parse_image_size

    verts_packed = meshes.verts_packed()
    faces_packed = meshes.faces_packed()
    face_verts = verts_packed[faces_packed]
    mesh_to_face_first_idx = meshes.mesh_to_faces_packed_first_idx()
    num_faces_per_mesh = meshes.num_faces_per_mesh()
    clipped_faces_neighbor_idx = torch.full(
        size=(face_verts.shape[0],), fill_value=-1,
        device=face_verts.device, dtype=torch.int64)

    im_size = parse_image_size(image_size)
    max_image_size = max(*im_size)
    # Same heuristic as p3d 0.7.8 rasterize_meshes (bin_size=None):
    # 64->8, <256->16, <512->32, <1024->64, else 128. Pinned here so a
    # p3d upgrade cannot silently change the rasterization path.
    if bin_size is None:
        if not verts_packed.is_cuda:
            bin_size = 0
        elif max_image_size <= 64:
            bin_size = 8
        else:
            bin_size = int(2 ** max(np.ceil(np.log2(max_image_size)) - 4, 4))
    if max_faces_per_bin is None:
        max_faces_per_bin = int(max(10000, meshes._F / 5))

    if bin_size == 0 or max_faces_per_bin == 0:
        # Naive per-pixel path is deterministic by construction (fixed
        # face loop order, total-order (z, idx) sort, one write per
        # output element).
        return _C._rasterize_meshes_naive(
            face_verts, mesh_to_face_first_idx, num_faces_per_mesh,
            clipped_faces_neighbor_idx, im_size, blur_radius,
            faces_per_pixel, perspective_correct, clip_barycentric_coords,
            cull_backfaces)

    bin_faces = _C._rasterize_meshes_coarse(
        face_verts, mesh_to_face_first_idx, num_faces_per_mesh,
        im_size, blur_radius, bin_size, max_faces_per_bin)
    # Source #9: make the per-bin candidate order deterministic —
    # ascending face index; the -1 sentinels sort to the front and the
    # fine kernel skips them. Content unchanged, order canonicalized.
    bin_faces = torch.sort(bin_faces, dim=-1)[0]
    return _C._rasterize_meshes_fine(
        face_verts, bin_faces, clipped_faces_neighbor_idx,
        im_size, blur_radius, bin_size, faces_per_pixel,
        perspective_correct, clip_barycentric_coords, cull_backfaces)
