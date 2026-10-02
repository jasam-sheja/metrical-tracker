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

"""Canonical FLAME tracker.

Shared by:
  - ``tracker.py`` (single-actor entry point, see ``__main__``)
  - ``tracker-gen-dataset.py`` (multi-actor dataset generator)

Heavy, config-static components (FLAME, FLAMETex, Renderer and the debug
rasterizer/shader) are built once and shared between ``Tracker`` instances
through :func:`get_shared_models`, so a multi-actor run pays the model
build and ``torch.compile`` cost only once per process.
"""

import os
import os.path
from enum import Enum
from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from loguru import logger
from pytorch3d.io import load_obj
from pytorch3d.renderer import (
    RasterizationSettings, PointLights, MeshRenderer, MeshRasterizer,
    TexturesVertex, SoftPhongShader, look_at_view_transform, PerspectiveCameras, BlendParams,
)
from pytorch3d.structures import Meshes
from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix
from pytorch3d.utils import opencv_from_cameras_projection
from tqdm import tqdm

import util
from configs.config import parse_args
from datasets import prediction_io
from datasets.generate_dataset import GeneratorDataset
from flame.FLAME import FLAME, FLAMETex
from renderer import Renderer

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

MESH_FILE = 'data/head_template_mesh.obj'

I = torch.eye(3, device='cuda')[None].detach()
I6D = matrix_to_rotation_6d(I)
mediapipe_idx = np.load('flame/mediapipe/mediapipe_landmark_embedding.npz', allow_pickle=True, encoding='latin1')['landmark_indices'].astype(int)
left_iris_mp = [468, 469, 470, 471, 472]
right_iris_mp = [473, 474, 475, 476, 477]


class View(Enum):
    GROUND_TRUTH = 1
    COLOR_OVERLAY = 2
    SHAPE_OVERLAY = 4
    SHAPE = 8
    LANDMARKS = 16
    HEATMAP = 32
    DEPTH = 64


def seed(rank=42):
    torch.manual_seed(rank)
    torch.cuda.manual_seed(rank)
    cudnn.deterministic = True
    cudnn.benchmark = False
    np.random.seed(rank)


# ---------------------------------------------------------------------------
# Shared (config-static) model cache
# ---------------------------------------------------------------------------

_SHARED_MODELS = {}


def _shared_model_key(config):
    return (
        os.path.abspath(config.flame_geom_path),
        os.path.abspath(config.flame_lmk_path),
        os.path.abspath(config.tex_space_path),
        tuple(config.image_size),
        config.num_shape_params,
        config.num_exp_params,
        config.tex_params,
        int(getattr(config, 'uv_mask_size', 2048)),
    )


def _build_shared_models(config, device):
    flame = FLAME(config).to(device)
    # The original code also compiled FLAME/FLAMETex here (the driver's
    # setup_renderer); METRICAL_COMPILE=0 (via --compile-mode eager) skips
    # these for the diagnostic eager path. See the note in util.py.
    if util._COMPILE_HOT_PATH:
        flame.compile()
    flametex = FLAMETex(config).to(device)
    if util._COMPILE_HOT_PATH:
        flametex.compile()

    h, w = config.image_size
    diff_renderer = Renderer(
        (h, w), obj_filename=MESH_FILE,
        uv_mask_size=int(getattr(config, 'uv_mask_size', 2048)),
    ).to(device)

    faces = load_obj(MESH_FILE)[1]

    raster_settings = RasterizationSettings(
        image_size=(h, w),
        faces_per_pixel=1,
        cull_backfaces=True,
        perspective_correct=True,
    )
    lights = PointLights(
        device=device,
        location=((0.0, 0.0, 5.0),),
        ambient_color=((0.5, 0.5, 0.5),),
        diffuse_color=((0.5, 0.5, 0.5),),
    )
    mesh_rasterizer = MeshRasterizer(raster_settings=raster_settings)
    debug_renderer = MeshRenderer(
        rasterizer=mesh_rasterizer,
        shader=SoftPhongShader(device=device, lights=lights),
    )

    return SimpleNamespace(
        flame=flame,
        flametex=flametex,
        diff_renderer=diff_renderer,
        faces=faces,
        lights=lights,
        mesh_rasterizer=mesh_rasterizer,
        debug_renderer=debug_renderer,
    )


def get_shared_models(config, device, share=True):
    """Return the shared model bundle for this config, building it on first use.

    With ``share=False`` a private bundle is built (single-use entry points).
    """
    if share:
        key = _shared_model_key(config)
        assets = _SHARED_MODELS.get(key)
        if assets is None:
            assets = _build_shared_models(config, device)
            _SHARED_MODELS[key] = assets
        return assets
    return _build_shared_models(config, device)


# ---------------------------------------------------------------------------
# CUDA-graph mode (METRICAL_CUDAGRAPHS) — see .bench/CUDA_GRAPH_BENCH.md
# ---------------------------------------------------------------------------

# All 11 param names every optimize_color body reads (via get_param, with a
# getattr(self, name) fallback for non-targets).
_CG_ALL_NAMES = ('R', 't', 'focal_length', 'principal_point', 'shape', 'exp',
                 'eyes', 'eyelids', 'jaw', 'tex', 'sh')
# Eager iters per level before the first capture: they absorb any per-level
# compile warmup AND are executed for real (a capture run only RECORDS).
_CG_WARM = 3

_CG = None  # one-time-per-process persistent state


def _cg_enabled():
    """METRICAL_CUDAGRAPHS gate. Unset: follow METRICAL_COMPILE (the capture
    mechanism is the same; compile mode only changes which kernels get
    recorded). '0': the original eager loop, byte-unchanged."""
    v = os.environ.get('METRICAL_CUDAGRAPHS')
    if v is None:
        v = os.environ.get('METRICAL_COMPILE', '1')
    return v != '0'


def _cg_state():
    """Lazy module-level state: the graphs, shared pool, persistent param
    buffers and per-size image/fragment buffers live for the whole process —
    one capture per (tracker, context, size, dense) combination (19 total in
    the standard 4-level config)."""
    global _CG
    if _CG is None:
        _CG = {
            'pool': torch.cuda.graph_pool_handle(),
            'trackers': {},  # id(tracker) -> strong ref (id-recycling guard;
                             # graphs bake in the tracker's module tensors)
            'params': {},    # ctx -> {name: persistent buffer (requires_grad)}
            'opts': {},      # ctx -> fused Adam over the persistent buffers
            'graphs': {},    # (id, ctx, h, w, dense, 'nr'|'r') -> (graph, out)
            'img': {},       # (h, w) -> static flipped-image buffer
            'frag': {},      # (h, w) -> (bary, p2f, zbuf, vismask) bufs
            'isize': {},     # (h, w) -> image-size tensor with a STABLE
                             # data_ptr (the captured camera_matrices bakes
                             # its pointer in; a per-level tensor is unbound
                             # at level end and its block is reusable)
        }
    return _CG


def _cg_ensure_ctx(cg, tracker, ctx, params_func):
    """Create the persistent param buffers + one fused Adam per context
    ('color' / 'init' / 'tracking'). The optimizer is built ONCE: its groups
    point at the persistent buffers, so every level of every fit reuses the
    same param and state pointers (a hard requirement for replay).

    params_func (the same clone_params_* the eager path uses) is called once
    for its group spec — names + lrs, including the config-dependent
    optimize_shape / optimize_jaw entries; the clones it allocates are
    discarded. Buffers are seeded from tracker attributes per level.
    """
    if ctx in cg['params']:
        return
    spec = params_func()
    bufs = {n: getattr(tracker, n).clone().detach().requires_grad_(True)
            for n in _CG_ALL_NAMES}
    groups = [{'params': [bufs[n]], 'lr': g['lr'], 'name': list(g['name']),
               'capturable': True}
              for g in spec for n in g['name']]
    opt = torch.optim.Adam(groups, fused=True)
    # Warmup iters step this optimizer EAGERLY (uncaptured) every level;
    # all-groups-capturable would warn once per instance — suppress.
    # capturable=True is math-inert for the fused path (P3 probe): the
    # _fused_adam kernel ignores it, so trajectories stay bit-identical to
    # the eager (capturable=False) optimizer.
    opt._warned_capturable_if_run_uncaptured = True
    cg['params'][ctx] = bufs
    cg['opts'][ctx] = opt
    del spec


def _cg_reset_opt_state(opt):
    """Per-level optimizer state reset: zero the fused-Adam state IN PLACE —
    the same storage the captured _foreach_add_/fused_adam kernels write —
    so a fresh level starts from the same state a per-level eager optimizer
    would (P3 probe: bit-identical incl. mid-level reset)."""
    for group in opt.param_groups:
        for p in group['params']:
            if p in opt.state:
                st = opt.state[p]
                st['step'].zero_()
                st['exp_avg'].zero_()
                st['exp_avg_sq'].zero_()


def _cg_level_bufs(cg, h, w, device):
    """Persistent per-size image + fragment buffers (stable pointers baked
    into the graphs). bary (1,H,W,1,3) f32, p2f (1,H,W,1) i64,
    zbuf (1,1,H,W) f32, vismask (1,H,W,1) f32 — the rasterize output layout."""
    key = (h, w)
    img = cg['img'].get(key)
    if img is None:
        img = torch.empty(1, 3, h, w, device=device, dtype=torch.float32)
        cg['img'][key] = img
    frag = cg['frag'].get(key)
    if frag is None:
        frag = (
            torch.empty(1, h, w, 1, 3, device=device, dtype=torch.float32),
            torch.empty(1, h, w, 1, device=device, dtype=torch.int64),
            torch.empty(1, 1, h, w, device=device, dtype=torch.float32),
            torch.empty(1, h, w, 1, device=device, dtype=torch.float32),
        )
        cg['frag'][key] = frag
    return img, frag


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class Tracker(object):
    def __init__(self, device='cuda:0', share_models=True, save_canonical=False):
        self.device = device
        self.share_models = share_models
        # NOTE: stored under a different name than the method below — an
        # instance attribute `self.save_canonical` would shadow the bound
        # method (the original code had this latent bug; it was masked
        # because the only caller that set the flag also hit the shadowing).
        self.export_canonical = save_canonical

        # Determinism (source #8, see .bench/scratch/cudagraph/NOTES_det.md):
        # inductor's CachingAutotuner benchmarks its multi-config
        # pointwise/reduction kernels with do_bench_gpu on the FIRST call of
        # the process; the picked config depends on machine load at that
        # moment (on-disk .best_config files record XBLOCK picks of 8/w2,
        # 32/w4 and 128/w8 for the SAME _dense_tail kernel across processes;
        # probe24 confirms the per-run selection). Different picks are
        # bit-different — a different triton tile layout changes the
        # reduction association of the fused SH-sum/grid_sample kernel — so
        # compile mode diverged 1-2 ulp run-to-run (the heisenbug: any
        # instrumentation that idles the GPU during the benchmark suppresses
        # it). The _dense_tail frame additionally recompiles in per-size and
        # dynamic-shape variants with separate .best_config cache paths, so
        # the race re-arms intermittently instead of staying pinned.
        # Disabling pointwise autotuning makes every such kernel fall back to
        # its single heuristic-default config: no benchmark, no on-disk
        # cache, load-independent, and bit-identical across all dt variants,
        # so no guard-routing subtlety can change the bits. Codegen-only
        # (no effect at CUDA-graph capture/replay time); eager mode is
        # untouched.
        import torch._inductor.config as _inductor_config
        _inductor_config.triton.autotune_pointwise = False
        # (2) Backward cumsum / split_scan leg: those are persistent
        # REDUCTION kernels, and with dynamic_scale_rblock=True (default)
        # inductor's precompile adds a half-RBLOCK launcher, so the
        # CachingAutotuner still sees len(launchers) > 1 and runs a
        # load-dependent do_bench_gpu on the first backward of the process
        # even with the pointwise flag above (probe27: RBLOCK 128 vs 64).
        # Different RBLOCK = different split accumulation = 1-ulp
        # dL_tex differences across processes. Disabling it leaves
        # REDUCTION kernels a single heuristic config: no benchmark, no
        # .best_config, deterministic.
        _inductor_config.dynamic_scale_rblock = False
        # (3) Frame pinning lives at the _dense_tail call site
        # (renderer.py): torch._dynamo.mark_dynamic on the varying H/W
        # dims forces the FIRST trace to emit the single dynamic-size
        # frame. Without it the first 512^2 call pins a static frame and
        # the first small-size call re-traces a second frame with a
        # different inductor fusion (1-2 ulp on face pixels), and which
        # frame a given dt call dispatches to is then history-dependent
        # (the heisenbug). The other compiled hot functions
        # (_world_to_ndc, _interp_fragments) have bit-equivalent
        # static/dynamic variants (probe24/27: rasterized inputs
        # bit-identical A/B across the split), so only _dense_tail needs
        # pinning.

        # Compiled per-iter camera math (util.camera_matrices): one AOT
        # region instead of the eager p3d Transform3d chain. In eager mode
        # (METRICAL_COMPILE=0) this is the plain function — same math.
        self._camera_matrices = util.camera_matrices

        # caution: the first call would fix the weights of the compiled function 
        # to the first input config. There will be no warning if the input config 
        # changes in subsequent calls. The user must ensure that the input config 
        # is consistent across calls to avoid unexpected behavior.
        # Lazily created once mica_shape is known (see optimize_camera)
        self._regularization_loss = None
        # One LandmarksLoss per pyramid level, cached across frames. A fresh
        # instance per call makes dynamo recompile the compiled loss (fwd +
        # AOT bwd) per level per call (~1.3 s/level, measured); per-frame
        # targets are updated in place (see update_targets).
        self._landmark_loss_cache = {}
        self._faces_idx = None
    
    def set_config(self, config):
        self.config = config
        self.pyr_levels = config.pyr_levels
        # NOTE: cameras use the p3d 0.7.8 default in_ndc=True — fl/pp are in
        # NDC units (fl initialized to 5000/image_size, pp=(0,0)), matching the
        # original production environment exactly. Do NOT pass in_ndc=False.
        self.cameras = PerspectiveCameras()
        self.actor_name = self.config.config_name
        self.kernel_size = self.config.kernel_size
        self.sigma = None if self.config.sigma == -1 else self.config.sigma
        self.global_step = 0

        self.save_folder = self.config.save_folder
        self.output_folder = os.path.join(self.save_folder, self.actor_name)
        self.intermediates_root = self.config.intermediates_root or ''
        self.create_output_folders()
        # self._log_handle = logger.add(
        #     os.path.join(self.save_folder, f'{self.actor_name}.log'))

        # Latter will be set up
        self.frame = 0
        self.is_initializing = False
        self.image_size = torch.tensor([[config.image_size[0], config.image_size[1]]], device=self.device)
        self.config.image_size = self.get_image_size()
        # Per-frame predictions, accumulated in memory (frame_id -> dict of
        # numpy arrays); written to <save_folder>/<actor>.tar at the end of
        # the run (see save_predictions_tar / datasets.prediction_io).
        self.pred_frames = {}

        if config.tb_log:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=self.save_folder + self.actor_name + '/logs')
        else:
            self.writer = None

        self.assets = get_shared_models(config, self.device, share=self.share_models)
        self.flame = self.assets.flame
        self.flametex = self.assets.flametex
        self.flametex.set_actor(config.actor)
        self.diff_renderer = self.assets.diff_renderer
        self.faces = self.assets.faces
        self.lights = self.assets.lights
        self.mesh_rasterizer = self.assets.mesh_rasterizer
        self.debug_renderer = self.assets.debug_renderer

    def close(self):
        """Release per-actor resources. Shared models are kept for reuse."""
        # try:
        #     logger.remove(self._log_handle)
        # except ValueError:
        #     pass
        if getattr(self, 'dataset', None) is not None:
            self.dataset.close()

    def get_image_size(self):
        return self.image_size[0][0].item(), self.image_size[0][1].item()

    def create_output_folders(self):
        # Without --intermediates-root the output dir holds only the per-video
        # .tar predictions and the train log.
        Path(self.save_folder).mkdir(parents=True, exist_ok=True)
        if self.intermediates_root:
            ir = os.path.join(self.intermediates_root, self.actor_name)
            for sub in ('input', 'pyramid', 'mesh', 'depth'):
                Path(os.path.join(ir, sub)).mkdir(parents=True, exist_ok=True)
            self.input_folder = os.path.join(ir, 'input')
            self.pyramid_folder = os.path.join(ir, 'pyramid')
            self.mesh_folder = os.path.join(ir, 'mesh')
            self.depth_folder = os.path.join(ir, 'depth')
        else:
            self.input_folder = self.pyramid_folder = self.mesh_folder = self.depth_folder = ''

    def set_image_size(self):
        """Point the (shared) rasterizers at the current image size."""
        size = [self.get_image_size()[0], self.get_image_size()[1]]
        self.diff_renderer.set_size(size)
        self.debug_renderer.rasterizer.raster_settings.image_size = size

    def save_checkpoint(self, frame_id, save_mesh=False):
        # The prediction for this frame is accumulated in memory
        # (self.pred_frames); it goes into the per-video .tar written at the
        # end of the run (see save_predictions_tar).
        opencv = opencv_from_cameras_projection(self.cameras, self.image_size)

        self.pred_frames[frame_id] = {
            'exp': self.exp.clone().detach().cpu().numpy(),
            'shape': self.shape.clone().detach().cpu().numpy(),
            'tex': self.tex.clone().detach().cpu().numpy(),
            'sh': self.sh.clone().detach().cpu().numpy(),
            'eyes': self.eyes.clone().detach().cpu().numpy(),
            'eyelids': self.eyelids.clone().detach().cpu().numpy(),
            'jaw': self.jaw.clone().detach().cpu().numpy(),
            'camera_R': self.R.clone().detach().cpu().numpy(),
            'camera_t': self.t.clone().detach().cpu().numpy(),
            'camera_fl': self.focal_length.clone().detach().cpu().numpy(),
            'camera_pp': self.principal_point.clone().detach().cpu().numpy(),
            'opencv_R': opencv[0].clone().detach().cpu().numpy(),
            'opencv_t': opencv[1].clone().detach().cpu().numpy(),
            'opencv_K': opencv[2].clone().detach().cpu().numpy(),
            'img_size': self.image_size.clone().detach().cpu().numpy()[0],
            'global_step': self.global_step
        }

        if not (save_mesh and self.intermediates_root):
            return

        vertices, _, _ = self.flame(
            cameras=torch.inverse(self.cameras.R),
            shape_params=self.shape,
            expression_params=self.exp,
            eye_pose_params=self.eyes,
            jaw_pose_params=self.jaw,
            eyelid_params=self.eyelids
        )

        f = self.diff_renderer.faces[0].cpu().numpy()
        v = vertices[0].cpu().numpy()
        trimesh.Trimesh(faces=f, vertices=v, process=False).export(f'{self.mesh_folder}/{frame_id}.ply')

    def save_predictions_tar(self):
        tar_path = os.path.join(self.save_folder, f'{self.actor_name}.tar')
        prediction_io.write_frames_tar(self.pred_frames, tar_path)
        logger.info(f'Saved {len(self.pred_frames)} frames to {tar_path}')

    def save_canonical(self):
        if not self.intermediates_root:
            return
        canon = os.path.join(self.intermediates_root, self.actor_name, "canonical.obj")
        if not os.path.exists(canon):
            from scipy.spatial.transform import Rotation as R
            rotvec = np.zeros(3)
            rotvec[0] = 12.0 * np.pi / 180.0
            jaw = matrix_to_rotation_6d(torch.from_numpy(R.from_rotvec(rotvec).as_matrix())[None, ...].cuda()).float()
            vertices = self.flame(cameras=torch.inverse(self.cameras.R), shape_params=self.shape, jaw_pose_params=jaw)[0].detach()
            faces = self.diff_renderer.faces[0].cpu().numpy()
            trimesh.Trimesh(faces=faces, vertices=vertices[0].cpu().numpy(), process=False).export(canon)

    def get_heatmap(self, values):
        l2 = util.tensor2im(values)
        l2 = cv2.cvtColor(l2, cv2.COLOR_RGB2BGR)
        l2 = cv2.normalize(l2, None, 0, 255, cv2.NORM_MINMAX)
        heatmap = cv2.applyColorMap(l2, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(cv2.addWeighted(heatmap, 0.75, l2, 0.25, 0).astype(np.uint8), cv2.COLOR_BGR2RGB) / 255.
        heatmap = torch.from_numpy(heatmap).permute(2, 0, 1)

        return heatmap

    def update_prev_frame(self):
        self.prev_R = self.R.clone().detach()
        self.prev_t = self.t.clone().detach()
        self.prev_exp = self.exp.clone().detach()
        self.prev_eyes = self.eyes.clone().detach()
        self.prev_jaw = self.jaw.clone().detach()

    def render_shape(self, vertices, faces=None, white=True):
        B = vertices.shape[0]
        V = vertices.shape[1]
        if faces is None:
            if self._faces_idx is None:
                self._faces_idx = self.faces.verts_idx.to(self.device)
            faces = self._faces_idx[None].expand(B, -1, -1)
        if white:
            verts_rgb = torch.ones(B, V, 3, device=vertices.device)
        else:
            verts_rgb = (torch.tensor([80, 140, 200], device=vertices.device, dtype=torch.float32) / 255.)
            verts_rgb = verts_rgb[None, None, :].expand(B, V, 3)
        textures = TexturesVertex(verts_features=verts_rgb)
        meshes_world = Meshes(verts=[vertices[i] for i in range(B)], faces=[faces[i] for i in range(B)], textures=textures)

        blend = BlendParams(background_color=(1.0, 1.0, 1.0))

        fragments = self.mesh_rasterizer(meshes_world, cameras=self.cameras)
        rendering = self.debug_renderer.shader(fragments, meshes_world, cameras=self.cameras, blend_params=blend)
        rendering = rendering.permute(0, 3, 1, 2).detach()
        return rendering[:, 0:3, :, :]

    def to_cuda(self, batch, unsqueeze=False):
        for key in batch.keys():
            if torch.is_tensor(batch[key]):
                batch[key] = batch[key].to(self.device)
                if unsqueeze:
                    batch[key] = batch[key][None]

        return batch

    def create_parameters(self):
        bz = 1
        R, T = look_at_view_transform(dist=1.0)
        self.R = nn.Parameter(matrix_to_rotation_6d(R).to(self.device))
        self.t = nn.Parameter(T.to(self.device))
        # Note: wraps mica_shape's storage by design (original behavior):
        # self.shape starts equal to the MICA shape and is only optimized
        # through cloned parameters in the optimizer groups.
        self.shape = nn.Parameter(self.mica_shape)
        self.mica_shape = nn.Parameter(self.mica_shape)
        self.tex = nn.Parameter(torch.zeros(bz, self.config.tex_params).float().to(self.device))
        self.exp = nn.Parameter(torch.zeros(bz, self.config.num_exp_params).float().to(self.device))
        self.sh = nn.Parameter(torch.zeros(bz, 9, 3).float().to(self.device))
        self.focal_length = nn.Parameter(torch.tensor([[5000 / self.get_image_size()[0]]]).to(self.device))
        self.principal_point = nn.Parameter(torch.zeros(bz, 2).float().to(self.device))
        self.eyes = nn.Parameter(torch.cat([matrix_to_rotation_6d(I), matrix_to_rotation_6d(I)], dim=1))
        self.jaw = nn.Parameter(matrix_to_rotation_6d(I))
        self.eyelids = nn.Parameter(torch.zeros(bz, 2).float().to(self.device))

    @staticmethod
    def save_tensor(tensor, path='tensor.jpg'):
        img = (tensor[0].detach().cpu().numpy().transpose(1, 2, 0).copy() * 255)[:, :, [2, 1, 0]]
        img = np.minimum(np.maximum(img, 0), 255).astype(np.uint8)
        cv2.imwrite(path, img)

    def parse_mask(self, ops, batch, visualization=False):
        result = ops['mask_images_rendering']

        if visualization:
            result = ops['mask_images']

        return result.detach()

    def update(self, param_groups):
        for param in param_groups:
            for i, name in enumerate(param['name']):
                setattr(self, name, nn.Parameter(param['params'][i].clone().detach()))

    def get_param(self, name, param_groups):
        for param in param_groups:
            if name in param['name']:
                return param['params'][param['name'].index(name)]
        return getattr(self, name)

    def clone_params_tracking(self):
        params = [
            {'params': [nn.Parameter(self.exp.clone())], 'lr': 0.025, 'name': ['exp']},
            {'params': [nn.Parameter(self.eyes.clone())], 'lr': 0.001, 'name': ['eyes']},
            {'params': [nn.Parameter(self.eyelids.clone())], 'lr': 0.001, 'name': ['eyelids']},
            {'params': [nn.Parameter(self.R.clone())], 'lr': self.config.rotation_lr, 'name': ['R']},
            {'params': [nn.Parameter(self.t.clone())], 'lr': self.config.translation_lr, 'name': ['t']},
            {'params': [nn.Parameter(self.sh.clone())], 'lr': 0.001, 'name': ['sh']}
        ]

        if self.config.optimize_jaw:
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

        if self.config.optimize_shape:
            params.append({'params': [nn.Parameter(self.shape.clone().detach())], 'lr': 0.025, 'name': ['shape']})

        if self.config.optimize_jaw:
            params.append({'params': [nn.Parameter(self.jaw.clone().detach())], 'lr': 0.001, 'name': ['jaw']})

        return params

    def clone_params_color(self):
        params = [
            {'params': [nn.Parameter(self.sh.clone())], 'lr': 0.05, 'name': ['sh']},
            {'params': [nn.Parameter(self.tex.clone())], 'lr': 0.05, 'name': ['tex']},
        ]

        return params

    def _get_regularization_loss(self):
        """RegularizationLoss is level-independent; build (and compile) it once."""
        if self._regularization_loss is None:
            self._regularization_loss = util.RegularizationLoss(config=self.config, mica_shape=self.mica_shape)
        return self._regularization_loss

    @staticmethod
    def reduce_loss(losses):
        all_loss = 0.
        for key in losses.keys():
            all_loss = all_loss + losses[key]
        losses['all_loss'] = all_loss
        return all_loss

    def optimize_camera(self, batch, steps=1000):
        batch = self.to_cuda(batch)
        images, landmarks, landmarks_dense, lmk_dense_mask, lmk_mask = self.parse_batch(batch)

        h, w = images.shape[2:4]
        self.shape = batch['shape']
        self.mica_shape = batch['shape'].clone().detach()  # Save it for regularization

        # Important to initialize
        self.create_parameters()

        params = [{'params': [self.t, self.R, self.focal_length, self.principal_point], 'lr': 0.05}]

        optimizer = torch.optim.Adam(params, fused=True)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.1)

        t = tqdm(range(steps), desc='', leave=True)
        prev_loss = np.inf
        platau_count = 0
        for k in t:
            self.cameras = PerspectiveCameras(
                device=self.device,
                principal_point=self.principal_point,
                focal_length=self.focal_length,
                R=rotation_6d_to_matrix(self.R), T=self.t,
                image_size=self.image_size
            )
            _, lmk68, lmkMP = self.flame(cameras=torch.inverse(self.cameras.R), shape_params=self.shape, expression_params=self.exp, eye_pose_params=self.eyes, jaw_pose_params=self.jaw)
            points68 = self.cameras.transform_points_screen(lmk68)[..., :2]
            pointsMP = self.cameras.transform_points_screen(lmkMP)[..., :2]

            losses = {}
            losses['pp_reg'] = torch.sum(self.principal_point ** 2)
            losses['lmk68'] = util.lmk_loss(points68, landmarks[..., :2], [h, w], lmk_mask) * self.config.w_lmks
            losses['lmkMP'] = util.lmk_loss(pointsMP, landmarks_dense[..., :2], [h, w], lmk_dense_mask) * self.config.w_lmks

            all_loss = 0.
            for key in losses.keys():
                all_loss = all_loss + losses[key]
            losses['all_loss'] = all_loss

            optimizer.zero_grad()
            all_loss.backward()
            optimizer.step()
            scheduler.step()

            loss = all_loss.item()
            if prev_loss - loss < 1e-6:
                platau_count += 1
            else:
                platau_count = 0
                prev_loss = loss
            if platau_count > 50:
                break
            t.set_description(f'Loss for camera {loss:.4f}')
            self.frame += 1
            if k % 100 == 0 and k > 0 and self.config.camera_viz:
                self.checkpoint(batch, visualizations=[[View.GROUND_TRUTH, View.LANDMARKS, View.SHAPE_OVERLAY]], frame_dst='/camera', save_ckpt=False)

        self.frame = 0

    def _cg_body(self, opt, k, shape, exp, eyes, eyelids, jaw, tex, sh,
                 t, R, fl, pp, image_size_t, flipped, dense, square,
                 aspect_ratio, pho_weight_func, landmark_loss, regularization_loss):
        """One optimize_color iteration over PERSISTENT buffers — the exact
        statement sequence of the eager loop body (same kernels, same order),
        written to be captured by a CUDA graph (see
        .bench/CUDA_GRAPH_BENCH.md).

        Returns (all_loss, losses): all_loss is the graph's output tensor,
        read via .item() after every replay; the losses dict is consumed
        during the eager warmup only (p=0 log + tensorboard scalars).
        """
        losses = {}
        # Per-iter camera math as one compiled region (util.
        # camera_matrices): replaces the p3d Transform3d chain
        # (~8 torch.eye + ~60 small kernels/iter, all on the
        # differentiable path). Rmat keeps the hoisted camera object
        # current for the p3d rasterization refresh every 8 iters.
        # return order: (M, E, Kp, R, Rinv)
        M, E, Kp, Rmat, Rinv = self._camera_matrices(R, t, fl, pp, image_size_t)
        # detach: a WARMUP (legacy-stream) Rmat stored here would survive to
        # the capture boundary via self.cameras and pin the legacy
        # AccumulateGrad(R) node, which the captured backward would then
        # reuse (the crash-3 legacy-stream error above). In CG mode the
        # camera is a data holder; detach shares storage, so the captured
        # Rmat (allocated in the graph pool) stays live and replays update
        # it in place.
        self.cameras.R = Rmat.detach()
        vertices, lmk68, lmkMP = self.flame(
            cameras=Rinv,
            shape_params=shape,
            expression_params=exp,
            eye_pose_params=eyes,
            jaw_pose_params=jaw,
            eyelid_params=eyelids
        )
        losses.update(landmark_loss(vertices, lmk68, lmkMP, self.cameras, M=M))
        losses.update(regularization_loss(shape, exp, tex, eyes, jaw, eyelids, pp))

        # Dense term (look at the config pyr_levels)
        if dense:
            albedos = self.flametex(tex)
            # cg_meshes: persistent detached Meshes pair — p3d's
            # Meshes.__init__ syncs the GPU (faces validation), so it cannot
            # run inside a capture; the renderer refreshes their vertex
            # storage in place (see renderer._cg_meshes).
            ops = self.diff_renderer(vertices, albedos, sh, self.cameras,
                                     ndc_matrices=(E, Kp),
                                     cg_meshes=self.diff_renderer._cg_meshes(vertices))

            # Photometric dense term
            grid = ops['position_images'].permute(0, 2, 3, 1)[:, :, :, :2]
            if square:
                sampled_image = F.grid_sample(flipped, grid, align_corners=False)
            else:
                sampled_image = F.grid_sample(flipped, grid * aspect_ratio, align_corners=False)

            # parse_mask reads only ops['mask_images_rendering'] (batch is
            # unused on the non-viz path)
            losses['loss/pho'] = util.pixel_loss(ops['images'], sampled_image, self.parse_mask(ops, None)) * pho_weight_func(k)

        all_loss = self.reduce_loss(losses)
        # set_to_none=False: the grads must stay in the persistent
        # (graph-baked) buffers; bit-identical to the eager default
        # (zeroing a zero-grad buffer is exact: 0 + g == g).
        opt.zero_grad(set_to_none=False)
        all_loss.backward()
        opt.step()
        return all_loss, losses

    def optimize_color(self, batch, pyramid, params_func, pho_weight_func, cg_context=None):
        self.update_prev_frame()
        images, landmarks, landmarks_dense, lmk_dense_mask, lmk_mask = self.parse_batch(batch)

        aspect_ratio = util.get_aspect_ratio(images)
        h, w = images.shape[2:4]
        square = h == w
        logs = []

        # CUDA-graph mode (METRICAL_CUDAGRAPHS; see .bench/CUDA_GRAPH_BENCH.md):
        # one capture per (tracker, context, level-size, dense). The bodies
        # read PERSISTENT param/image/fragment buffers so every replay sees
        # stable pointers. cg_context ('color' / 'init' / 'tracking') is passed
        # by the callers; None keeps the original eager loop unconditionally.
        cg = _cg_state() if (cg_context is not None and _cg_enabled()) else None
        if cg is not None:
            _cg_ensure_ctx(cg, self, cg_context, params_func)
            # Strong ref: id(self) must not be recycled while graphs that bake
            # in this tracker's module tensors (per-tracker LandmarksLoss /
            # RegularizationLoss instances) are alive.
            cg['trackers'][id(self)] = self
            opt_cg = cg['opts'][cg_context]
        for k, level in enumerate(pyramid):
            img, iters, size, image_size = level
            if cg is not None:
                # Graph mode: persistent per-context optimizer over persistent
                # buffers (built once per context, see _cg_ensure_ctx). Seed
                # the buffers with this fit's starting values — exactly what
                # params_func() would clone — and reset the fused-Adam state
                # IN PLACE (the captured kernels hold those pointers), so the
                # level starts from the same state a fresh per-level eager
                # optimizer would.
                bufs = cg['params'][cg_context]
                # no_grad: the buffers are leaves requiring grad (optimizer
                # params); an autograd-tracked in-place copy_ on a leaf is
                # illegal, and none is needed here (level start, no live graph).
                with torch.no_grad():
                    for n in _CG_ALL_NAMES:
                        bufs[n].copy_(getattr(self, n))
                _cg_reset_opt_state(opt_cg)
                optimizer = opt_cg

                shape = bufs['shape']
                exp = bufs['exp']
                eyes = bufs['eyes']
                eyelids = bufs['eyelids']
                jaw = bufs['jaw']
                tex = bufs['tex']
                sh = bufs['sh']
                t = bufs['t']
                R = bufs['R']
                fl = bufs['focal_length']
                pp = bufs['principal_point']

                # Static per-size buffers: the graphs bake their pointers in.
                # The flipped frame image + the fragment buffers the
                # rasterizer writes into by copy_ (see
                # TrackerRasterizer.attach_frag_bufs), so NR-graph replays
                # read the same storage the R-graph replays write.
                img_buf, frag_bufs = _cg_level_bufs(cg, img.shape[2], img.shape[3], self.device)
                img_buf.copy_(torch.flip(img, [2, 3]))
                self.diff_renderer.rasterizer.attach_frag_bufs(frag_bufs)
                flipped = img_buf
            else:
                # Optimizer per step. fused=True: single CUDA kernel for the ~10
                # tiny params, and it avoids the foreach path's 2 x N `step.item()`
                # GPU->CPU syncs per step (measured 26k syncs/run).
                optimizer = torch.optim.Adam(params_func(), fused=True)
                params = optimizer.param_groups

                shape = self.get_param('shape', params)
                exp = self.get_param('exp', params)
                eyes = self.get_param('eyes', params)
                eyelids = self.get_param('eyelids', params)
                jaw = self.get_param('jaw', params)
                tex = self.get_param('tex', params)
                sh = self.get_param('sh', params)
                t = self.get_param('t', params)
                R = self.get_param('R', params)
                fl = self.get_param('focal_length', params)
                pp = self.get_param('principal_point', params)
                flipped = torch.flip(img, [2, 3])

            scale = image_size[0] / h
            self.diff_renderer.set_size(size)
            self.debug_renderer.rasterizer.raster_settings.image_size = size

            image_lmks68 = landmarks * scale
            image_lmksMP = landmarks_dense * scale
            left_iris = batch['left_iris'] * scale
            right_iris = batch['right_iris'] * scale
            mask_left_iris = batch['mask_left_iris'] * scale
            mask_right_iris = batch['mask_right_iris'] * scale

            # Targets depend on the level size. The per-level LandmarksLoss
            # instance is CACHED across frames: dynamo compiles a fresh graph
            # (forward + AOT backward) for every new instance (~1.3 s per
            # level per call, measured), so the instance and its tensor
            # attributes must stay stable and per-frame values are copied in
            # place (update_targets).
            landmark_loss = self._landmark_loss_cache.get(k)
            if landmark_loss is None:
                landmark_loss = util.LandmarksLoss(
                    image_size=image_size,
                    config=self.config,
                    image_lmksMP=image_lmksMP,
                    image_lmks68=image_lmks68,
                    left_iris=left_iris,
                    right_iris=right_iris,
                    lmk_dense_mask=lmk_dense_mask,
                    lmk_mask=lmk_mask,
                    mask_left_iris=mask_left_iris,
                    mask_right_iris=mask_right_iris
                )
                self._landmark_loss_cache[k] = landmark_loss
            else:
                landmark_loss.update_targets(
                    image_lmksMP, image_lmks68, left_iris, right_iris,
                    lmk_dense_mask, lmk_mask, mask_left_iris, mask_right_iris
                )
            regularization_loss = self._get_regularization_loss()

            self.diff_renderer.rasterizer.reset()

            best_loss = np.inf
            # Build the camera once per level instead of per iter. p3d stores
            # T / focal_length / principal_point as storage-sharing views over
            # the tensors we pass in, so Adam's in-place steps on t/fl/pp are
            # visible to the camera every iter without rebuilding it. R is the
            # one tensor whose identity changes each step (rotation_6d_to_matrix
            # allocates fresh), so only R is reassigned per iter.
            size_list = image_size.tolist()
            if cg is not None:
                # CG mode only: detach every tensor input. p3d's ctor runs
                # convert_to_tensors_and_broadcast, whose expand() wraps
                # EVERY input in an autograd node (even a no-op expand
                # creates an ExpandBackward), and rotation_6d_to_matrix
                # allocates fresh non-leaves over R — so the camera would
                # store legacy-stream graphs over the param buffers. Those
                # outlive the eager warmup (self.cameras is pinned by
                # cg['trackers'][id(self)]), keep the leaves' legacy
                # AccumulateGrad nodes alive across the capture boundary,
                # and the captured backward then reuses them: the engine
                # makes the legacy stream wait on a capture-stream event
                # (autograd InputBuffer::add) -> RuntimeError. The camera
                # is a pure data holder on the CG path (the renderer takes
                # ndc_matrices, landmark_loss takes M, the rasterizer never
                # reads it), and detach keeps the storage shared so Adam's
                # in-place steps on t/fl/pp stay visible to the camera.
                self.cameras = PerspectiveCameras(
                    device=self.device,
                    principal_point=pp.detach(),
                    focal_length=fl.detach(),
                    R=rotation_6d_to_matrix(R).detach(), T=t.detach(),
                    image_size=(size_list,)
                )
            else:
                self.cameras = PerspectiveCameras(
                    device=self.device,
                    principal_point=pp,
                    focal_length=fl,
                    R=rotation_6d_to_matrix(R), T=t,
                    image_size=(size_list,)
                )
            # The pyramid hands image_size as a numpy array (np.array([h, w])
            # scaled per level); dynamo cannot consume numpy as a compiled
            # input, so convert once per level — the same torch.tensor(tuple)
            # conversion p3d's get_ndc_to_screen_transform did internally.
            # Graph mode: the captured camera_matrices bakes this tensor's
            # data_ptr; a per-level tensor is unbound at level end, its block
            # is reused, and a cross-level replay (L0/L3 share a gkey at
            # equal size) projects the lmk terms with a stale image size
            # (probe55: baked pointer read [162.76, 209.25] instead of
            # [512, 512] at L3 — M wrong in exactly the image-size-dependent
            # columns, all other terms exact). Cache one tensor per size for
            # the process lifetime: same value, stable pointer.
            if cg is not None:
                _isize_key = tuple(size_list)
                image_size_t = cg['isize'].get(_isize_key)
                if image_size_t is None:
                    image_size_t = torch.tensor(size_list, device=self.device)
                    cg['isize'][_isize_key] = image_size_t
            else:
                image_size_t = torch.tensor(size_list, device=self.device)
            # progbar = tqdm(range(iters), total=iters, desc=f'Color level {k} [frame {str(self.frame).zfill(4)}]', leave=True)
            if cg is not None and iters > _CG_WARM:
                # CUDA-graph schedule: _CG_WARM eager iters (p=0 keeps the
                # rasterizer refresh, the p=0 log and the tensorboard
                # scalars), then capture the non-refresh body at the first
                # non-refresh p and the refresh body at the first refresh p,
                # replaying every later iter. A capture run RECORDS without
                # executing, so each capture is immediately followed by a
                # replay that executes its iter: total executed iters ==
                # iters, refresh exactly at p % raster_update == 0 — the
                # eager schedule.
                gkey = (cg_context, img.shape[2], img.shape[3], k > 0 or self.is_initializing)
                dense = gkey[3]
                writer_scalars = None
                all_loss = None
                losses = None
                for p in range(iters):
                    if p % self.config.raster_update == 0:
                        self.diff_renderer.rasterizer.reset()
                    is_refresh = p % self.config.raster_update == 0
                    if p < _CG_WARM:
                        all_loss, losses = self._cg_body(
                            optimizer, k, shape, exp, eyes, eyelids, jaw, tex,
                            sh, t, R, fl, pp, image_size_t, flipped, dense,
                            square, aspect_ratio, pho_weight_func,
                            landmark_loss, regularization_loss)
                        out = all_loss
                        # if p % iters == 0:
                        #     logs.append(f"Color loss for level {k} [frame {str(self.frame).zfill(4)}] =" + reduce(lambda a, b: a + f' {b}={round(losses[b].item(), 4)}', [""] + list(losses.keys())))
                        #     writer_scalars = {key: val.item() for key, val in losses.items()}
                    else:
                        gkind = 'r' if is_refresh else 'nr'
                        entry = cg['graphs'].get((id(self), gkey, gkind))
                        if entry is None:
                            # INVARIANT (P3 probe): the warmup iters' loss
                            # tensors (and their autograd graphs) must not
                            # stay alive across the capture boundary (legacy-
                            # stream dependency error) — drop them first.
                            # `out` is an alias of the last warmup loss.
                            del all_loss, losses
                            out = None
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=cg['pool']):
                                all_loss, losses = self._cg_body(
                                    optimizer, k, shape, exp, eyes, eyelids,
                                    jaw, tex, sh, t, R, fl, pp, image_size_t,
                                    flipped, dense, square, aspect_ratio,
                                    pho_weight_func, landmark_loss,
                                    regularization_loss)
                            out = all_loss
                            # Drop the captured losses dict (pins pool temps);
                            # keep it defined for the second (R) capture's del.
                            losses = None
                            cg['graphs'][(id(self), gkey, gkind)] = (g, out)
                            # The capture only recorded — replay executes this iter.
                            g.replay()
                        else:
                            g, out = entry
                            g.replay()
                    self.global_step += 1

                # Level-end snapshot — EXACTLY the eager loop's semantics
                # (the eager branch's per-iter best-loss check is commented
                # out; it exports the final iter's post-step state via the
                # self.update at the end of every level). Snapshots here
                # instead of at best-loss checkpoints would export a
                # different iteration's params, and every downstream fit —
                # which seeds from self.* — would follow a different
                # trajectory (probe53: per-iter dynamics bit-identical,
                # exports diverged because the snapshot points differed).
                # No per-iter .item() syncs on the CG loop.
                self.update(optimizer.param_groups)

                if self.writer is not None and writer_scalars is not None:
                    # Tensorboard only (never exported): the graph body returns
                    # only all_loss, so per-key scalars come from the p=0 eager
                    # warmup (documented staleness).
                    for key, val in writer_scalars.items():
                        self.writer.add_scalar(key, val, global_step=self.global_step)
            else:
                for p in range(iters):
                    if p % self.config.raster_update == 0:
                        self.diff_renderer.rasterizer.reset()
                    losses = {}
                    # Per-iter camera math as one compiled region (util.
                    # camera_matrices): replaces the p3d Transform3d chain
                    # (~8 torch.eye + ~60 small kernels/iter, all on the
                    # differentiable path). Rmat keeps the hoisted camera object
                    # current for the p3d rasterization refresh every 8 iters.
                    # return order: (M, E, Kp, R, Rinv)
                    M, E, Kp, Rmat, Rinv = self._camera_matrices(R, t, fl, pp, image_size_t)
                    self.cameras.R = Rmat
                    vertices, lmk68, lmkMP = self.flame(
                        cameras=Rinv,
                        shape_params=shape,
                        expression_params=exp,
                        eye_pose_params=eyes,
                        jaw_pose_params=jaw,
                        eyelid_params=eyelids
                    )
                    losses.update(landmark_loss(vertices, lmk68, lmkMP, self.cameras, M=M))
                    losses.update(regularization_loss(shape, exp, tex, eyes, jaw, eyelids, pp))

                    # Dense term (look at the config pyr_levels)
                    if k > 0 or self.is_initializing:
                        albedos = self.flametex(tex)
                        ops = self.diff_renderer(vertices, albedos, sh, self.cameras, ndc_matrices=(E, Kp))

                        # Photometric dense term
                        grid = ops['position_images'].permute(0, 2, 3, 1)[:, :, :, :2]
                        if square:
                            sampled_image = F.grid_sample(flipped, grid, align_corners=False)
                        else:
                            sampled_image = F.grid_sample(flipped, grid * aspect_ratio, align_corners=False)

                        losses['loss/pho'] = util.pixel_loss(ops['images'], sampled_image, self.parse_mask(ops, batch)) * pho_weight_func(k)

                    all_loss = self.reduce_loss(losses)
                    optimizer.zero_grad()
                    all_loss.backward()
                    optimizer.step()

                    self.global_step += 1

                    # if p == iters - 1:
                    #     logs.append(f"Color loss for level {k} [frame {str(self.frame).zfill(4)}] =" + reduce(lambda a, b: a + f' {b}={round(losses[b].item(), 4)}', [""] + list(losses.keys())))

                    # loss_color = all_loss.item()

                    # if loss_color < best_loss:
                    #     best_loss = loss_color
                    #     self.update(optimizer.param_groups)
                    # Throttle the description refresh (string build + tqdm write)
                    # to every 10th iter and the last one.
                    # if p % 10 == 0 or p == iters - 1:
                    #     progbar.set_description(f'Loss for color {loss_color:.4f}/{best_loss:.4f}')
                self.update(optimizer.param_groups)

                if self.writer is not None:
                    for key, val in losses.items():
                        self.writer.add_scalar(key, val.item(), global_step=self.global_step)

        for log in logs: logger.info(log)

    @torch.no_grad()
    def checkpoint(self, batch, visualizations=[[View.GROUND_TRUTH, View.LANDMARKS, View.HEATMAP], [View.COLOR_OVERLAY, View.SHAPE_OVERLAY, View.SHAPE]], frame_dst='/video', save_ckpt=True, save_vis=True):
        batch = self.to_cuda(batch)
        frame_id = str(self.frame).zfill(5)

        # Visualization artifacts only exist with --intermediates-root; the
        # GPU work for them is skipped entirely otherwise.
        if save_vis and self.intermediates_root:
            images, landmarks_dense, _, _, _ = self.parse_batch(batch)

            input_image = util.to_image(batch['image'].clone()[0].cpu().numpy())

            savefolder = os.path.join(self.intermediates_root, self.actor_name) + frame_dst
            Path(savefolder).mkdir(parents=True, exist_ok=True)

            self.cameras = PerspectiveCameras(
                device=self.device,
                principal_point=self.principal_point,
                focal_length=self.focal_length,
                R=rotation_6d_to_matrix(self.R), T=self.t,
                image_size=self.image_size)

            self.diff_renderer.rasterizer.reset()
            self.set_image_size()

            vertices, lmk68, lmkMP = self.flame(
                cameras=torch.inverse(self.cameras.R),
                shape_params=self.shape,
                expression_params=self.exp,
                eye_pose_params=self.eyes,
                jaw_pose_params=self.jaw,
                eyelid_params=self.eyelids
            )

            lmk68 = self.cameras.transform_points_screen(lmk68, image_size=self.image_size)
            lmkMP = self.cameras.transform_points_screen(lmkMP, image_size=self.image_size)

            albedos = self.flametex(self.tex)
            albedos = F.interpolate(albedos, self.get_image_size(), mode='bilinear')
            ops = self.diff_renderer(vertices, albedos, self.sh, cameras=self.cameras)
            mask = (self.parse_mask(ops, batch, visualization=True) > 0).float()
            predicted_images = (ops['images'] * mask + (images * (1.0 - mask)))[0]
            shape_mask = ((ops['alpha_images'] * ops['mask_images_mesh']) > 0.).int()[0]

            final_views = []

            for views in visualizations:
                row = []
                for view in views:
                    if view == View.COLOR_OVERLAY:
                        row.append(predicted_images.cpu().numpy())
                    if view == View.GROUND_TRUTH:
                        row.append(images[0].cpu().numpy())
                    if view == View.SHAPE:
                        shape = self.render_shape(vertices, white=False)[0].cpu().numpy()
                        row.append(shape)
                    if view == View.LANDMARKS:
                        gt_lmks = images.clone()
                        gt_lmks = util.tensor_vis_landmarks(gt_lmks, landmarks_dense, color='g')
                        gt_lmks = util.tensor_vis_landmarks(gt_lmks, torch.cat([lmkMP, lmk68[:, :17, :]], dim=1), color='r')
                        row.append(gt_lmks[0].cpu().numpy())
                    if view == View.SHAPE_OVERLAY:
                        shape = self.render_shape(vertices, white=False)[0] * shape_mask
                        blend = images[0] * (1 - shape_mask) + images[0] * shape_mask * 0.3 + shape * 0.7 * shape_mask
                        row.append(blend.cpu().numpy())
                    if view == View.HEATMAP:
                        t = images[0].cpu()
                        f = predicted_images.cpu()
                        l2 = torch.pow(torch.abs(f - t), 2)
                        heatmap = self.get_heatmap(l2[None])
                        row.append(heatmap)
                final_views.append(row)

            # VIDEO
            final_views = util.merge_views(final_views)

            cv2.imwrite('{}/{}.jpg'.format(savefolder, frame_id), final_views)
            cv2.imwrite('{}/{}.png'.format(self.input_folder, frame_id), input_image)

        if not save_ckpt:
            return

        # CHECKPOINT (original always exported the mesh ply; keep that)
        self.save_checkpoint(frame_id, save_mesh=True)

        if save_vis and self.intermediates_root:
            # DEPTH
            depth_view = self.diff_renderer.render_depth(vertices, cameras=self.cameras, faces=torch.cat([util.get_flame_extra_faces(), self.diff_renderer.faces], dim=1))
            depth = depth_view[0].permute(1, 2, 0)[..., 2:].cpu().numpy() * 1000.0
            cv2.imwrite('{}/{}.png'.format(self.depth_folder, frame_id), depth.astype(np.uint16))

    def optimize_frame(self, batch):
        batch = self.to_cuda(batch)
        images = self.parse_batch(batch)[0]
        h, w = images.shape[2:4]
        pyramid_size = np.array([h, w])
        pyramid = util.get_gaussian_pyramid([(pyramid_size * size, util.round_up_to_odd(steps)) for size, steps in self.pyr_levels], images, self.kernel_size, self.sigma)
        self.optimize_color(batch, pyramid, self.clone_params_tracking, lambda k: self.config.w_pho, cg_context='tracking')
        self.checkpoint(batch, visualizations=[[View.GROUND_TRUTH, View.COLOR_OVERLAY, View.LANDMARKS, View.SHAPE]], save_vis=False)

    def optimize_video(self):
        self.is_initializing = False
        for i in tqdm(range(self.frame, len(self.dataset))):
            batch = self.to_cuda(self.dataset[i], unsqueeze=True)
            if type(batch) is torch.Tensor:
                continue
            self.optimize_frame(batch)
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

        batch['left_iris'] = left_iris
        batch['right_iris'] = right_iris
        batch['mask_left_iris'] = mask_left_iris
        batch['mask_right_iris'] = mask_right_iris

        return images, landmarks, landmarks_dense[:, mediapipe_idx, :2], lmk_dense_mask[:, mediapipe_idx, :], lmk_mask

    def prepare_data(self):
        identity = getattr(self.config, 'mica_shape', None)
        if identity is None:
            logger.error('[Tracker] MICA identity is missing (config.mica_shape); run via '
                         'tracker-gen-dataset.py with --mica-dir.')
            exit(1)
        identity = np.asarray(identity, dtype=np.float32)
        self.dataset = GeneratorDataset(self.config.actor, identity, self.config).run()

    def initialize_tracking(self):
        self.is_initializing = True
        keyframes = self.config.keyframes
        if len(keyframes) == 0:
            logger.error('[ERROR] Keyframes are empty!')
            exit(0)
        keyframes.insert(0, keyframes[0])
        for i, j in enumerate(keyframes):
            batch = self.to_cuda(self.dataset[j], unsqueeze=True)
            images = self.parse_batch(batch)[0]
            h, w = images.shape[2:4]
            pyramid_size = np.array([h, w])
            pyramid = util.get_gaussian_pyramid([(pyramid_size * size, util.round_up_to_odd(steps * 2)) for size, steps in self.pyr_levels], images, self.kernel_size, self.sigma)
            params = self.clone_params_initialization
            cg_ctx = 'init'
            if i == 0:
                params = self.clone_params_color
                cg_ctx = 'color'
                self.optimize_camera(batch)
                if self.intermediates_root:
                    for k, level in enumerate(pyramid):
                        self.save_tensor(level[0], f"{self.pyramid_folder}/{k}.png")
            self.optimize_color(batch, pyramid, params, lambda k: self.config.w_pho, cg_context=cg_ctx)
            self.checkpoint(batch, visualizations=[[View.GROUND_TRUTH, View.COLOR_OVERLAY, View.LANDMARKS, View.SHAPE]], frame_dst='/initialization')
            self.frame += 1

        if self.export_canonical:
            self.save_canonical()

    def run(self):
        self.prepare_data()
        self.initialize_tracking()
        # The video phase re-optimizes every frame from 0. Start from an
        # empty prediction store: the tar holds exactly the video-phase fits
        # (one dir per dataset frame, identity mapping). The init-phase
        # checkpoints (ids 0, 1, 2) overwrite 0..min(2, N-1) in place; for
        # N <= 2 the leftover init fit (id 2 = fit of dataset frame 1) would
        # otherwise mislabel a frame the dataset does not have.
        self.frame = 0
        self.pred_frames = {}
        self.optimize_video()
        self.save_predictions_tar()


if __name__ == '__main__':
    seed()
    config = parse_args()
    ff = Tracker(config, device='cuda:0', share_models=False, save_canonical=True)
    ff.run()
    ff.close()
