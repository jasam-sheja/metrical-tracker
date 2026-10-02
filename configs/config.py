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

import argparse
from pathlib import Path

from yacs.config import CfgNode as CN

cfg = CN()

cfg.flame_geom_path = 'data/FLAME2020/generic_model.pkl'
cfg.flame_template_path = 'data/uv_template.obj'
cfg.flame_lmk_path = 'data/landmark_embedding.npy'
cfg.tex_space_path = 'data/FLAME2020/FLAME_texture.npz'

cfg.num_shape_params = 300
cfg.num_exp_params = 100
cfg.tex_params = 140
cfg.actor = ''
cfg.config_name = ''
cfg.kernel_size = 7
cfg.sigma = 9.0
cfg.keyframes = [0]
cfg.fps = 25
cfg.begin_frames = 0
cfg.end_frames = 0
cfg.image_size = [512, 512]  # height, width
cfg.rotation_lr = 0.2
cfg.translation_lr = 0.003
cfg.raster_update = 8
cfg.pyr_levels = [[1.0, 160], [0.25, 40], [0.5, 40], [1.0, 70]]  # Gaussian pyramid levels (scaling, iters per level) first level is only the sparse term!
cfg.optimize_shape = False
cfg.optimize_jaw = False
# Deprecated: the tracker no longer crops or resizes — the input video must
# already be cropped and resized to image_size. If this is True the run
# aborts with an explanatory error.
cfg.crop_image = False
cfg.save_folder = './output/'

# Performance / output options (defaults preserve the original behavior)
cfg.uv_mask_size = 2048  # resolution of the UV eye mask (2048 = original numerics, 512 = faster)
cfg.camera_viz = True  # save per-100-step visualizations during camera optimization
cfg.tb_log = False  # log per-frame losses to tensorboard
cfg.save_canonical = False  # export canonical.obj during initialization
# Where intermediate artifacts (input PNGs, camera/initialization viz JPGs,
# pyramid PNGs, depth PNGs, mesh PLYs, canonical.obj) are written. Empty =
# none are written; the output dir then holds only the per-video .tar
# predictions and the train log.
cfg.intermediates_root = ''

# REQUIRED. Precomputed MediaPipe dense landmarks (blosc2 .bl2 from
# TalkVid/scripts/mediapipe-facelandmarks.py: (T, B, 478, 3) normalized to
# the video frame). The tracker no longer runs MediaPipe: an empty path
# aborts dataset generation with exit(1).
cfg.lmk_mp_bl2 = ''

# REQUIRED. Precomputed 68-pt face landmarks (blosc2 .bl2, the landmark_3d_68
# output of TalkVid/scripts/insightface-numpy-facelandmarks.py: (T, B, 68, 3),
# x, y in image pixel coordinates, z a relative depth — only x, y are used).
# The tracker no longer runs a face detector: an empty path aborts dataset
# generation with exit(1).
cfg.lmk68_bl2 = ''

# Weights (landmark supervision: MediaPipe 105-pt set plus the 68-pt
# (insightface) terms, restored 2026-09 after the with/without A/B)
cfg.w_pho = 350
cfg.w_lmks = 7000
cfg.w_lmks_68 = 1000
cfg.w_lmks_lid = 1000
cfg.w_lmks_mouth = 15000
cfg.w_lmks_iris = 1000
cfg.w_lmks_oval = 2000

cfg.w_exp = 0.02
cfg.w_shape = 0.3
cfg.w_tex = 0.04
cfg.w_jaw = 0.05


def get_cfg_defaults():
    return cfg.clone()


def update_cfg(cfg, cfg_file):
    cfg.merge_from_file(cfg_file)
    return cfg.clone()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, help='Configuration file', required=True)

    args = parser.parse_args()
    print(args, end='\n\n')

    cfg = get_cfg_defaults()
    if args.cfg is not None:
        cfg_file = args.cfg
        cfg = update_cfg(cfg, args.cfg)
        cfg.cfg_file = cfg_file

    cfg.config_name = Path(args.cfg).stem

    return cfg


def parse_cfg(cfg_file):
    cfg = get_cfg_defaults()
    cfg = update_cfg(cfg, cfg_file)
    cfg.cfg_file = cfg_file

    cfg.config_name = Path(cfg_file).stem

    return cfg
