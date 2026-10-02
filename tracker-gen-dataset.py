"""
Generator for tracking dataset

Per video (one .mp4 in --video-dir) the predictions of all frames are saved
to a single tar archive <output-dir>/<video_stem>.tar. Each tracked frame is
one directory NNNNN/ (the tracker's frame-id counter, zero-padded) holding:

    exp.bl2  shape.bl2  tex.bl2  sh.bl2      blosc2 frames (lz4hc, level 9)
    eyes.pt  eyelids.pt  jaw.pt              raw tensors (torch.save)
    camera_R.pt camera_t.pt camera_fl.pt camera_pp.pt
    opencv_R.pt opencv_t.pt opencv_K.pt
    img_size.pt  global_step.pt              (global_step: 0-dim int64 tensor)

The frame id is the directory name; there is no meta file. Inputs: the MICA
identity plus both landmark sets are required precomputed dependencies —
the MediaPipe-478 dense landmarks from --lmk-mp and the 68-pt (insightface)
landmarks from --lmk-68 (the tracker never runs MediaPipe or a face
detector itself). Only the video frames are read from disk, and the video
must already be cropped and resized to config.image_size (no crop/resize is
applied).

Without --intermediates-root nothing else is written (the output dir holds
only the .tar and the per-video log). With it, the intermediate artifacts
(input PNGs, camera/initialization viz JPGs, pyramid PNGs, depth PNGs, mesh
PLYs, canonical.obj) are written under <intermediates-root>/<video_stem>/.
"""

import argparse
from copy import deepcopy
import gc
import os
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from configs.config import get_cfg_defaults, update_cfg

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video-dir", type=str, required=True, help="Path to the video directory"
    )
    parser.add_argument(
        "--mica-dir", type=str, required=True, help="Path to the MICA directory"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True, help="Path to the output directory"
    )
    parser.add_argument(
        "--intermediates-root",
        type=str,
        default="",
        help="Directory for intermediate artifacts (input PNGs, camera/"
        "initialization viz JPGs, pyramid PNGs, depth PNGs, mesh PLYs, "
        "canonical.obj) under <root>/<video_stem>/. Empty (default) = "
        "none are written.",
    )
    parser.add_argument(
        "--shape-scheme", choices=["first", "second", "mean"], default="first"
    )
    parser.add_argument("--cfg", type=str, default=None, help="Configuration file")
    parser.add_argument(
        "--compile-mode",
        choices=["fast", "eager"],
        default="fast",
        help="torch.compile hot-path mode. fast (default) compiles the "
        "LandmarksLoss/RegularizationLoss/FLAME/FLAMETex hot path with "
        "stable tensor-only graphs (~50x faster than the original, which "
        "recompiled the LandmarksLoss graph every optimizer step); eager "
        "runs that path without torch.compile (diagnostics only). "
        "pixel_loss stays compiled in both modes, matching the original.",
    )
    parser.add_argument(
        "--lmk-mp",
        type=str,
        required=True,
        help="REQUIRED. Precomputed MediaPipe dense landmarks (blosc2 .bl2, "
        "(T, B, 478, 3) normalized coordinates — output of TalkVid/scripts/"
        "mediapipe-facelandmarks.py). Coordinates are normalized to the "
        "frame of the video the .bl2 was computed on, so each --video-dir "
        "video must be that same video (for TalkVid: the crop-v3 video and "
        "the matching crop-v3-mediapipe/landmarks_xyz-tensor .bl2). A file "
        "applies to every video of this run; a directory is matched per "
        "video as <video_stem>.bl2 (landmarks_xyz-tensor layout). The tracker "
        "no longer runs MediaPipe, so this must be provided for every video.",
    )
    parser.add_argument(
        "--lmk-68",
        type=str,
        required=True,
        help="REQUIRED. Precomputed 68-pt face landmarks (blosc2 .bl2, "
        "(T, B, 68, 3) — the landmark_3d_68 output of TalkVid/scripts/"
        "insightface-numpy-facelandmarks.py, x, y in image pixel "
        "coordinates, z a relative depth that is ignored; only x, y are "
        "used, the same cast as the MediaPipe 3D landmarks). Frames without "
        "a face are zero-filled. Same file/directory resolution as "
        "--lmk-mp (directory: <video_stem>.bl2 under the landmark_3d_68 "
        "layout). The tracker no longer runs a face detector, so this must "
        "be provided for every video.",
    )

    args = parser.parse_args()
    print(args, end="\n\n")

    cfg = get_cfg_defaults()
    if args.cfg is not None:
        cfg_file = args.cfg
        cfg = update_cfg(cfg, args.cfg)
        cfg.cfg_file = cfg_file

    return args, cfg


def _collect_mica_files(mica_path):
    """Map actor name -> (mica file, kind).

    Supports both MICA's per-frame list (``identity-list.npy``) and a single
    shape vector (``identity.npy``). The list form wins when both exist.
    """
    mica_files = {}
    for m in Path(mica_path).rglob("*/identity.npy"):
        mica_files[m.parent.relative_to(mica_path).as_posix()] = (m, "single")
    for m in Path(mica_path).rglob("*/identity-list.npy"):
        mica_files[m.parent.relative_to(mica_path).as_posix()] = (m, "list")
    return mica_files


if __name__ == "__main__":
    args, config = parse_args()

    videos_path = args.video_dir
    mica_path = args.mica_dir
    output_path = Path(args.output_dir)

    videos = sorted(Path(videos_path).rglob("*.mp4"))
    mica_files = _collect_mica_files(mica_path)
    dataset = {
        v.relative_to(videos_path).with_suffix("").as_posix(): {"video": v}
        for v in videos
    }
    for name, (m, kind) in mica_files.items():
        if name in dataset:
            dataset[name]["mica"] = (m, kind)

    # Resolve --compile-mode into the METRICAL_COMPILE env var BEFORE importing
    # tracker/util: the torch.compile decorators are applied at import time, so
    # the mode must be fixed before that happens.
    os.environ["METRICAL_COMPILE"] = "0" if args.compile_mode == "eager" else "1"
    from tracker import Tracker, seed  # noqa: E402  (import deferred on purpose)

    seed(rank=42)
    output_path.mkdir(parents=True, exist_ok=True)

    # Both landmark sets are required dependencies (the tracker no longer
    # runs MediaPipe or a face detector). Resolve them for every video that
    # will actually run and fail before tracking starts: a file applies to
    # every video of this run; a directory is matched per video as
    # <video_stem>.bl2 (the TalkVid per-output layouts).
    def _resolve_bl2s(arg, flag, key, what, note):
        bl2_arg = Path(arg)
        if not bl2_arg.exists():
            logger.error(
                f"[ERROR] {flag} not found: {bl2_arg} ({what} are required; {note})"
            )
            exit(1)
        _n_missing = 0
        for name, data in dataset.items():
            if "mica" not in data:
                continue
            bl2 = bl2_arg if bl2_arg.is_file() else bl2_arg / f"{name}.bl2"
            if not bl2.is_file():
                # logger.error(
                #     f"[ERROR] {flag}: no {what} for {name}: {bl2} (required; {note})"
                # )
                # exit(1)
                _n_missing += 1
                continue
            data[key] = bl2
        if _n_missing > 0:
            logger.warning(
                f"[WARNING] {flag}: {_n_missing} videos missing {what} (skipped)"
            )
            if _n_missing == len(dataset):
                logger.error(
                    f"[ERROR] {flag}: no {what} for any video (required; {note})"
                )
                exit(1)

    _resolve_bl2s(
        args.lmk_mp,
        "--lmk-mp",
        "bl2_mp",
        "precomputed MediaPipe-478 landmarks",
        "the tracker no longer runs MediaPipe per frame",
    )
    _resolve_bl2s(
        args.lmk_68,
        "--lmk-68",
        "bl2_68",
        "precomputed 68-pt landmarks",
        "the tracker no longer runs a face detector per frame",
    )

    dataset = {
        k: v
        for k, v in dataset.items()
        if "mica" in v and "bl2_mp" in v and "bl2_68" in v
    }

    ff = Tracker(device="cuda:0", share_models=True, save_canonical=True)
    for i, (name, data) in enumerate(dataset.items()):
        try:
            output_file = output_path / f"{name}.tar"
            output_file.parents[0].mkdir(parents=True, exist_ok=True)
            output_file.touch(exist_ok=False)
        except FileExistsError:
            continue  # Skip videos that are already being processed (e.g. by another instance of this script)
        try:
            bl2_mp = data["bl2_mp"]
            bl2_68 = data["bl2_68"]
            # logger.info(f'Tracking {name}...[{i+1}/{len(dataset)}]')
            mica_file, mica_kind = data["mica"]
            mica_shape = np.load(mica_file)
            if mica_kind == "list":
                if args.shape_scheme == "first":
                    mica_shape = mica_shape[0]
                elif args.shape_scheme == "second":
                    mica_shape = mica_shape[1]
                elif args.shape_scheme == "mean":
                    mica_shape = mica_shape.mean(axis=0)

            cfg = deepcopy(config)
            cfg.actor = data["video"].as_posix()  # the video file itself; no tmp copy
            cfg.save_folder = output_path.as_posix() + "/"
            cfg.config_name = name
            cfg.intermediates_root = args.intermediates_root
            # yacs CfgNode rejects numpy arrays for new keys; pass a plain
            # float list (tracker.prepare_data converts back to a (300,) f32
            # numpy array).
            cfg.mica_shape = mica_shape.tolist()
            cfg.lmk_mp_bl2 = bl2_mp.resolve().as_posix()
            cfg.lmk68_bl2 = bl2_68.resolve().as_posix()
            ff.set_config(cfg)
            ff.run()
        except KeyboardInterrupt:
            logger.warning(f"[WARNING] {name} interrupted!")
            (output_path / f"{name}.tar.tmp").unlink(missing_ok=True)
            (output_path / f"{name}.tar").unlink(missing_ok=True)
            break
        except Exception as e:
            logger.opt(exception=True).error(f"[ERROR] {name} failed! {e}")
            (output_path / f"{name}.tar.tmp").unlink(missing_ok=True)
            (output_path / f"{name}.tar").unlink(missing_ok=True)
            raise
        finally:
            torch.cuda.empty_cache()
            print("unreachable objects", gc.collect())
    
    if ff is not None:
        ff.close()
    del ff
