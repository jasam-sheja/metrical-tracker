# -*- coding: utf-8 -*-

# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use this computer
# program from someone who is authorized to grant you that right.
# Any use of this computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2023 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# Contact: mica@tue.mpg.de

"""Precomputed face landmarks (blosc2 .bl2).

Two supported formats, one loader each:

1. MediaPipe-478 dense landmarks — the .bl2 files written by
   TalkVid/scripts/mediapipe-facelandmarks.py: a blosc2.pack_tensor of a
   (T, B, 478, 3) float32 tensor with NORMALIZED coordinates (x in [0, 1]
   of the frame width, y in [0, 1] of the frame height; 468 mesh + 10 iris
   points; frames without a face are zero-filled rows). "Frame" means the
   video the file was computed on — for TalkVid that is the crop-v3 video
   (already a 512x512 face crop), NOT the raw video. Consuming the file is
   a plain scale to the video's pixels: normalized (x, y) * (W, H); the
   all-zero (no-face) rows stay exactly zero.

2. InsightFace 68-pt landmarks — the ``landmark_3d_68`` .bl2 files written
   by TalkVid/scripts/insightface-numpy-facelandmarks.py: a
   blosc2.pack_tensor of a (T, B, 68, 3) float32 tensor with x, y in IMAGE
   PIXEL coordinates (z a relative depth, unused); frames without a face
   are zero-filled rows. Only the x, y are consumed, cast the same way as
   the MediaPipe 3D landmarks (first two coordinates).
"""

from pathlib import Path

import cv2
import numpy as np

NUM_DENSE_LMKS = 478
NUM_LMKS_68 = 68


def _unpack_tensor(bl2_path):
    import blosc2  # lazy: keep the import out of the hot path

    return blosc2.unpack_tensor(Path(bl2_path).read_bytes())


def _take_slot0(lmks, bl2_path, expected_tail):
    shape = tuple(lmks.shape)
    if len(shape) != 4 or shape[2:] != expected_tail:
        raise ValueError(f'{bl2_path}: expected (T, B, {expected_tail[0]}, {expected_tail[1]}) '
                         f'tensor, got {shape}')
    from loguru import logger
    if shape[1] > 1:
        logger.warning(f'{bl2_path}: num_faces={shape[1]}, using slot 0')
    return lmks[:, 0]


def load_precomputed_landmarks(bl2_path):
    """Load a MediaPipe .bl2 -> (T, 478, 3) f32 normalized, slot 0.

    Returns a contiguous numpy array (the file may have been packed from a
    torch or numpy tensor). Raises ValueError on shape mismatch; warns (and
    takes slot 0) when the file was produced with num_faces > 1.
    """
    return np.ascontiguousarray(_take_slot0(_unpack_tensor(bl2_path), bl2_path,
                                            (NUM_DENSE_LMKS, 3)))


def load_68pt_landmarks(bl2_path):
    """Load an InsightFace landmark_3d_68 .bl2 -> (T, 68, 2) f32 pixels, slot 0.

    The file is (T, B, 68, 3) with x, y in image pixel coordinates and z a
    relative depth; the depth is dropped, keeping the x, y (the same cast
    applied to the MediaPipe 3D landmarks). Raises ValueError on shape
    mismatch; warns (and takes slot 0) when the file has num_faces > 1.
    """
    return np.ascontiguousarray(_take_slot0(_unpack_tensor(bl2_path), bl2_path,
                                            (NUM_LMKS_68, 3))[:, :, :2])


def video_hw(path):
    """(W, H, num_frames) from the video header (no decode)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0:
        raise ValueError(f'{path}: bad video dimensions {w}x{h}')
    return w, h, n


def precomputed_to_pixels(lmks_frame, w, h):
    """(478, 3) normalized frame coords -> (478, 2) pixels of a w x h video.

    The tracker no longer crops or resizes, so this is a plain scale. The
    all-zero (no-face) rows stay exactly zero, which the downstream
    all-zero == invisible mask relies on.
    """
    lmks = np.asarray(lmks_frame, dtype=np.float32)
    return (lmks[:, :2] * np.array([w, h], dtype=np.float32)).astype(np.float32)
