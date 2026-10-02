# -*- coding: utf-8 -*-
"""Per-video prediction archive (.tar).

One tar per video, one directory per tracked frame (the tracker's frame-id
counter, zero-padded). Per frame:

    NNNNN/exp.bl2  shape.bl2  tex.bl2  sh.bl2   blosc2 frames, lz4hc level 9
    NNNNN/eyes.pt  eyelids.pt  jaw.pt           raw tensors (torch.save)
    NNNNN/camera_R.pt camera_t.pt camera_fl.pt camera_pp.pt
    NNNNN/opencv_R.pt opencv_t.pt opencv_K.pt
    NNNNN/img_size.pt  global_step.pt           (global_step: 0-dim int64 tensor)

The frame_id is the directory name; there is no meta file. Frame dirs are
written with mode 0755 (files 0644) so GNU-tar extraction yields
traversable, readable directories.
"""
import io
import os
import tarfile

import blosc2
import numpy as np
import torch

BL2_KEYS = ('exp', 'shape', 'tex', 'sh')
PT_KEYS = ('eyes', 'eyelids', 'jaw',
           'camera_R', 'camera_t', 'camera_fl', 'camera_pp',
           'opencv_R', 'opencv_t', 'opencv_K',
           'img_size')

# blosc2 4.x pack_tensor takes compression settings under cparams; the key is
# 'codec' (NOT 'cname' — unknown keys are silently ignored and the frame
# falls back to the ZSTD/5 default). Returns raw cframe bytes.
_CPARAMS = {'codec': blosc2.Codec.LZ4HC, 'clevel': 9}


def encode_frame(frame):
    """frame: dict with BL2_KEYS/PT_KEYS as np.ndarray/tensor + 'global_step' int.

    Returns {entry_name: bytes} for the NNNNN/ directory of the tar.
    """
    out = {}
    for k in BL2_KEYS:
        out[f'{k}.bl2'] = blosc2.pack_tensor(frame[k], cparams=_CPARAMS)
    for k in PT_KEYS:
        t = frame[k] if isinstance(frame[k], torch.Tensor) else torch.from_numpy(frame[k])
        buf = io.BytesIO()
        torch.save(t, buf)
        out[f'{k}.pt'] = buf.getvalue()
    buf = io.BytesIO()
    torch.save(torch.tensor(frame['global_step'], dtype=torch.int64), buf)
    out['global_step.pt'] = buf.getvalue()
    return out


def _add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def write_frames_tar(frames, tar_path):
    """frames: {frame_id: frame-dict}. Atomic: writes <tar_path>.tmp then os.replace.

    The tar path mirrors the video's position under --video-dir (actor_name is
    the relative video path without suffix, e.g. '<actor>/<video_stem>' for
    nested layouts), so create the parent dir if it does not exist yet.
    """
    tmp = str(tar_path) + '.tmp'
    parent = os.path.dirname(tmp)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with tarfile.open(tmp, 'w') as tar:
        for fid in sorted(frames):
            # TarInfo() defaults to mode 0o644 — wrong for directories: a
            # directory without the execute bit cannot be traversed, so
            # extracted frame dirs come out unlistable/unreadable
            # (ls shows '?????????' and every open() fails with EACCES).
            dir_info = tarfile.TarInfo(f'{fid}/')
            dir_info.type = tarfile.DIRTYPE
            dir_info.mode = 0o755
            tar.addfile(dir_info)
            for name, data in encode_frame(frames[fid]).items():
                _add_bytes(tar, f'{fid}/{name}', data)
    os.replace(tmp, tar_path)


def read_frames_tar(tar_path):
    """Inverse of write_frames_tar: {frame_id: {key: ndarray/tensor/int}}."""
    out = {}
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if m.isdir():
                continue
            fid, name = m.name.split('/', 1)
            data = tar.extractfile(m).read()
            d = out.setdefault(fid, {})
            if name.endswith('.bl2'):
                d[name[:-4]] = np.asarray(blosc2.unpack_tensor(data))
            else:
                d[name[:-3]] = torch.load(io.BytesIO(data), weights_only=True)
    return out
