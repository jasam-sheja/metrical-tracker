"""prediction_io: tar layout, bl2(lz4hc,9)/pt encoding, bit-exact roundtrip."""

import tarfile

import blosc2
import numpy as np
import torch

from datasets import prediction_io


def _make_frame(fid):
    rng = np.random.default_rng(fid)
    return {
        'exp': rng.random((1, 100)).astype(np.float32),
        'shape': rng.random((1, 300)).astype(np.float32),
        'tex': rng.random((1, 140)).astype(np.float32),
        'sh': rng.random((1, 9, 3)).astype(np.float32),
        'eyes': rng.random((1, 12)).astype(np.float32),
        'eyelids': rng.random((1, 2)).astype(np.float32),
        'jaw': rng.random((1, 6)).astype(np.float32),
        'camera_R': rng.random((1, 6)).astype(np.float32),
        'camera_t': rng.random((1, 3)).astype(np.float32),
        'camera_fl': np.full((1, 1), 5.0, dtype=np.float32),
        'camera_pp': rng.random((1, 2)).astype(np.float32),
        'opencv_R': rng.random((1, 3, 3)).astype(np.float32),
        'opencv_t': rng.random((1, 3)).astype(np.float32),
        'opencv_K': rng.random((1, 3, 3)).astype(np.float32),
        'img_size': np.array([512, 512], dtype=np.float32),
        'global_step': 1234 + fid,
    }


def test_roundtrip_bitexact(tmp_path):
    frames = {f'{i:05d}': _make_frame(i) for i in range(3)}
    p = tmp_path / 'x.tar'
    prediction_io.write_frames_tar(frames, str(p))
    back = prediction_io.read_frames_tar(str(p))
    assert set(back) == set(frames)
    for fid, f in frames.items():
        for k in prediction_io.BL2_KEYS:
            assert np.array_equal(back[fid][k], f[k]), f'{fid}/{k}'
        for k in prediction_io.PT_KEYS:
            assert torch.equal(back[fid][k], torch.from_numpy(f[k])), f'{fid}/{k}'
        assert back[fid]['global_step'] == f['global_step']
        assert back[fid]['img_size'].dtype == torch.float32


def test_entry_layout(tmp_path):
    p = tmp_path / 'x.tar'
    prediction_io.write_frames_tar({'00007': _make_frame(7)}, str(p))
    with tarfile.open(p) as t:
        names = sorted(m.name for m in t.getmembers() if m.isfile())
        dirs = sorted(m.name for m in t.getmembers() if m.isdir())
    assert dirs == ['00007']
    assert names == ['00007/' + n for n in sorted([
        'exp.bl2', 'shape.bl2', 'tex.bl2', 'sh.bl2',
        'eyes.pt', 'eyelids.pt', 'jaw.pt',
        'camera_R.pt', 'camera_t.pt', 'camera_fl.pt', 'camera_pp.pt',
        'opencv_R.pt', 'opencv_t.pt', 'opencv_K.pt',
        'img_size.pt', 'global_step.pt',
    ])]


def test_entry_modes_are_traversable(tmp_path):
    # Directory members must carry the execute bit (0o755): TarInfo's default
    # mode is 0o644, which GNU tar honors — extracted frame dirs then cannot
    # be entered or read (ls shows '?????????', open() -> EACCES).
    p = tmp_path / 'x.tar'
    prediction_io.write_frames_tar({'00007': _make_frame(7)}, str(p))
    with tarfile.open(p) as t:
        for m in t.getmembers():
            if m.isdir():
                assert m.mode == 0o755, (m.name, oct(m.mode))
            else:
                assert m.mode == 0o644, (m.name, oct(m.mode))


def test_bl2_compression_settings(tmp_path):
    # the actual .bl2 members the writer produces must be lz4hc level 9 frames
    p = tmp_path / 'x.tar'
    prediction_io.write_frames_tar({'00000': _make_frame(0)}, str(p))
    with tarfile.open(p) as t:
        raw = t.extractfile('00000/exp.bl2').read()
    f = tmp_path / 'exp.bl2'
    f.write_bytes(raw)
    sc = blosc2.open(str(f))
    assert sc.cparams.codec is blosc2.Codec.LZ4HC
    assert sc.cparams.clevel == 9


def test_rewrite_overwrites_atomically(tmp_path):
    p = tmp_path / 'x.tar'
    prediction_io.write_frames_tar({'00000': _make_frame(0)}, str(p))
    prediction_io.write_frames_tar({'00000': _make_frame(1), '00001': _make_frame(2)}, str(p))
    back = prediction_io.read_frames_tar(str(p))
    assert set(back) == {'00000', '00001'}
    assert np.array_equal(back['00000']['exp'], _make_frame(1)['exp'])
    assert not (tmp_path / 'x.tar.tmp').exists()


def test_nested_tar_path_creates_parent_dirs(tmp_path):
    # Nested --video-dir layouts (e.g. crop-v3/<actor>/video.mp4) make the
    # actor_name — and thus the tar path — contain a subdirectory that does
    # not exist under the output dir yet; the writer must create it.
    p = tmp_path / 'actor1' / 'video-a_scene20.tar'
    prediction_io.write_frames_tar({'00000': _make_frame(0)}, str(p))
    back = prediction_io.read_frames_tar(str(p))
    assert set(back) == {'00000'}
    assert not (tmp_path / 'actor1' / 'video-a_scene20.tar.tmp').exists()
