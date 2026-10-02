"""In-memory dataset I/O: VideoDataset (on-demand video decode, no
crop/resize, begin/end slicing), the .bl2 precomputed-landmark loaders
(MediaPipe-478 normalized and insightface 68-pt pixel) and the generator's
fail-fast checks.

Both landmark sets are required .bl2 dependencies (the tracker no longer
runs MediaPipe or a face detector); the generator only validates them here,
and the full run is exercised by the e2e smoke runs.
"""

import blosc2
import cv2
import numpy as np
import pytest
import torch

from datasets import landmarks_io
from datasets.generate_dataset import GeneratorDataset
from datasets.image_dataset import VideoDataset


def _make_video(path, w=48, h=32, n=5, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n):
        writer.write(np.full((h, w, 3), i * 40, dtype=np.uint8))
    writer.release()


@pytest.fixture()
def video_path(tmp_path):
    p = tmp_path / "video.mp4"
    _make_video(p)
    return p


@pytest.fixture()
def actor_config(config):
    cfg = config.clone()
    cfg.image_size = [32, 48]
    cfg.begin_frames = 1
    cfg.end_frames = 1  # drop the last frame -> frames 1..3
    return cfg


@pytest.fixture()
def dataset(video_path, actor_config):
    rng = np.random.default_rng(0)
    return VideoDataset(
        video_path,
        torch.from_numpy(rng.random(300, dtype=np.float32)),
        torch.from_numpy(rng.random((5, 68, 2), dtype=np.float32) * 40),
        torch.from_numpy(rng.random((5, 478, 2), dtype=np.float32) * 40),
        actor_config,
    )


# ---------------------------------------------------------------------------
# VideoDataset
# ---------------------------------------------------------------------------


def test_frame_slicing(dataset):
    assert len(dataset) == 3
    assert dataset.indices == [1, 2, 3]


def test_getitem_decode_and_seek(dataset, video_path):
    # Non-sequential order (0, 2, 1) exercises the seek path after the
    # sequential first read.
    cap = cv2.VideoCapture(str(video_path))
    for i in (0, 2, 1):
        orig = dataset.indices[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, orig)
        ret, img = cap.read()
        assert ret
        ref = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        expected = torch.from_numpy(ref).permute(2, 0, 1).float() / 255.0
        item = dataset[i]
        assert item["image"].shape == (3, 32, 48)
        assert torch.equal(item["image"], expected)
    cap.release()
    dataset.close()


def test_payload_landmarks_and_shape(dataset):
    i = 1
    orig = dataset.indices[i]
    item = dataset[i]
    assert set(item.keys()) == {"image", "lmk", "dense_lmk", "shape"}
    assert torch.equal(item["lmk"], dataset.lmks[orig])
    assert torch.equal(item["dense_lmk"], dataset.dense_lmks[orig])
    assert torch.equal(item["shape"], dataset.identity)


def test_video_dataset_size_mismatch_exits(video_path, config):
    cfg = config.clone()
    cfg.image_size = [64, 64]
    with pytest.raises(SystemExit):
        VideoDataset(
            video_path,
            torch.zeros(300),
            torch.zeros(5, 68, 2),
            torch.zeros(5, 478, 2),
            cfg,
        )


# ---------------------------------------------------------------------------
# .bl2 precomputed landmarks
# ---------------------------------------------------------------------------


def test_precomputed_landmarks_load_and_shape(tmp_path):
    lmks = np.zeros((5, 1, 478, 3), dtype=np.float32)
    ok = tmp_path / "ok.bl2"
    ok.write_bytes(blosc2.pack_tensor(lmks))
    out = landmarks_io.load_precomputed_landmarks(ok)
    assert out.shape == (5, 478, 3)
    assert out.dtype == np.float32

    bad = np.zeros((5, 1, 478, 2), dtype=np.float32)
    badp = tmp_path / "bad.bl2"
    badp.write_bytes(blosc2.pack_tensor(bad))
    with pytest.raises(ValueError):
        landmarks_io.load_precomputed_landmarks(badp)


def test_precomputed_to_pixels():
    frame = np.zeros((478, 3), dtype=np.float32)
    frame[0] = [0.5, 0.25, 1.0]  # present face, one marked point
    out = landmarks_io.precomputed_to_pixels(frame, w=48, h=32)
    assert out.shape == (478, 2)
    assert out.dtype == np.float32
    assert np.allclose(out[0], [24.0, 8.0])
    assert not out[1:].any()

    # An all-zero (no-face) frame must stay exactly zero — the downstream
    # all-zero == invisible mask depends on it.
    zero = landmarks_io.precomputed_to_pixels(np.zeros((478, 3), dtype=np.float32), w=48, h=32)
    assert not zero.any()


def test_load_68pt_landmarks(tmp_path):
    # (T, B, 68, 3): x, y in pixels, z a relative depth that must be dropped;
    # slot 0 is used; the x, y cast matches the MediaPipe 3D-landmark cast.
    lmks = np.zeros((5, 1, 68, 3), dtype=np.float32)
    lmks[2, 0, 3, :] = [10.5, 20.25, 7.0]
    ok = tmp_path / "ok68.bl2"
    ok.write_bytes(blosc2.pack_tensor(lmks))
    out = landmarks_io.load_68pt_landmarks(ok)
    assert out.shape == (5, 68, 2)
    assert out.dtype == np.float32
    assert np.allclose(out[2, 3], [10.5, 20.25])
    assert not out[2, 4:].any()  # frame 2, points 4..67 still zero
    assert not out[0].any() and not out[4].any()  # no-face frames stay zero

    # Multi-face slot selection.
    multi = np.zeros((2, 2, 68, 3), dtype=np.float32)
    multi[0, 0, 0, :2] = [1.0, 2.0]
    multi[0, 1, 0, :2] = [9.0, 9.0]
    mp = tmp_path / "multi68.bl2"
    mp.write_bytes(blosc2.pack_tensor(multi))
    out = landmarks_io.load_68pt_landmarks(mp)
    assert np.allclose(out[0, 0], [1.0, 2.0])  # slot 0, not slot 1

    # Shape validation (a 478-pt file must be rejected).
    bad = tmp_path / "bad68.bl2"
    bad.write_bytes(blosc2.pack_tensor(np.zeros((5, 1, 478, 3), dtype=np.float32)))
    with pytest.raises(ValueError):
        landmarks_io.load_68pt_landmarks(bad)


# ---------------------------------------------------------------------------
# GeneratorDataset fail-fast checks (before any detector is constructed)
# ---------------------------------------------------------------------------


def test_generator_size_mismatch_fails_fast(video_path, config):
    cfg = config.clone()
    cfg.image_size = [64, 64]
    gen = GeneratorDataset(video_path, np.zeros(300, dtype=np.float32), cfg)
    with pytest.raises(SystemExit):
        gen.run()


def test_generator_rejects_deprecated_crop_image(video_path, config):
    cfg = config.clone()
    cfg.crop_image = True
    gen = GeneratorDataset(video_path, np.zeros(300, dtype=np.float32), cfg)
    with pytest.raises(SystemExit):
        gen.run()


def _pack_mp(tmp_path, n):
    bl2 = tmp_path / "mp.bl2"
    bl2.write_bytes(blosc2.pack_tensor(np.zeros((n, 1, 478, 3), dtype=np.float32)))
    return str(bl2)


def _pack_68(tmp_path, n):
    bl2 = tmp_path / "lmk68.bl2"
    bl2.write_bytes(blosc2.pack_tensor(np.zeros((n, 1, 68, 3), dtype=np.float32)))
    return str(bl2)


def test_generator_requires_precomputed_landmarks(video_path, config):
    # Precomputed MediaPipe .bl2 is a required dependency: an empty
    # lmk_mp_bl2 must abort before any landmarks are loaded.
    cfg = config.clone()
    cfg.image_size = [32, 48]
    cfg.lmk_mp_bl2 = ''
    gen = GeneratorDataset(video_path, np.zeros(300, dtype=np.float32), cfg)
    with pytest.raises(SystemExit):
        gen.run()


def test_generator_requires_68pt_landmarks(video_path, config, tmp_path):
    # Precomputed 68-pt .bl2 is a required dependency: an empty lmk68_bl2
    # must abort (the tracker no longer runs a face detector).
    cfg = config.clone()
    cfg.image_size = [32, 48]
    cfg.lmk_mp_bl2 = _pack_mp(tmp_path, 5)
    cfg.lmk68_bl2 = ''
    gen = GeneratorDataset(video_path, np.zeros(300, dtype=np.float32), cfg)
    with pytest.raises(SystemExit):
        gen.run()


def test_generator_bl2_frame_count_mismatch(video_path, config, tmp_path):
    cfg = config.clone()
    cfg.image_size = [32, 48]
    bl2 = tmp_path / "scene.bl2"
    # 3 frames for a 5-frame video
    bl2.write_bytes(blosc2.pack_tensor(np.zeros((3, 1, 478, 3), dtype=np.float32)))
    cfg.lmk_mp_bl2 = str(bl2)
    cfg.lmk68_bl2 = _pack_68(tmp_path, 5)
    gen = GeneratorDataset(video_path, np.zeros(300, dtype=np.float32), cfg)
    with pytest.raises(ValueError):
        gen.run()


def test_generator_68_bl2_frame_count_mismatch(video_path, config, tmp_path):
    cfg = config.clone()
    cfg.image_size = [32, 48]
    cfg.lmk_mp_bl2 = _pack_mp(tmp_path, 5)
    bl2 = tmp_path / "lmk68.bl2"
    # 3 frames for a 5-frame video
    bl2.write_bytes(blosc2.pack_tensor(np.zeros((3, 1, 68, 3), dtype=np.float32)))
    cfg.lmk68_bl2 = str(bl2)
    gen = GeneratorDataset(video_path, np.zeros(300, dtype=np.float32), cfg)
    with pytest.raises(ValueError):
        gen.run()
