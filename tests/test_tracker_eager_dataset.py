"""The standalone in-file VideoDataset (tracker_eager.py): on-demand video
decode, begin/end slicing, size validation. Mirrors test_dataset_io.py's
VideoDataset semantics for the config-free class.

Importing tracker_eager loads its one-shot CUDA constants (I/I6D/
nose_mask_mp), so these tests require a CUDA host (like the rest of the
suite's GPU smoke runs) but do no tracking.
"""

import cv2
import numpy as np
import pytest
import torch

from tracker_eager_2023 import VideoDataset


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
def dataset(video_path):
    rng = np.random.default_rng(0)
    return VideoDataset(
        video_path,
        torch.from_numpy(rng.random(300, dtype=np.float32)),
        torch.from_numpy(rng.random((5, 68, 2), dtype=np.float32) * 40),
        torch.from_numpy(rng.random((5, 478, 2), dtype=np.float32) * 40),
        image_size=(32, 48),
        begin_frames=1,
        end_frames=1,  # drop the last frame -> frames 1..3
    )


# ---------------------------------------------------------------------------
# VideoDataset
# ---------------------------------------------------------------------------


def test_frame_slicing(dataset):
    assert len(dataset) == 3
    assert dataset.indices == [1, 2, 3]
    dataset.close()


def test_default_slicing(video_path):
    ds = VideoDataset(
        video_path,
        torch.zeros(300),
        torch.zeros(5, 68, 2),
        torch.zeros(5, 478, 2),
        image_size=(32, 48),
    )
    assert ds.indices == [0, 1, 2, 3, 4]
    assert ds.num_frames == 5
    ds.close()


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
    dataset.close()


def test_video_dataset_size_mismatch_exits(video_path):
    with pytest.raises(SystemExit):
        VideoDataset(
            video_path,
            torch.zeros(300),
            torch.zeros(5, 68, 2),
            torch.zeros(5, 478, 2),
            image_size=(64, 64),
        )


def test_close_releases_decoder(video_path):
    ds = VideoDataset(
        video_path,
        torch.zeros(300),
        torch.zeros(5, 68, 2),
        torch.zeros(5, 478, 2),
        image_size=(32, 48),
    )
    cap = ds._cap
    assert cap is not None
    ds.close()
    assert ds._cap is None
    ds.close()  # idempotent
