from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset


class VideoDataset(Dataset):
    """Frames of a video that is already cropped and resized to
    ``config.image_size``.

    All small inputs (MICA identity, 68-pt (insightface) and MediaPipe-478
    dense landmarks) are preloaded tensors; the video frames themselves are
    the only on-disk input and are decoded on demand (never cached). No
    crop/resize is applied anywhere in the tracker — the input to
    ``__getitem__`` is exactly the decoded frame.
    """

    def __init__(self, video_path, identity, lmks68, lmks_dense, config):
        self.config = config
        self.video_path = Path(video_path)
        self.identity = identity            # (300,) float tensor
        self.lmks = lmks68                  # (T, 68, 2) float tensor
        self.dense_lmks = lmks_dense        # (T, 478, 2) float tensor

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            logger.error(f'[VideoDataset] Cannot open video: {self.video_path}')
            exit(1)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.num_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ih, iw = self.config.image_size
        if (w, h) != (iw, ih):
            logger.error(f'[VideoDataset] Video is {w}x{h} but config.image_size is '
                         f'[{ih}, {iw}]; the tracker no longer crops/resizes — '
                         f'provide a pre-cropped/pre-resized video.')
            exit(1)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._last = -1

        # Same begin/end slicing semantics as the previous file-based dataset
        if config.end_frames == 0:
            self.indices = list(range(config.begin_frames, self.num_frames))
        else:
            self.indices = list(range(config.begin_frames, self.num_frames - config.end_frames))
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
            exit(1)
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
