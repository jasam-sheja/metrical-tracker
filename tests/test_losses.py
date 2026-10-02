"""LandmarksLoss (advanced vs naive) and RegularizationLoss consistency."""

import numpy as np
import pytest
import torch

torch.manual_seed(0)
np.random.seed(0)


def _make_inputs(B=1):
    # 3D points to be projected (B, N, 3)
    lmkMP = (torch.rand(B, 105, 3, device='cuda') - 0.5) * 0.2
    lmk68 = (torch.rand(B, 68, 3, device='cuda') - 0.5) * 0.2
    vertices = (torch.rand(B, 5023, 3, device='cuda') - 0.5) * 0.2

    # 2D image-space targets (B, N, 2) in pixel coordinates
    image_lmksMP = torch.rand(B, 105, 2, device='cuda') * 100
    image_lmksMP[:, 5:8] = 0  # some invisible points
    lmk_dense_mask = (image_lmksMP.sum(2, keepdim=True) != 0).float()

    image_lmks68 = torch.rand(B, 68, 2, device='cuda') * 100
    image_lmks68[:, 5:8] = 0  # some invisible points
    lmk_mask = image_lmks68.sum(2, keepdim=True) != 0
    return vertices, lmk68, lmkMP, image_lmksMP, lmk_dense_mask, image_lmks68, lmk_mask


@pytest.mark.parametrize("image_size", [(128, 128), (256, 256)])
def test_landmarks_loss_advanced_vs_naive(config, image_size):
    import util

    vertices, lmk68, lmkMP, image_lmksMP, lmk_dense_mask, image_lmks68, lmk_mask = _make_inputs()
    left_iris = image_lmksMP[:, 468 % 105:468 % 105 + 5]
    right_iris = image_lmksMP[:, 473 % 105:473 % 105 + 5]

    loss_mod = util.LandmarksLoss(
        image_size=image_size,
        config=config,
        image_lmksMP=image_lmksMP,
        image_lmks68=image_lmks68,
        left_iris=left_iris,
        right_iris=right_iris,
        lmk_dense_mask=lmk_dense_mask,
        lmk_mask=lmk_mask,
        mask_left_iris=lmk_dense_mask[:, 468 % 105:468 % 105 + 5],
        mask_right_iris=lmk_dense_mask[:, 473 % 105:473 % 105 + 5],
    )

    from pytorch3d.renderer import PerspectiveCameras
    # NDC-regime camera (in_ndc=True default): fl=1.0 maps the +-0.5 point
    # spread at z_view~0.5 onto the +-1 NDC range.
    cameras = PerspectiveCameras(
        device='cuda',
        focal_length=torch.tensor([[1.0]], device='cuda'),
        principal_point=torch.tensor([[0.0, 0.0]], device='cuda'),
        R=torch.eye(3, device='cuda')[None],
        T=torch.tensor([[0.0, 0.0, 0.5]], device='cuda'),
        image_size=torch.tensor([[image_size[0], image_size[1]]], device='cuda'),
    )

    # forward = eager projection (original p3d path) + compiled loss body
    advanced = loss_mod(vertices, lmk68, lmkMP, cameras)
    naive = loss_mod._impl_naive_forward(vertices, lmk68, lmkMP, cameras)

    assert set(advanced.keys()) == set(naive.keys())
    for k in advanced:
        a, n = advanced[k].item(), naive[k].item()
        assert abs(a - n) < max(1e-4, 1e-4 * abs(n)), f"{k}: advanced={a} naive={n}"


def test_regularization_loss_values(config):
    import util

    mica = torch.randn(1, 300, device='cuda')
    reg = util.RegularizationLoss(config=config, mica_shape=mica)

    shape = mica + 0.1
    exp = torch.randn(1, 100, device='cuda')
    tex = torch.randn(1, 140, device='cuda')
    eyes = torch.randn(1, 12, device='cuda')
    jaw = torch.randn(1, 6, device='cuda')
    eyelids = torch.tensor([[0.2, -0.1]], device='cuda')
    pp = torch.randn(1, 2, device='cuda')

    losses = reg(shape, exp, tex, eyes, jaw, eyelids, pp)

    # hand-computed reference
    right_eye, left_eye = eyes[:, :6], eyes[:, 6:]
    I6D = reg.I6D
    assert torch.allclose(losses['reg/exp'], torch.sum(exp ** 2) * config.w_exp, atol=1e-5)
    assert torch.allclose(losses['reg/sym'], torch.sum((right_eye - left_eye) ** 2) * 8.0, atol=1e-5)
    assert torch.allclose(losses['reg/jaw'], torch.sum((I6D - jaw) ** 2) * config.w_jaw, atol=1e-5)
    assert torch.allclose(losses['reg/eye_lids'], torch.sum((eyelids[:, 0] - eyelids[:, 1]) ** 2), atol=1e-5)
    assert torch.allclose(losses['reg/shape'], torch.sum((shape - mica) ** 2) * config.w_shape, atol=1e-5)
    assert torch.allclose(losses['reg/tex'], torch.sum(tex ** 2) * config.w_tex, atol=1e-5)
    assert torch.allclose(losses['reg/pp'], torch.sum(pp ** 2), atol=1e-5)
