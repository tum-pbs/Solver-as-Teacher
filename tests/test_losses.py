"""Per-channel loss weights, and FFT metrics computed in chunks."""

import contextlib

import pytest
import torch
import torch.nn.functional as F

from solver_teacher.evaluation import metrics as M
from solver_teacher.losses.channel_weights import parse_channel_weights
from solver_teacher.losses.composite import CompositeLoss
from solver_teacher.losses.mse import MSECorrectionLoss
from solver_teacher.losses.sobolev import SobolevLoss
from solver_teacher.trainer.config import SaTConfig


@pytest.fixture
def fields():
    g = torch.Generator().manual_seed(0)
    shape = (2, 4, 8, 8, 8)
    return torch.randn(shape, generator=g), torch.randn(shape, generator=g)


# Channel weights: a weighted run stays comparable to an unweighted one


def test_uniform_channel_weights_change_nothing(fields):
    pred, target = fields
    mse = MSECorrectionLoss()(pred=pred, target=target)["mse"]
    assert torch.allclose(mse, F.mse_loss(pred, target), atol=1e-6)
    uniform = MSECorrectionLoss(channel_weights=[1, 1, 1, 1])
    assert torch.allclose(uniform(pred=pred, target=target)["mse"], mse, atol=1e-6)
    sobolev = SobolevLoss(order=1)(pred=pred, target=target)["sobolev"]
    uniform = SobolevLoss(order=1, channel_weights=[1, 1, 1, 1])
    assert torch.allclose(
        uniform(pred=pred, target=target)["sobolev"], sobolev, atol=1e-6
    )


def test_zeroed_channel_removes_exactly_that_term(fields):
    """[1, 1, 1, 0] gives the loss without the fourth channel, not a mean over three."""
    _, target = fields
    base = fields[0].clone().requires_grad_(True)
    masked = fields[0].clone().requires_grad_(True)
    full = MSECorrectionLoss()(pred=base, target=target)["mse"]
    loss = MSECorrectionLoss(channel_weights=[1, 1, 1, 0])(pred=masked, target=target)
    per_channel = ((fields[0] - target) ** 2).mean(dim=(0, 2, 3, 4))
    assert torch.allclose(loss["mse"], full - per_channel[3] / 4, atol=1e-6)
    # The gradients of the other channels stay as they were.
    full.backward()
    loss["mse"].backward()
    assert torch.allclose(base.grad[:, :3], masked.grad[:, :3], atol=1e-7)
    assert masked.grad[:, 3].abs().max() == 0.0
    sobolev = SobolevLoss(order=1)(pred=fields[0], target=target)["sobolev"]
    weighted = SobolevLoss(order=1, channel_weights=[1, 1, 1, 0])
    assert weighted(pred=fields[0], target=target)["sobolev"] < sobolev


def test_composite_loss_passes_channel_weights_on(fields):
    pred, target = fields
    composite = CompositeLoss({"mse": {"weight": 1.0}}, channel_weights=[1, 1, 1, 0])
    direct = MSECorrectionLoss(channel_weights=[1, 1, 1, 0])(pred=pred, target=target)
    assert torch.allclose(composite(pred=pred, target=target)["total"], direct["mse"])
    # A weight list given for one term wins over the composite's.
    composite = CompositeLoss(
        {"mse": {"weight": 1.0, "channel_weights": [1, 1, 1, 1]}},
        channel_weights=[1, 1, 1, 0],
    )
    assert torch.allclose(
        composite(pred=pred, target=target)["total"],
        F.mse_loss(pred, target),
        atol=1e-6,
    )


def test_invalid_channel_weights_are_rejected(fields):
    pred, target = fields
    for bad in (
        [1, 1, 1, -1],
        [0, 0, 0, 0],
        "abc",
        [[1, 0], [0, 1]],
        [1, float("nan")],
    ):
        with pytest.raises(ValueError):
            parse_channel_weights(bad)
    with pytest.raises(ValueError, match="channels"):
        MSECorrectionLoss(channel_weights=[1, 1, 1])(pred=pred, target=target)
    with pytest.raises(ValueError, match="input channels"):
        SaTConfig(
            model_config={"in_channels": 4, "out_channels": 4},
            phase="sat",
            loss_channel_weights=[1, 1, 0],
            allow_from_scratch=True,
        )


# FFT metrics: long 3D rollouts are evaluated in chunks to save memory


@contextlib.contextmanager
def _chunk_bytes(value):
    """Temporarily set the memory budget of one FFT chunk."""
    original = M._FFT_CHUNK_BYTES
    M._FFT_CHUNK_BYTES = value
    try:
        yield
    finally:
        M._FFT_CHUNK_BYTES = original


@pytest.mark.parametrize("shape", [(37, 3, 8, 8, 8), (31, 2, 16, 16)])
def test_chunked_fft_metrics_match_single_shot(shape):
    """Both metrics are per-sample means, so chunking must not change them."""
    torch.manual_seed(0)
    pred = torch.randn(*shape, dtype=torch.float64)
    target = torch.randn(*shape, dtype=torch.float64)
    for metric in (M.sobolev_h1_error, M.energy_spectrum_error):
        with _chunk_bytes(1 << 60):
            single = metric(pred, target).item()
        with _chunk_bytes(pred[0].numel() * 8 * 3):  # three states per chunk
            assert M._fft_chunk(pred) == 3
            chunked = metric(pred, target).item()
        assert chunked == pytest.approx(single, rel=1e-11)
