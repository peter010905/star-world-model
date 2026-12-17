import pytest
import torch

from star.rf_math import rf_coeffs, rf_time_grid, velocity_error


@pytest.mark.parametrize("sd", [0.2, 0.5])
def test_endpoint_coefficients_and_finite_velocity(sd):
    t = torch.tensor([0., 1.], dtype=torch.float64)
    coeffs = rf_coeffs(t, sd)
    expected = ([0., 1.], [sd, 0.], [1., 1. / sd], [1., sd ** 2], [1., sd])
    for actual, pair in zip(coeffs, expected, strict=True):
        assert actual.shape == (2, 1, 1, 1)
        torch.testing.assert_close(actual.flatten(), t.new_tensor(pair), rtol=1e-14, atol=0)

    pred, z0, x1 = t.new_tensor([3., 5., 7.]).view(3, 1, 1, 1, 1)
    error = velocity_error(pred, z0, x1, t, sd)
    torch.testing.assert_close(error.flatten(), t.new_tensor([sd * 3 - 7, 5 + 3]), rtol=1e-14, atol=0)


@pytest.mark.parametrize("sd", [0.2, 0.5])
def test_mmse_input_and_target_have_unit_variance(sd):
    # All four equiprobable pairs of independent signs give exact population moments.
    t = torch.tensor([0., .125, .5, .875, .995], dtype=torch.float64)
    z0 = t.new_tensor([-1, -1, 1, 1]).view(1, 1, 2, 2)
    x1 = t.new_tensor([-1, 1, -1, 1]).view(1, 1, 2, 2) * sd
    skip, out, scale, _, _ = rf_coeffs(t, sd)
    t4 = t[:, None, None, None]
    xt = (1 - t4) * z0 + t4 * x1
    model_input = scale * xt
    target = (x1 - skip * xt) / out
    for x in (model_input, target):
        var = x.flatten(1).var(1, unbiased=False)
        torch.testing.assert_close(var, torch.ones_like(t), rtol=1e-13, atol=0)
    cov = (model_input * target).flatten(1).mean(1)
    torch.testing.assert_close(cov, torch.zeros_like(t), rtol=0, atol=1e-13)


@pytest.mark.parametrize("sd", [0.2, 0.5])
def test_velocity_matches_prediction_error_before_endpoint(sd):
    t = torch.tensor([0., .1, .5, .9, .995], dtype=torch.float64)
    pred, z0, x1 = torch.randn(3, len(t), 3, 4, 5, dtype=t.dtype, generator=torch.Generator().manual_seed(1))
    skip, out, _, _, _ = rf_coeffs(t, sd)
    t4 = t[:, None, None, None]
    x_hat = skip * ((1.0 - t4) * z0 + t4 * x1) + out * pred
    torch.testing.assert_close(velocity_error(pred, z0, x1, t, sd), (x_hat - x1) / (1.0 - t4),
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sd", [0.2, 0.5])
def test_original_rfx_operation_order(dtype, sd):
    gen = torch.Generator().manual_seed(123)
    t = torch.rand(37, generator=gen, dtype=dtype)
    t[:2] = t.new_tensor([0., 1.])
    pred, z0, x1 = torch.randn(3, len(t), 3, 4, 5, generator=gen, dtype=dtype)
    inputs = (pred, z0, x1)
    for tensor in inputs:
        tensor.requires_grad_()
    # Independent copy of the pre-refactor expressions in diamond_rfx.py.
    t4 = t[:, None, None, None]
    omt = 1.0 - t4
    denom = omt ** 2 + (t4 * sd) ** 2
    denom_sq = denom.sqrt()
    skip = (t4 * (sd ** 2)) / denom
    out = (omt * sd) / denom_sq
    scale = 1.0 / denom_sq
    expected = (sd / denom_sq) * pred + (t4 * (sd ** 2) * z0 - (1.0 - t4) * x1) / denom
    for got, ref in zip(rf_coeffs(t, sd), (skip, out, scale, denom, denom_sq), strict=True):
        assert got.dtype == dtype
        assert torch.equal(got, ref)
    error = velocity_error(pred, z0, x1, t, sd)
    assert error.dtype == dtype
    assert torch.equal(error, expected)
    grads = torch.autograd.grad(error.square().mean(), inputs)
    reference_grads = torch.autograd.grad(expected.square().mean(), inputs)
    for got, ref in zip(grads, reference_grads, strict=True):
        assert torch.equal(got, ref)


@pytest.mark.parametrize("steps", [1, 2, 4, 6, 127])
def test_time_grid_matches_sampler(steps):
    u = torch.linspace(0.0, 1.0, steps + 1, device="cpu")
    expected = 1.0 - (1.0 - u) ** 1.3
    expected[0] = 0.0
    expected[-1] = 1.0
    ts = rf_time_grid(steps, device="cpu")
    assert torch.equal(ts, expected)
    assert ts[0] == 0 and ts[-1] == 1
    assert torch.all(ts[1:] > ts[:-1])
    assert torch.equal(rf_time_grid(steps, power=2), 1.0 - (1.0 - u) ** 2)


@pytest.mark.parametrize("steps", [-2, 0])
def test_invalid_time_grid(steps):
    with pytest.raises(ValueError, match="steps"):
        rf_time_grid(steps)
