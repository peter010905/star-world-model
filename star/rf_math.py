"""Rectified Flow preconditioning and time steps for STAR-D v3."""
import torch


def rf_coeffs(t, sd):
    """MMSE coefficients for x_t = (1 - t) z0 + t x1, with std(x1) = sd."""
    t4 = t[:, None, None, None]
    omt = 1.0 - t4
    denom = omt ** 2 + (t4 * sd) ** 2
    denom_sq = denom.sqrt()
    c_skip = (t4 * (sd ** 2)) / denom
    c_out = (omt * sd) / denom_sq
    c_in = 1.0 / denom_sq
    return c_skip, c_out, c_in, denom, denom_sq


def velocity_error(F_pred, z0, x1, t, sd):
    """Compute (x_hat - x1) / (1 - t) in a form that stays finite at t = 1."""
    t4 = t[:, None, None, None]
    _, _, _, denom, denom_sq = rf_coeffs(t, sd)
    return (sd / denom_sq) * F_pred + (t4 * (sd ** 2) * z0 - (1.0 - t4) * x1) / denom


def rf_time_grid(steps, device=None, power=1.3):
    """Euler grid including both endpoints, denser near clean data for power > 1."""
    if steps < 1:
        raise ValueError(f"steps must be positive: {steps}")
    u = torch.linspace(0.0, 1.0, steps + 1, device=device)
    ts = 1.0 - (1.0 - u) ** power
    ts[0] = 0.0
    ts[-1] = 1.0
    return ts
