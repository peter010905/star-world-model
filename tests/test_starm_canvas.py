import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from star import starm_canvas as sm


@pytest.fixture
def cen():
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[7:9, 7:9] = True
    return mask


def test_only_tile_ids_are_stored_and_first_write_wins(cen):
    cv = sm.Canvas(2, device="cpu", cen=cen)
    tiles = torch.arange(512).view(2, 256) % 7
    pred = torch.full_like(tiles, 9)
    cv.write(cv.cam, tiles)
    before = cv.M.clone()
    cv.write(cv.cam, pred)
    assert cv.M.shape == (2, sm.CH, sm.CW)
    assert cv.M.dtype == torch.long
    assert set(cv.M.unique().tolist()) == {-1, *range(7)}
    assert torch.equal(cv.M, before)
    assert (cv.M[cv.idx(cv.cam)][:, cen] == -1).all()
    out, known = cv.read(cv.cam, pred)
    assert torch.equal(known, (~cen).expand(2, -1, -1))
    assert torch.equal(out, torch.where(cen.flatten(), pred, tiles))
    # A tile stored away from the player must still be masked when it scrolls under the player.
    shifted = cv.cam + torch.tensor([8., 0.])
    assert (cv.M[cv.idx(shifted)][:, cen] >= 0).all()
    out, known = cv.read(shifted, pred)
    assert not known[:, cen].any()
    assert (out[:, cen.flatten()] == 9).all()


def test_loop_closure_needs_a_return_trip(cen):
    cv = sm.Canvas(1, device="cpu", cen=cen)
    cv.lc_init()
    initial = torch.full((1, 256), 2)
    pred = torch.full_like(initial, 5)
    cv.write_lc(cv.cam, initial)
    for x in (4., 8., 12., 16.):
        pose = torch.tensor([[x, 0.]])
        cv.lc_step(pose)
        out, recalled = cv.read_lc(pose, pred, tau=16)
        assert not recalled.any()
        assert torch.equal(out, pred)
        cv.write_lc(pose, pred)
    cv.lc_step(cv.cam)
    assert not cv.read_lc(cv.cam, pred, tau=17)[1].any()
    out, recalled = cv.read_lc(cv.cam, pred, tau=16)
    assert torch.equal(recalled[0], ~cen)
    assert torch.equal(out, torch.where(cen.flatten(), pred, initial))


def test_revisit_uses_last_seen_time_and_latest_content(cen):
    cv = sm.Canvas(1, device="cpu", cen=cen)
    pred = torch.zeros(1, 256, dtype=torch.long)
    cv.write_all(cv.cam, pred + 1, h=0)
    cv.write_all(cv.cam, pred + 2, h=3)
    recent, mask = cv.read_rv(cv.cam, pred, h=10, trev=8)
    assert not mask.any() and torch.equal(recent, pred)
    stale, mask = cv.read_rv(cv.cam, pred, h=11, trev=8)
    assert torch.equal(mask[0], ~cen)
    assert torch.equal(stale, torch.where(cen.flatten(), pred, pred + 2))
    assert not cv.read_rv(cv.cam + 64, pred, h=100, trev=8)[1].any()


def test_registration_and_planner_verification(cen):
    cv = sm.Canvas(1, device="cpu", cen=cen)
    # Distinct tile IDs give exactly one registration optimum in the search window.
    tiles = torch.arange(256).view(1, 256)
    cv.write(cv.cam, tiles)
    out, known, pose = cv.read_reg(torch.tensor([[4., 0.]]), tiles, R=1)
    assert torch.equal(pose, cv.cam)
    assert torch.equal(known[0], ~cen)
    assert torch.equal(out, tiles)
    logits = torch.full((1, 256, 257), -10.)
    logits.scatter_(2, tiles.unsqueeze(-1), 5.)
    logits[:, :8, 256] = 10.
    out, accepted = cv.read_pv(cv.cam, logits, tau=.9)
    expected = ~cen.flatten()
    expected[:8] = False
    assert torch.equal(accepted[0], expected)
    assert (out[:, :8] == 256).all()
    assert torch.equal(out[:, 8:], tiles[:, 8:])


@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_poses_share_one_clamped_view(sign, cen):
    cv = sm.Canvas(1, device="cpu", cen=cen)
    far = torch.full_like(cv.cam, sign * 10000.)
    b, r, c = cv.idx(far)
    top, left = (0, 0) if sign < 0 else (sm.CH - 16, sm.CW - 16)
    assert torch.equal(r[0, :, 0], torch.arange(top, top + 16))
    assert torch.equal(c[0, 0, :], torch.arange(left, left + 16))
    for a, other in zip((b, r, c), cv.idx(2 * far), strict=True):
        assert torch.equal(a, other)


def test_missing_external_data_has_actionable_errors(monkeypatch, cen):
    monkeypatch.setitem(sys.modules, "star_m", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert sm.Canvas(1, cen=cen).dev == torch.device("cpu")
    for name in ("MAPS", "CODES", "CEN"):
        with pytest.raises(ImportError, match=rf"star_m\.{name}"):
            getattr(sm, name)
    with pytest.raises(ImportError, match="cen="):
        sm.Canvas(1)
    with pytest.raises(AttributeError):
        getattr(sm, "UNRELATED")


def test_context_offsets_and_lazy_defaults(monkeypatch, cen):
    s0 = torch.tensor([2])
    D = torch.zeros(9, 2)
    D[[2, 8], 0] = 4
    maps = torch.tensor([1, 2, 3])[:, None].repeat(1, 256)
    codes = torch.tensor([9, 2, 0])
    monkeypatch.setitem(sys.modules, "star_m", None)
    cv = sm.Canvas.init_observed(s0, D, 2, maps=maps, codes=codes, cen=cen)
    # Each older view fills one column to the left. The padded code 9 clamps to 8.
    cells = (0, sm.OY, slice(sm.OX - 2, sm.OX + 1))
    assert cv.M[cells].tolist() == [1, 2, 3]
    assert cv.T[cells].tolist() == [-2, -1, 0]
    assert cv.WP[cells].tolist() == [[-8, 0], [-4, 0], [0, 0]]
    monkeypatch.setitem(sys.modules, "star_m", SimpleNamespace(MAPS=maps, CODES=codes, CEN=cen))
    implicit = sm.Canvas.init_observed(s0, D, 2)
    for field in ("M", "T", "WP", "EX"):
        assert torch.equal(getattr(cv, field), getattr(implicit, field))


def test_motion_loads_cpu_weights_from_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "_MOT", None)
    monkeypatch.setattr(sm, "_MOT_KEY", None)
    net = nn.Sequential(nn.Embedding(10, 16), nn.Flatten(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
    codes = torch.arange(16).view(2, 8) % 10
    for i in (1, 2):
        path = tmp_path / f"motion_{i}.pt"
        with torch.no_grad():
            net[-1].bias.fill_(i)
        torch.save(net.state_dict(), path)
        monkeypatch.setenv("STAR_MOTION_MLP", str(path))
        assert torch.equal(sm.motion(codes), net(codes))
