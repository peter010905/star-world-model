import sys

import numpy as np
import pytest
import torch

from star import common


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", str(tmp_path))
    directory = tmp_path / "data"
    directory.mkdir()
    return directory


@pytest.mark.parametrize("game", [
    "coinrun", "ninja", "jumper", "climber", "zelda", "sonic", "picodoom", "pole", "pong",
])
def test_paper_games_and_default_splits(game):
    assert game in common.GAMES
    assert common.split_boundaries(game, 100) == (80, 90, 80)


def test_procgen_game_configs():
    for game in ("bossfight", "caveflyer", "chaser", "climber", "dodgeball",
                 "fruitbot", "heist", "leaper", "miner", "plunder"):
        assert common.GAMES[game] == {"h5": f"{game}_frames.h5", "stride": 1, "skip": 0}


@pytest.mark.parametrize("source", ["missing", "no_attribute", "explicit"])
def test_split_and_window_ranges(data, source):
    length = 203
    if source != "missing":
        import h5py
        with h5py.File(data / "sonic_frames.h5", "w") as h5:
            if source == "explicit":
                h5.attrs["test_start_frame"] = 250  # 150 after skipping the first 100
    expected = (135, 150, 150) if source == "explicit" else (162, 182, 162)
    assert common.split_boundaries("sonic", length) == expected
    a, b, train_end = expected
    frames = torch.arange(length, dtype=torch.uint8).view(-1, 1, 1, 1)
    w = common.Windows(frames, "sonic", T=3)
    assert w.ranges == {"train": (0, train_end - 8), "val": (a, b - 8), "test": (b, length - 8)}
    for split, (lo, hi) in w.ranges.items():
        starts = w.starts(split, device="cpu")
        assert torch.equal(starts, torch.arange(lo, hi))
        assert torch.equal(w.get(starts[-1:]).flatten(), torch.tensor([hi-1, hi+3, hi+7]) / 127.5 - 1)


@pytest.mark.parametrize("raw_boundary", [99, 100, 300, 301])
def test_invalid_holdout_after_skip(data, raw_boundary):
    import h5py
    with h5py.File(data / "sonic_frames.h5", "w") as h5:
        h5.attrs["test_start_frame"] = raw_boundary
    with pytest.raises(ValueError, match="invalid test boundary"):
        common.split_boundaries("sonic", 200)


def test_invalid_game_and_nonpositive_length():
    for fn in (common.split_boundaries, common.episode_ids):
        with pytest.raises(ValueError, match="unknown game"):
            fn("no_such_game", 10)
    with pytest.raises(ValueError, match="unknown game"):
        common.Windows(torch.zeros(20), "no_such_game", 2)
    for length in (-1, 0):
        with pytest.raises(ValueError, match="length must be positive"):
            common.split_boundaries("coinrun", length)


def test_episode_metadata_precedence_and_skip(data):
    assert common.episode_ids("sonic", 6) is None
    np.save(data / "sonic_epid.npy", np.r_[np.zeros(100, dtype=int), [7, 7, 8, 8, 8, 8, 9]])
    np.testing.assert_array_equal(common.episode_ids("sonic", 6), [7, 7, 8, 8, 8, 8])
    np.save(data / "sonic_dones.npy", np.r_[np.ones(100), [1, 0, 0, 1, 0, 1, 0]].astype(bool))
    ids = common.episode_ids("sonic", 6)
    assert ids.dtype == np.int64
    np.testing.assert_array_equal(ids, [0, 1, 1, 1, 2, 2])


@pytest.mark.parametrize("kind", ["epid", "dones"])
def test_short_metadata_after_skip(data, kind):
    if kind == "dones":
        np.save(data / "sonic_epid.npy", np.zeros(106, dtype=int))
    np.save(data / f"sonic_{kind}.npy", np.zeros(105, dtype=int))
    with pytest.raises(ValueError, match=f"incorrect {kind} length"):
        common.episode_ids("sonic", 6)


@pytest.mark.parametrize("kind", ["epid", "dones"])
def test_windows_exclude_terminal_crossings(data, kind):
    done = np.zeros(100, dtype=bool)
    done[[10, 84, 95]] = True
    ids = np.r_[0, np.cumsum(done[:-1])]
    np.save(data / f"coinrun_{kind}.npy", done if kind == "dones" else ids)
    w = common.Windows(torch.zeros(100, 1, 1, 3), "coinrun", 4)
    for split, (lo, hi) in w.ranges.items():
        expected = [i for i in range(lo, hi) if not done[i:i + 3].any()]
        assert w.vidx[split].tolist() == expected
        assert w.starts(split, device="cpu").tolist() == expected
        sampled = w.sample(split, 100, gen=torch.Generator().manual_seed(5))
        assert set(sampled.tolist()) <= set(expected)


@pytest.mark.parametrize("delta, detected", [(24, False), (25, True)])
def test_brightness_cut_threshold_and_window_exclusion(delta, detected):
    frames = torch.zeros(100, 2, 2, 3, dtype=torch.uint8)
    frames[30:] = delta
    w = common.Windows(frames, "coinrun", T=4)
    rate, counts = common.cutfree_windows(w)
    assert rate == pytest.approx(int(detected) / 99)
    excluded = {27, 28, 29} if detected else set()
    assert counts == {"train": (77 - len(excluded), 77), "val": (7, 7), "test": (7, 7)}
    assert w.vidx["train"].tolist() == sorted(set(range(77)) - excluded)
    assert not w.valid[-3:].any()


def test_equal_brightness_cut_across_chunk_boundary_intersects_episode_mask(data):
    frames = torch.zeros(6000, 1, 2, 3, dtype=torch.uint8)
    frames[:, :, 0] = 60
    frames[4097:] = frames[4097:].flip(2)
    done = np.zeros(len(frames), dtype=bool)
    done[9] = True
    np.save(data / "coinrun_dones.npy", done)
    w = common.Windows(frames, "coinrun", T=3)
    rate, counts = common.cutfree_windows(w)
    assert rate == pytest.approx(1 / 5999)
    assert counts["train"] == (4794, 4798)
    assert set(range(4798)) - set(w.vidx["train"].tolist()) == {8, 9, 4095, 4096}


def test_scene_cut_uses_game_stride():
    frames = torch.zeros(200, 1, 1, 3, dtype=torch.uint8)
    frames[100:] = 255
    w = common.Windows(frames, "pong", T=3)
    rate, _ = common.cutfree_windows(w)
    assert rate == pytest.approx(4 / 196)
    # Four cuts at raw indices 96..99. The prefix sum covers the full eight-frame span.
    assert torch.where(~w.valid[:192])[0].tolist() == list(range(89, 100))


def test_frame_resize_cache_and_no_h5py_on_cache_hit(data, monkeypatch):
    import h5py
    path = data / "coinrun_frames.h5"
    frames = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
    with h5py.File(path, "w") as h5:
        h5["frames"] = frames.repeat(2, axis=1).repeat(2, axis=2)
    loaded = common.load_frames("coinrun", device="cpu")
    assert loaded.dtype == torch.uint8
    assert torch.equal(loaded, torch.from_numpy(frames))
    np.testing.assert_array_equal(np.load(data / "cache_coinrun_64.npy"), frames)
    assert not (data / "cache_coinrun_64.npy.tmp.npy").exists()
    path.unlink()
    monkeypatch.setitem(sys.modules, "h5py", None)
    assert common.split_boundaries("coinrun", 100) == (80, 90, 80)
    assert torch.equal(common.load_frames("coinrun", device="cpu"), loaded)


def test_psnr_rounding_and_ssim():
    black = -torch.ones(2, 3, 16, 16)
    other = black.clone()
    other[0] += .4 / 127.5  # stays in the same uint8 bin
    other[1] = 1.
    assert torch.equal(common.psnr(black, other), torch.tensor([100., 0.]))
    x = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(7)) * 2 - 1
    torch.testing.assert_close(common.ssim(x, x), torch.ones(2))
    assert (common.ssim(x, -x) < 0).all()
    assert torch.equal(common.ssim(x, black), common.ssim(black, x))


def test_patch_change_strict_threshold_and_patch_order():
    x = torch.zeros(2, 3, 8, 8)
    y = x.clone()
    y[0, 0, 3, 3] = 2 / 127.5
    y[0, 2, 3, 4] = 3 / 127.5
    y[1, 1, 7, 0] = -1
    expected = torch.tensor([[0., 1., 0., 0.], [0., 0., 1., 0.]])
    assert torch.equal(common.patch_change(x, y), expected)


def test_warp_and_global_shift_signs_clamp_and_borders():
    x = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(13))
    dy, dx = torch.tensor([3, -4]), torch.tensor([-2, 5])
    translated = torch.stack([x[0].roll((3, -2), (-2, -1)), x[1].roll((-4, 5), (-2, -1))])
    sy, sx = common.global_shift(x, translated)
    assert torch.equal(sy, dy) and torch.equal(sx, dx)
    cy, cx = common.global_shift(x, translated, maxs=2)
    assert torch.equal(cy, dy.clamp(-2, 2)) and torch.equal(cx, dx.clamp(-2, 2))
    warped, valid = common.warp(x, dy, dx)
    mask = torch.zeros(2, 32, 32, dtype=torch.bool)
    mask[0, 3:, :-2] = True
    mask[1, :-4, 5:] = True
    assert torch.equal(valid, mask)
    assert torch.equal(warped.movedim(1, -1)[mask], translated.movedim(1, -1)[mask])
    assert torch.equal(warped[0, :, 0, -1], x[0, :, 0, -1])
    assert torch.equal(warped[1, :, -1, 0], x[1, :, -1, 0])
