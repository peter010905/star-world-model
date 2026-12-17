import ast
from pathlib import Path

import pytest
import torch

from star.affordance import HFLIP
from star.stara import STARA, STARA2, jitter


@pytest.fixture(params=["v1", "res8", "res16"])
def encoder(request):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        if request.param == "v1":
            # The training CLI enables antisymmetry. The bare v1 constructor defaults to off.
            model = STARA(ch=8, antisym=1)
        else:
            model = STARA2(ch=8, res=int(request.param[3:]))
        yield model.eval()


@torch.no_grad()
def test_time_reversal_and_static_anchor(encoder):
    x0, x1 = torch.rand(2, 2, 3, 64, 64) * 2 - 1
    forward = encoder.encode(x0, x1)
    assert forward.shape == (2, 2)
    assert torch.count_nonzero(forward) > 0
    assert torch.equal(forward, -encoder.encode(x1, x0))
    assert torch.equal(encoder.encode(x0, x0), torch.zeros_like(forward))
    assert torch.equal(encoder.codes(x0, x0), torch.full((2,), 4))


@torch.no_grad()
def test_jitter_preserves_static_pairs(encoder):
    x = torch.rand(4, 3, 64, 64) * 2 - 1
    a, b = jitter(x, x)
    assert not torch.equal(a, x)
    assert torch.equal(a, b)
    assert torch.count_nonzero(encoder.encode(a, b)) == 0
    assert torch.equal(encoder.codes(a, b), torch.full((4,), 4))


def test_fsq_grid_indices_and_static_code():
    levels = torch.tensor([-1., 0., 1.])
    grid = torch.cartesian_prod(levels, levels)
    q = STARA.quantize(grid * .75 + .125)
    assert torch.equal(q, grid)
    assert torch.equal(STARA.index(q), torch.arange(9))
    assert torch.equal(STARA.soft_assign(q).argmax(1), torch.arange(9))
    assert torch.equal(q[4], torch.zeros(2))


@pytest.mark.parametrize("module", ["diamond", "diamond_rfx"])
def test_horizontal_mirror_is_an_involution(module):
    # The trainer scripts parse argv and load models on import. Read their actual table statically.
    path = Path(__file__).resolve().parents[1] / "star" / f"{module}.py"
    tree = ast.parse(path.read_text())
    tables = [
        ast.literal_eval(stmt.value.args[0])
        for branch in ast.walk(tree)
        if isinstance(branch, ast.If) and ast.unparse(branch.test) == "a.act == 'stara'"
        for stmt in branch.body
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "HFLIP"
    ]
    assert tables == [HFLIP]
    mirror = torch.tensor(HFLIP)
    ids = torch.arange(9)
    q = torch.stack((ids // 3 - 1, ids % 3 - 1), dim=1).float()
    assert torch.equal(mirror, STARA.index(q * torch.tensor([-1., 1.])))
    assert torch.equal(mirror[mirror], ids)
