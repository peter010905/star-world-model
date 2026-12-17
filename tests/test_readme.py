from decimal import Decimal
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SNAPSHOT = json.loads((ROOT / "tests/fixtures/readme_tables.json").read_text(encoding="utf-8"))
TABLE = re.search(r"^\| Game \|.*(?:\n\|.*)+", README, re.MULTILINE).group().splitlines()
METRICS = (
    "copy_psnr copy_vgg edm_psnr edm_vgg v2_psnr v2_alex v2_vgg v2_grain "
    "two_psnr two_vgg two_grain four_psnr four_vgg four_grain edm_gap v3_gap"
).split()


def relative_links(text):
    for href in re.findall(r"\]\(([^)\s]+)\)", text):
        url = urlsplit(href)
        if not url.scheme and not url.netloc and url.path:
            yield unquote(url.path)


def test_demo_and_local_links():
    assert "4bbOImwTi-Y" not in README
    assert "still contains the earlier YouTube link" not in README
    assert "Earlier PDF only" not in README
    assert "](https://youtu.be/umsNHi348Zc)" in README
    links = set(relative_links(README))
    assert "paper/main.pdf" in links
    assert any(link.startswith("demo/") and link.endswith(".mp4") for link in links)
    for link in links:
        assert (ROOT / link).exists(), link


def test_repository_structure_points_to_real_modules():
    assert "registry lacks a `climber` entry" not in README
    section = README.split("Repository Structure\n", 1)[1].split("\n## ", 1)[0]
    links = set(relative_links(section))
    for module in ("common", "rf_math", "diamond_rfx", "diamond", "stara", "starm_canvas",
                   "test_v8", "audit_v8"):
        path = f"star/{module}.py"
        assert path in links and (ROOT / path).is_file()
    assert "tests/" in links and (ROOT / "tests").is_dir()
    assert "star_m" in section and "motion_mlp8.pt" in section


def test_published_table_and_headlines_are_verbatim():
    assert TABLE == SNAPSHOT["p1_table"]
    lines = README.splitlines()
    highlights = [line for line in lines if line.startswith(("### ", "Evaluated on ", "Training 1-step ", "Stores only "))]
    summary = [line for line in lines if line.startswith(("- **vs ", "- **Honest Limits"))]
    assert highlights == SNAPSHOT["headlines"]
    assert summary == SNAPSHOT["p1_summary"]


def p1_rows():
    rows = {}
    for line in TABLE[2:]:
        _, game, cells = line.split("|", 2)
        values = map(Decimal, re.findall(r"-?\d*\.\d+", cells))
        rows[game.strip(" *")] = dict(zip(METRICS, values, strict=True))
    return rows


@pytest.mark.parametrize("climber, average, wins", [
    ("Climber (res8, fair)", "9-Game Avg (Climber r8 fair)", 8),
    ("Climber (res16)", "9-Game Avg (Climber r16)", 9),
])
def test_p1_macro_averages_and_comparisons(climber, average, wins):
    rows = p1_rows()
    games = [r for name, r in rows.items() if not name.startswith(("Climber", "9-Game"))]
    games.append(rows[climber])
    assert len(games) == 9
    macro = rows[average]
    for metric, published in macro.items():
        mean = sum(row[metric] for row in games) / len(games)
        assert mean.quantize(published) == published, metric
    assert sum(row["four_vgg"] < row["edm_vgg"] for row in games) == wins
    assert sum(row["four_psnr"] > row["edm_psnr"] for row in games) == wins
    assert sum(row["two_grain"] < row["v2_grain"] for row in games) == wins
    assert sum(row["four_grain"] < row["v2_grain"] for row in games) == wins
    assert macro["four_vgg"] < macro["copy_vgg"]
    assert macro["two_vgg"] < macro["copy_vgg"]
    assert all(row["v3_gap"] > row["edm_gap"] for row in games)
    assert all(row["two_psnr"] > row["edm_psnr"] for row in games)
    assert sum(row["v2_vgg"] > row["edm_vgg"] for row in games) == 6
    if climber == "Climber (res16)":
        assert all(row["four_grain"] < row["v2_grain"] for row in games)
        assert sum(row["four_vgg"] < row["v2_vgg"] for row in games) == 7
        assert round(100 * (macro["four_vgg"] / macro["edm_vgg"] - 1)) == -18
        assert round(100 * (macro["two_grain"] / macro["v2_grain"] - 1)) == -27
        assert round(100 * (macro["four_grain"] / macro["v2_grain"] - 1)) == -24


def test_fairness_note_immediately_follows_table():
    note = README.split(TABLE[-1], 1)[1].strip().split("\n\n", 1)[0]
    for value in ("8×8", "16×16", "res8", "res16", "P1", "P2", "9/9", "8/9",
                  "EDM 6-step", "4-step", "2-step", "VGG16", ".179", ".177",
                  "PSNR16", "19.00", "19.20", "19.23", "STAR-D v2", "FlatGrain",
                  "3.86", "3.89", "3.84", ".223", ".224", ".235", "Copy", ".236"):
        assert value in note


def test_p2_psnr_gain_perceptual_reductions_and_speedup():
    title = next(line for line in README.splitlines() if line.startswith("### 1."))
    line = next(line for line in README.splitlines() if line.startswith("Evaluated on "))
    psnr = re.search(r"([\d.]+) → ([\d.]+) dB \(\+([\d.]+) dB\)", line)
    before, after, gain = map(Decimal, psnr.groups())
    assert after - before == gain
    reductions = re.findall(r"(\.\d+) → (\.\d+) \((-\d+)%\)", line)
    assert len(reductions) == 2
    for before, after, percent in reductions:
        assert round(100 * (Decimal(after) / Decimal(before) - 1)) == int(percent)
    baseline = Decimal(re.search(r"([\d.]+) FPS", title).group(1))
    factor, fps = map(Decimal, re.search(r"([\d.]+)× faster \(`([\d.]+) FPS", line).groups())
    assert round(fps / baseline, 1) == factor
