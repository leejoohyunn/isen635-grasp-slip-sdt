import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze import fit_psychometric, info_transmitted  # noqa: E402


def test_info_transmitted_perfect_and_chance():
    lab = np.r_[np.ones(50), np.zeros(50)].astype(int)
    perfect = info_transmitted(lab, lab)
    assert perfect["H_S"] == pytest.approx(1.0) and perfect["H_T"] == pytest.approx(1.0)
    assert perfect["H_loss"] == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(0)
    chance = info_transmitted(lab, rng.integers(0, 2, 100))
    assert chance["H_T"] < 0.05


def test_psychometric_recovers_threshold():
    rng = np.random.default_rng(1)
    mm = 2 ** rng.uniform(0, 4, 4000)
    from scipy.stats import norm
    p = 0.1 + 0.9 * norm.cdf((np.log2(mm) - 1.5) * 1.2)  # 50% point at 2**1.5 mm
    y = (rng.random(mm.size) < p).astype(int)
    fit = fit_psychometric(mm, y, 0.1)
    assert fit["thresh50_mm"] == pytest.approx(2 ** 1.5, rel=0.1)
    assert fit["thresh75_mm"] == pytest.approx(2 ** (1.5 + norm.ppf(0.75) / 1.2), rel=0.1)
