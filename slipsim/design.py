"""Which trials of each stimulus set are used in the experiment.

``select_trials`` picks a balanced subset of a set: half signal, half noise; signal
spread as evenly as possible over the slip-magnitude bins, noise split evenly
between no-loosening and sham trials. The choice depends only on the set name
(fixed seed), so every participant and every viewing condition gets the same
trial_ids for that set; ``run_experiment.py`` and ``analyze.py`` both call it.
"""

from __future__ import annotations

import zlib

import numpy as np


def _split(n: int, k: int) -> list[int]:
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def select_trials(rows: list[dict], n: int) -> list[str]:
    """Return the trial_ids to use from one set (rows: one dict per trial, any condition).

    n <= 0 or n >= set size returns every trial.
    """
    by_id = {}
    for r in rows:
        by_id.setdefault(r["trial_id"], r)
    trials = sorted(by_id.values(), key=lambda r: r["trial_id"])
    if n <= 0 or n >= len(trials):
        return [t["trial_id"] for t in trials]

    set_name = trials[0]["set"]
    rng = np.random.default_rng(zlib.crc32(set_name.encode()))
    n_sig, n_noise = n // 2, n - n // 2

    chosen: list[str] = []

    # signal: spread over magnitude bins; if a bin runs short, give the rest to the other bins
    sig_bins: dict[int, list[str]] = {}
    for t in trials:
        if int(t["label"]) == 1:
            sig_bins.setdefault(int(t["magnitude_bin"]), []).append(t["trial_id"])
    chosen += _pick_groups(sig_bins, n_sig, rng)

    noise_groups: dict[str, list[str]] = {}
    for t in trials:
        if int(t["label"]) == 0:
            noise_groups.setdefault(t["kind"], []).append(t["trial_id"])
    chosen += _pick_groups(noise_groups, n_noise, rng)
    return sorted(chosen)


def _pick_groups(groups: dict, n: int, rng: np.random.Generator) -> list[str]:
    keys = sorted(groups)
    pools = {k: list(rng.permutation(groups[k])) for k in keys}
    quota = dict(zip(keys, _split(n, len(keys))))
    out: list[str] = []
    while len(out) < n and any(pools.values()):
        progressed = False
        for k in keys:
            if quota[k] > 0 and pools[k]:
                out.append(pools[k].pop())
                quota[k] -= 1
                progressed = True
        if not progressed:  # some groups exhausted: redistribute remaining quota
            left = n - len(out)
            open_keys = [k for k in keys if pools[k]]
            quota = dict(zip(open_keys, _split(left, len(open_keys))))
    return out
