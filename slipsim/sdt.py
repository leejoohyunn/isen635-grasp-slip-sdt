"""Signal Detection Theory measures (yes/no task).

Signal = slip occurred. "Yes" = participant reported a slip.
Rates use the log-linear correction (Hautus, 1995): (count + 0.5) / (n + 1), which
keeps z() finite when a rate is 0 or 1 and is less biased than the 1/(2N) rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class SDT:
    hits: int
    misses: int
    false_alarms: int
    correct_rejections: int

    @property
    def n_signal(self):
        return self.hits + self.misses

    @property
    def n_noise(self):
        return self.false_alarms + self.correct_rejections

    @property
    def hit_rate(self):
        return (self.hits + 0.5) / (self.n_signal + 1)

    @property
    def fa_rate(self):
        return (self.false_alarms + 0.5) / (self.n_noise + 1)

    @property
    def d_prime(self):
        return float(norm.ppf(self.hit_rate) - norm.ppf(self.fa_rate))

    @property
    def c(self):
        """Criterion location; c > 0 = conservative (biased toward 'no slip')."""
        return float(-0.5 * (norm.ppf(self.hit_rate) + norm.ppf(self.fa_rate)))

    @property
    def beta(self):
        """Likelihood-ratio criterion; beta > 1 = conservative. ln(beta) = d' * c."""
        return float(np.exp(self.d_prime * self.c))

    def as_dict(self):
        return dict(
            hits=self.hits, misses=self.misses, false_alarms=self.false_alarms,
            correct_rejections=self.correct_rejections,
            hit_rate=self.hit_rate, fa_rate=self.fa_rate,
            d_prime=self.d_prime, c=self.c, beta=self.beta,
        )


def from_responses(label, response) -> SDT:
    label = np.asarray(label).astype(bool)
    response = np.asarray(response).astype(bool)
    return SDT(
        hits=int((label & response).sum()),
        misses=int((label & ~response).sum()),
        false_alarms=int((~label & response).sum()),
        correct_rejections=int((~label & ~response).sum()),
    )


def bootstrap_ci(label, response, n_boot=2000, alpha=0.05, seed=0):
    """Percentile CI for d' and beta, resampling signal and noise trials separately."""
    rng = np.random.default_rng(seed)
    label = np.asarray(label).astype(bool)
    response = np.asarray(response).astype(bool)
    sig, noi = response[label], response[~label]
    d, b = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        s = rng.choice(sig, len(sig))
        n = rng.choice(noi, len(noi))
        m = SDT(int(s.sum()), int((~s).sum()), int(n.sum()), int((~n).sum()))
        d[i], b[i] = m.d_prime, m.beta
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return dict(d_prime_lo=np.percentile(d, q[0]), d_prime_hi=np.percentile(d, q[1]),
                beta_lo=np.percentile(b, q[0]), beta_hi=np.percentile(b, q[1]))
