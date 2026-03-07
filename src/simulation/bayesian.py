"""
bayesian.py

Bayesian A/B testing engine using Beta-Binomial conjugate model
with Monte Carlo comparison. Used by the evaluate node to determine
which email variant is the true best performer.
"""

import numpy as np


class BayesianABTester:
    """
    Bayesian A/B test using Beta posteriors and Monte Carlo sampling.

    Each variant's unknown CTR is modeled as Beta(alpha, beta).
    Prior: Beta(1, 1) — uniform, all CTRs equally plausible.
    After observing data: Beta(1 + clicks, 1 + sends - clicks).
    """

    def __init__(self, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

    def update_posterior(self, sends: int, clicks: int) -> tuple[float, float]:
        """Compute posterior Beta parameters from observed data."""
        alpha = self.prior_alpha + clicks
        beta = self.prior_beta + (sends - clicks)
        return alpha, beta

    def compare(
        self,
        variants_data: dict[str, dict],
        n_samples: int = 50_000,
    ) -> dict:
        """
        Run Monte Carlo comparison across all variants.

        Args:
            variants_data: {variant_name: {"sends": int, "clicks": int}}
            n_samples: Number of posterior samples to draw.

        Returns:
            {
                "win_probabilities": {name: float},
                "winner": str,
                "confidence": float,
                "sufficient": bool,
            }
        """
        posteriors = {}
        for name, data in variants_data.items():
            alpha, beta = self.update_posterior(data["sends"], data["clicks"])
            posteriors[name] = np.random.beta(alpha, beta, size=n_samples)

        names = list(posteriors.keys())
        samples = np.stack([posteriors[n] for n in names])

        # For each sample, which variant has the highest CTR?
        winner_indices = np.argmax(samples, axis=0)

        win_probs = {
            name: float(np.mean(winner_indices == i))
            for i, name in enumerate(names)
        }

        declared_winner = max(win_probs, key=win_probs.get)
        confidence = win_probs[declared_winner]

        return {
            "win_probabilities": win_probs,
            "winner": declared_winner,
            "confidence": confidence,
            "sufficient": confidence >= 0.80,
        }
