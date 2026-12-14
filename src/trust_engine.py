"""Continuous-authentication trust engine.

Keeps a smoothed trust score in [0, 1] and maps it to a status.
"""


class TrustEngine:
    """Exponential moving average of owner-probability over windows."""

    def __init__(self, alpha=0.7, warn=0.7, lock=0.4):
        # alpha = weight of previous trust (smoothing); higher = smoother
        self.alpha = alpha
        self.warn_th = warn   # trust >= warn  -> AUTHENTICATED
        self.lock_th = lock   # trust <  lock  -> LOCKED
        self.trust = 1.0      # fresh session starts fully trusted
        self.history = []     # list of (prob, trust, status) tuples

    def status(self):
        """Map current trust score to a human-readable status."""
        if self.trust >= self.warn_th:
            return "AUTHENTICATED"
        if self.trust >= self.lock_th:
            return "WARNING"
        return "LOCKED"

    def update(self, prob_owner):
        """Fold a new window probability into the trust score."""
        p = float(prob_owner)
        self.trust = self.alpha * self.trust + (1 - self.alpha) * p
        st = self.status()
        self.history.append((p, self.trust, st))
        return self.trust, st, p

    def reset(self, trust=1.0):
        """Reset after a successful PIN unlock."""
        self.trust = trust
        self.history.clear()
