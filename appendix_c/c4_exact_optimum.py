# Source: backend/sma_algorithms.py, lines 151-159, 162-215, 229-271
_TRIU_CACHE = {}


def _triu_mask(L):
    m = _TRIU_CACHE.get(L)
    if m is None:
        m = np.triu(np.ones((L, L), dtype=bool))
        _TRIU_CACHE[L] = m
    return m
# ...
class KapurEntropyTable:
    """
    A lookup table of the entropy of every possible threshold class for
    one image, computed once so scoring any threshold vector afterward
    is fast.

    Why this works: Kapur's total score is just the sum of each class's
    own entropy, and a class is fully described by where it starts and
    ends (lo, hi). So instead of recomputing entropy from scratch every
    time we score a candidate solution, we can precompute the entropy of
    every possible (lo, hi) range once (there are only 256x256 of them),
    store it in a table, and then scoring any threshold vector is just a
    few quick lookups and a sum. This gives the exact same numbers as
    kapurs_entropy_fitness() (checked in tests/test_sma_algorithms.py,
    agreement to about 14 decimal places) -- it's simply a much faster
    way to compute the same thing, which matters because the optimizers
    need to score an entire population of candidates on every iteration.
    """
    __slots__ = ("H", "L")

    def __init__(self, prob):
        prob = np.asarray(prob, dtype=np.float64).ravel()
        L = prob.shape[0]
        self.L = L
        plogp = np.zeros(L)
        nz = prob > 0
        plogp[nz] = prob[nz] * np.log(prob[nz])
        tri = _triu_mask(L)
        # row lo holds prob[i] for i >= lo -> cumsum along the row gives
        # P(lo, hi) = sum(prob[lo:hi]) in column hi-1 (no cancellation)
        P = np.cumsum(np.where(tri, prob[None, :], 0.0), axis=1)
        S = np.cumsum(np.where(tri, plogp[None, :], 0.0), axis=1)
        valid = P > 1e-12                       # same skip rule as the scalar function
        Psafe = np.where(valid, P, 1.0)
        Hv = np.where(valid, np.log(Psafe) - S / Psafe, 0.0)
        H = np.zeros((L + 1, L + 1))
        # H[lo, hi] = Hv[lo, hi-1] for hi > lo; hi <= lo (empty class) stays 0
        H[:L, 1:] = np.where(tri, Hv, 0.0)
        self.H = H

    def evaluate(self, X, assume_sorted=False):
        """Scores every row of X (shape (N, d), one threshold vector per
        row) at once, returning an array of N scores. Gives the same
        result as calling kapurs_entropy_fitness() on each row."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        Ti = np.clip(np.rint(X), 0, self.L - 1).astype(np.intp)
        if not assume_sorted:
            Ti.sort(axis=1)
        n = Ti.shape[0]
        lo = np.concatenate([np.zeros((n, 1), dtype=np.intp), Ti], axis=1)
        hi = np.concatenate([Ti, np.full((n, 1), self.L, dtype=np.intp)], axis=1)
        return self.H[lo, hi].sum(axis=1)
# ...
def kapur_optimal_thresholds(prob, d, table=None):
    """
    Finds the EXACT best possible set of d thresholds for this image --
    not an approximation, the true mathematical best -- using dynamic
    programming instead of search.

    This works because Kapur's score is a sum of independent per-class
    entropies, so the best way to split the histogram into d+1 classes
    can be built up one threshold at a time: the best score using j
    thresholds ending at position t is the best score using j-1
    thresholds ending anywhere before t, plus the entropy of the new
    final class. Solving this way takes only a few milliseconds.

    This function exists purely to grade the optimizers: it tells us
    the "optimality gap" (how far a run's answer was from the true best)
    and "% of images where the optimizer found the true best answer".
    It plays the same role that a known correct answer plays when
    grading any search algorithm -- it is never called by
    standard_sma or enhanced_sma while they are
    searching, only afterward, to check their work.

    Returns (best_score, thresholds) with thresholds sorted ascending.
    """
    table = table if table is not None else KapurEntropyTable(prob)
    H, L = table.H, table.L
    Hc = H[:L, :L]                                      # H[s, t], s,t in 0..L-1
    invalid = ~_triu_mask(L)                            # s > t is not allowed
    g = H[0, :L].copy()                                 # g_1[t] = H[0, t]
    back = []
    for _ in range(1, int(d)):
        cand = g[:, None] + Hc                          # cand[s, t]
        cand[invalid] = -np.inf
        arg = np.argmax(cand, axis=0)
        back.append(arg)
        g = cand[arg, np.arange(L)]
    final = g + H[:L, L]                                # + H[t, L): last class
    t = int(np.argmax(final))
    best = float(final[t])
    thr = [t]
    for arg in reversed(back):
        t = int(arg[t])
        thr.append(t)
    return best, sorted(thr)
