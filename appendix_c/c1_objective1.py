# Source: backend/sma_algorithms.py, lines 479-492, 534, 600, 604-606, 644-645, 652-682, 684-699
def enhanced_sma(
    prob, d, N=30, T=100, lb=0, ub=255, seed=None,
    # ---- Objective 1: fitness-weighted multi-leader guidance ----
    k=5,                       # how many top agents act as leaders
    leader_mode="sampled",     # "sampled" : each agent follows ONE leader, chosen at
                               #             random with probability equal to that
                               #             leader's weight
                               # "centroid": each agent follows the weighted average
                               #             position of all k leaders at once
    weight_mode="equal",       # "equal": each of the top-k leaders has the same chance (revised default)
                               # "rank": better-ranked leaders get more influence (before revision)
                               # "fitness": leaders are weighted directly by their score
                               # "advantage": leaders are weighted by how much better
                               #              they are than the weakest leader
# ...
):
# ...
    rng = np.random.default_rng(seed)
# ...
    N, d, T = int(N), int(d), int(T)
    k = max(1, min(int(k), N))
    half = max(1, N // 2)
# ...
    sign = np.where(np.arange(N) < half, 1.0, -1.0)
    rank_w = np.arange(k, 0, -1, dtype=np.float64)
# ...
    for t in range(1, T + 1):
        # --- rank the population, pick the top-k leaders ---
        order = np.argsort(-fitness)
        leader_idx = order[:k]
        curr_bF = float(fitness[order[0]])
        curr_wF = float(fitness[order[-1]])

        # ---- Objective 1: leader weights and guidance target ----
        lf = fitness[leader_idx]
        if weight_mode == "equal":
            w = np.ones(k)
        elif weight_mode == "rank":
            w = rank_w
        elif weight_mode == "fitness":
            w = lf if lf.sum() > 1e-12 else np.ones(k)
        elif weight_mode == "advantage":
            w = (lf - lf[-1]) + 0.1 * float(lf[0] - lf[-1]) + 1e-12
        else:
            raise ValueError(f"unknown weight_mode {weight_mode!r}")
        w = w / w.sum()
        Lk = X[leader_idx]
        if leader_mode == "centroid":
            anchor = (w @ Lk)[None, :]
        elif leader_mode == "sampled":
            # each agent draws ONE leader at random, with probability
            # equal to that leader's weight (cheaper than, but
            # equivalent to, rng.choice(k, size=N, p=w))
            pick = np.searchsorted(np.cumsum(w), rng.random(N))
            anchor = Lk[np.minimum(pick, k - 1)]
        else:
            raise ValueError(f"unknown leader_mode {leader_mode!r}")
# ...
        # ---- standard SMA-style adaptive weight W (unchanged formula) ----
        r_w = rng.random(N)
        ratio = (curr_bF - fitness[order]) / (curr_bF - curr_wF + 1e-12) + 1
        W = np.empty(N)
        W[order] = 1 + sign * r_w * np.log(ratio)

        # ---- move every agent toward its guidance target ----
        vb = rng.uniform(-a, a, size=(N, d))
        ia = rng.integers(0, N, size=N)
        ib = rng.integers(0, N, size=N)
        clash = ia == ib
        while np.any(clash):
            ib[clash] = rng.integers(0, N, size=int(clash.sum()))
            clash = ia == ib
        inner = W[:, None] * X[ia] - X[ib]
        newX = anchor + vb * inner
