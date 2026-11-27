# Source: backend/sma_algorithms.py, lines 452-476, 479-480, 493-500, 534, 616-621, 717-729
def _initial_population(rng, N, d, lb, ub, init="lhs"):
    """
    Builds the starting population of agents (Objective 2).
      'lhs'    : Latin Hypercube Sampling -- each dimension (each
                 threshold position) is split into N equal strata, and
                 every agent gets exactly one stratum per dimension,
                 with the assignment shuffled independently per
                 dimension. This guarantees the population is spread
                 out across the full range in every dimension, and
                 across different combinations of thresholds.
      'strata' : a simpler stratified approach where every agent uses
                 the SAME stratum index in every dimension, so the
                 whole population ends up clustered near the diagonal
                 (all thresholds close to each other in value).
      'uniform': plain random placement, same as standard_sma uses.
    """
    span = float(ub - lb)
    if init == "lhs":
        strata = np.column_stack([rng.permutation(N) for _ in range(d)]).astype(np.float64)
        return lb + (strata + rng.random((N, d))) / N * span
    if init == "strata":
        return lb + (np.arange(N, dtype=np.float64)[:, None] + rng.random((N, d))) / N * span
    if init == "uniform":
        return rng.uniform(lb, ub, size=(N, d))
    raise ValueError(f"init must be 'lhs', 'strata' or 'uniform', got {init!r}")
# ...
def enhanced_sma(
    prob, d, N=30, T=100, lb=0, ub=255, seed=None,
# ...
    # ---- Objective 2: quasi-uniform initialization ----
    init="lhs",                # "lhs": Latin Hypercube strata (recommended)
                               # "strata": simpler stratified placement
                               # "uniform": plain random placement
    canonical=True,            # keep each agent's own thresholds sorted smallest-to-largest
    accept_equal=True,         # Objective 2 (revised): also accept moves that score the SAME, so agents
                               # can travel across positions that give the same segmentation
                               # instead of freezing (False = before revision)
# ...
):
# ...
    X = _initial_population(rng, N, d, lb, ub, init)
    init_unsorted = X.copy() if record_positions else None
    if canonical:
        X.sort(axis=1)

    fitness = _fit(X, canonical)
# ...
        np.clip(newX, lb, ub, out=newX)
        if canonical:
            newX.sort(axis=1)
        newF = _fit(newX, canonical)

        # keep whichever is better, old position or new; agents that were
        # freshly re-initialized this round are always kept, so a fresh
        # random restart has a chance to survive and be explored further
        improve = (newF >= fitness) if accept_equal else (newF > fitness)
        if reinit is not None:
            improve |= reinit
        X[improve] = newX[improve]
        fitness[improve] = newF[improve]
