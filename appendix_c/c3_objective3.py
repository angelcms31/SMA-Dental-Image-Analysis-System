# Source: backend/sma_algorithms.py, lines 479-480, 502-510, 524-528, 534, 600-603, 636, 639, 642, 652, 717-742, 780-787
def enhanced_sma(
    prob, d, N=30, T=100, lb=0, ub=255, seed=None,
# ...
    h=5,                       # how many recent iterations "progress" looks back over
    a0=1.0, a_min=0.05, a_max=None,     # movement size a(t): starting value, floor, ceiling
                                        # (a_max None -> 3.0 for adapt="success", 1.0 for "cr_pd")
    adapt="success",           # Objective 3 rule for a(t):
                               # "success": 1/5 success rule -- a grows when more than 1/5 of
                               #            the agents improved this iteration, shrinks when fewer
                               #            (revised default)
                               # "cr_pd":   CR / PD feedback rule (before revision)
    succ_c=1.0, succ_target=0.2,         # success rule: adjustment speed, target success rate
# ...
    early_stop=True, patience=20,   # stop once the best score hasn't improved for
                                     # `patience` iterations in a row ...
    kicks=1, kick_a=None,      # ... but first (revised) give the search `kicks` second chance(s):
                               # reset a(t) to kick_a (default a_max) and keep searching; stop
                               # only if it stalls again (kicks=0 = before revision)
# ...
):
# ...
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    if a_max is None:
        a_max = 3.0 if adapt == "success" else 1.0
# ...
    a = float(a0)
# ...
    last_improve = 0
# ...
    kicks_left = int(kicks)
# ...
    for t in range(1, T + 1):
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
        if adapt == "success":
            # ---- Objective 3 (revised): 1/5 success rule ----
            success_rate = float(improve.mean())   # share of agents whose move was accepted
            a = float(np.clip(a * np.exp(succ_c * (success_rate - succ_target) / (1.0 - succ_target)),
                              a_min, a_max))

        gen_best = int(np.argmax(fitness))
        if fitness[gen_best] > bF:
            Xb = X[gen_best].copy()
            bF = float(fitness[gen_best])
            last_improve = t
        convergence.append(bF)
        iterations_used = t
# ...
        # stop early once the best score has stalled for `patience` iterations
        if early_stop and (t - last_improve) >= patience:
            if kicks_left > 0:
                # revised: one more chance -- widen the search and continue
                kicks_left -= 1
                a, last_improve = float(kick_a if kick_a is not None else a_max), t
                continue
            break
