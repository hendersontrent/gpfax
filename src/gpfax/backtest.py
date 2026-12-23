import numpy as np


def backtest(model, t, Z, y, window, horizon, n_origins, season, level=0.95):
    """Refit on a fixed-length window at each origin, then score the next block.

    If your future covariates are really forecasts, use the values that were
    available at each origin for the future block, not the later actuals.
    """
    first = len(y) - horizon * n_origins
    if first < window:
        raise ValueError("Not enough data for this window, horizon and n_origins.")
    err, naive_err, hit = [], [], []
    for i in range(n_origins):
        o = first + i * horizon
        tr, te = slice(o - window, o), slice(o, o + horizon)
        model.fit(t[tr], Z[tr], y[tr], restarts=1, warm_start=i > 0)
        fc = model.predict(t[te], Z[te], level)
        naive = y[o - season + np.arange(horizon) % season]  # repeat last season
        err.append(y[te] - fc.mean)
        naive_err.append(y[te] - naive)
        hit.append((y[te] >= fc.lower) & (y[te] <= fc.upper))
    return {"mae": np.abs(err).mean(), "naive_mae": np.abs(naive_err).mean(),
            "coverage": np.mean(hit), "coverage_by_step": np.mean(hit, axis=0)}