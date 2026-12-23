"""Forecast synthetic hourly demand from time, temperature and wind with gpfax."""

import jax.numpy as jnp
import numpy as np

from gpfax import GPForecaster, backtest, linear, periodic, rbf, scale, total_interval

T, TEMP, WIND = 0, 1, 2  # column numbers seen by the kernels


def build_kernel():
    return {
        "trend": scale(0.05) * linear(T) + scale(0.3) * rbf(T, ls=10.0),
        "daily": scale(0.7) * periodic(T, 1.0) * rbf(T, ls=30.0),
        "weekly": scale(0.3) * periodic(T, 7.0),
        "covariates": scale(0.7) * rbf([TEMP, WIND], ls=1.5),
        "temp_x_daily": scale(0.3) * rbf(TEMP, ls=1.5) * periodic(T, 1.0),
    }


def make_data(days=49, seed=1):
    """Synthetic hourly demand driven by time, temperature and wind."""
    rng = np.random.default_rng(seed)
    n = days * 24
    t = np.arange(n) / 24

    def ar1(phi, sd):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal(0, sd)
        return x

    temp = 22 + 5 * np.sin(2 * np.pi * (t - 0.4)) + ar1(0.98, 0.6)
    wind = np.abs(8 + ar1(0.95, 1.2))
    y = (100 + 0.2 * t
         + 10 * np.sin(2 * np.pi * (t - 0.3)) + 4 * np.sin(4 * np.pi * t)
         - 6 * ((t % 7) >= 5)
         + 0.15 * (temp - 20) ** 2 - 0.8 * wind
         + rng.normal(0, 2, n))
    return t, np.column_stack([temp, wind]), y


def plot(t, y, t_future, y_future, fc, comps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=False, layout="constrained")
    recent = t >= t[-1] - 7
    ax[0].plot(t[recent], y[recent], color="0.45", lw=1, label="History")
    ax[0].fill_between(t_future, fc.lower, fc.upper, color="tab:blue", alpha=0.2,
                       lw=0, label="95% prediction interval")
    ax[0].plot(t_future, fc.mean, color="tab:blue", label="Forecast")
    ax[0].plot(t_future, y_future, ".", color="black", ms=3, label="Actual")
    ax[0].set(title="Forecast", ylabel="y")
    ax[0].legend(ncols=4, loc="upper left", fontsize=8)
    ax[0].margins(y=0.2)
    for name, c in comps.items():
        ax[1].plot(t_future, c, label=name)
    ax[1].set(title="Forecast components", xlabel="Time (days)", ylabel="Contribution to y")
    ax[1].legend(ncols=5, loc="upper left", fontsize=8)
    ax[1].margins(y=0.2)
    fig.savefig(path, dpi=150)


def main():
    horizon, window = 72, 28 * 24  # forecast 3 days from 4 weeks of hourly data
    t, Z, y = make_data()

    # Hold out the last block and pretend it is the future.
    t_hist, Z_hist, y_hist = t[:-horizon], Z[:-horizon], y[:-horizon]
    t_future, Z_future, y_future = t[-horizon:], Z[-horizon:], y[-horizon:]

    model = GPForecaster(build_kernel())
    model.fit(t_hist[-window:], Z_hist[-window:], y_hist[-window:])
    fc = model.predict(t_future, Z_future)
    comps = model.components(t_future, Z_future)

    noise_sd = float(jnp.exp(model.params["log_noise"])) * model.y_std
    inside = np.mean((y_future >= fc.lower) & (y_future <= fc.upper))
    print(f"Fitted noise sd:   {noise_sd:.2f}")
    print(f"Holdout MAE:       {np.abs(y_future - fc.mean).mean():.2f}")
    print(f"Holdout coverage:  {inside:.0%} (target 95%)")
    m, lo, hi = total_interval(fc, np.r_[np.ones(24), np.zeros(horizon - 24)])
    print(f"First-day total:   {m:.0f} [{lo:.0f}, {hi:.0f}], actual {y_future[:24].sum():.0f}")
    gap = np.abs(sum(comps.values()) + model.y_mean - fc.mean).max()
    print(f"Components vs forecast, largest gap: {gap:.1e}")

    plot(t_hist, y_hist, t_future, y_future, fc, comps, "gp_forecast.png")

    bt = backtest(GPForecaster(build_kernel()), t_hist, Z_hist, y_hist,
                  window, horizon, n_origins=5, season=7 * 24)
    print(f"\nBacktest MAE:      {bt['mae']:.2f} (weekly naive {bt['naive_mae']:.2f})")
    print(f"Backtest coverage: {bt['coverage']:.0%} (target 95%)")
    for d in range(horizon // 24):
        print(f"  day {d + 1}: {bt['coverage_by_step'][d * 24:(d + 1) * 24].mean():.0%}")


if __name__ == "__main__":
    main()