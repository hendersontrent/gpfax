import numpy as np

from gpfax import GPForecaster, backtest, linear, periodic, rbf, scale


def make_data(n=300, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    Z = rng.normal(size=(n, 1))
    y = 10 + 0.02 * t + 3 * np.sin(2 * np.pi * t / 7) + 2 * Z[:, 0] + rng.normal(0, 0.5, n)
    return t, Z, y


def make_model():
    return GPForecaster({
        "trend": scale() * rbf(0, ls=50.0),
        "weekly": scale() * periodic(0, period=7.0),
        "covariate": scale() * linear(1),
    })


def test_predict_shapes_and_intervals():
    t, Z, y = make_data()
    fc = make_model().fit(t[:250], Z[:250], y[:250]).predict(t[250:264], Z[250:264])
    assert fc.mean.shape == (14,) and fc.cov.shape == (14, 14)
    assert np.all(fc.lower < fc.mean) and np.all(fc.mean < fc.upper)


def test_backtest_beats_naive():
    t, Z, y = make_data()
    result = backtest(make_model(), t, Z, y, window=150, horizon=14, n_origins=3, season=7)
    assert result["mae"] < result["naive_mae"]