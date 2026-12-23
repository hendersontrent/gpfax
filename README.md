# gpfax

Gaussian process forecasting in JAX. Describe a series as a sum of named terms
(trend, seasonality, covariates), fit it, and get forecasts with prediction
intervals, the joint covariance across the horizon, and each term's contribution.

## Installation

```bash
pip install git+https://github.com/hendertrent/gpfax
```

## Example

Forecast three days of hourly demand from four weeks of history, using time,
temperature and wind. Kernels see centred time in column 0 and standardised
covariates in the columns after it.

```python
from gpfax import GPForecaster, linear, periodic, rbf, scale

T, TEMP, WIND = 0, 1, 2  # column numbers seen by the kernels

kernel = {
    "trend": scale(0.05) * linear(T) + scale(0.3) * rbf(T, ls=10.0),
    "daily": scale(0.7) * periodic(T, 1.0) * rbf(T, ls=30.0),
    "weekly": scale(0.3) * periodic(T, 7.0),
    "covariates": scale(0.7) * rbf([TEMP, WIND], ls=1.5),
    "temp_x_daily": scale(0.3) * rbf(TEMP, ls=1.5) * periodic(T, 1.0),
}

# t: time in days (n,), Z: covariates (n, 2), y: demand (n,)
model = GPForecaster(kernel).fit(t, Z, y)
fc = model.predict(t_future, Z_future)        # fc.mean, fc.lower, fc.upper, fc.cov
comps = model.components(t_future, Z_future)  # each term's contribution
```

![Three-day forecast with 95% interval, and its components](docs/gp_forecast.png)

On held-out data the forecast's mean absolute error is 1.72, against 5.96 for
repeating last week, and 94% of actual values fall inside the 95% interval.
The full script, with the synthetic data, the plot and a rolling backtest, is in
[examples/hourly_demand.py](examples/hourly_demand.py):

```bash
uv run --group examples python examples/hourly_demand.py
```

## How it works

### Inputs

Inputs are centred and scaled with statistics from the training data only, and
future inputs are scaled with the same statistics:

$$
x_i = \left(t_i - \bar t,\ \frac{z_{i1} - \bar z_1}{s_1},\ \ldots,\ \frac{z_{iD} - \bar z_D}{s_D}\right),
\qquad
\tilde y_i = \frac{y_i - \bar y}{s_y}
$$

Here $\bar z_j$ and $s_j$ are the mean and standard deviation of covariate $j$,
and $\bar y$ and $s_y$ are those of $y$. Time stays in days, so length scales and
periods on column 0 are in days. Covariate length scales are in standard
deviations.

### Model

The scaled target is a Gaussian process plus independent noise, and the kernel
is the sum of the named terms:

$$
\tilde y_i = f(x_i) + e_i,
\qquad
f \sim \mathcal{GP}(0, k),
\qquad
e_i \sim \mathcal{N}(0, \sigma^2),
\qquad
k(x, x') = \sum_m k_m(x, x')
$$

Each term $k_m$ is built by adding and multiplying these kernels, where $c$ is a
column of $x$:

| Function | Kernel $k(x, x')$ | Learned |
| --- | --- | --- |
| `scale(amp)` | $\eta^2$ | $\eta$, starting at `amp` |
| `linear(c)` | $x_c x'_c$ | nothing |
| `rbf(C, ls)` | $\exp\left(-\frac{1}{2} \sum_{c \in C} (x_c - x'_c)^2 / \ell_c^2\right)$ | one $\ell_c$ per column, starting at `ls` |
| `periodic(c, period, ls)` | $\exp\left(-2 \sin^2\left(\pi (x_c - x'_c) / P\right) / \ell^2\right)$ | $\ell$, starting at `ls`; the period $P$ is fixed |

Only `scale` sets a term's size, so give each product exactly one `scale`.

### Fitting

The parameters $\theta$ are the logs of every $\eta$, every $\ell$ and $\sigma$.
The noise $\sigma$ starts at `noise` (default 0.3) and is on the scale of
$\tilde y$, so the noise standard deviation in the units of $y$ is $\sigma s_y$.
With $K_{ij} = k(x_i, x_j)$, let

$$
K_y = K + (\sigma^2 + \epsilon) I
$$

where $\epsilon$ (`epsilon`, default $10^{-6}$) is a small jitter for numerical
stability. `fit` minimises the negative log posterior:

$$
\mathcal{L}(\theta) =
\underbrace{\frac{1}{2} \tilde y^\top K_y^{-1} \tilde y + \frac{1}{2} \log\lvert K_y\rvert + \frac{n}{2}\log 2\pi}_{-\log p(\tilde y \mid \theta)}
+ \underbrace{\frac{1}{2\tau^2} \sum_j \left(\theta_j - \theta_{0,j}\right)^2}_{-\log p(\theta) + \text{const}}
$$

The second term is a normal prior on each log-parameter, which is a log-normal
prior on the parameter itself. It is centred on the starting values
$\theta_0$, with standard deviation $\tau$ (`prior_sd`, default 1). The starting
values you pass to the kernels and to `noise` are therefore also your prior
guesses.

The loss is computed from the Cholesky factor $K_y = L L^\top$, using
$\tilde y^\top K_y^{-1} \tilde y = \lVert L^{-1} \tilde y \rVert^2$ and
$\log\lvert K_y\rvert = 2 \sum_i \log L_{ii}$. JAX supplies the exact gradient,
and SciPy's L-BFGS-B minimises $\mathcal{L}$ from $\theta_0$ and from
`restarts - 1` random starts $\theta_0 + \mathcal{N}(0, 0.5^2)$. The lowest loss
wins.

### Forecasting

For future inputs $X_\ast$, let $K_\ast = k(X, X_\ast)$ and
$K_{\ast\ast} = k(X_\ast, X_\ast)$. The future observations $y_\ast$ are forecast
as $y_\ast \sim \mathcal{N}(\mu_\ast, \Sigma_\ast)$, with

$$
\mu_\ast = \bar y + s_y K_\ast^\top K_y^{-1} \tilde y,
\qquad
\Sigma_\ast = s_y^2 \left(K_{\ast\ast} - K_\ast^\top K_y^{-1} K_\ast + \sigma^2 I\right)
$$

`fc.mean` is $\mu_\ast$ and `fc.cov` is $\Sigma_\ast$. The $\sigma^2 I$ term makes
these intervals for observations rather than for $f$. The interval at each step
is

$$
\mu_{\ast j} \pm z \sqrt{\Sigma_{\ast jj}},
\qquad
z = \Phi^{-1}\left(\frac{1 + \text{level}}{2}\right)
$$

which gives `fc.lower` and `fc.upper` ($z \approx 1.96$ for the default 95%).
Future covariates are treated as known, so the intervals do not include any
uncertainty in them.

### Components

Because $k$ is a sum, the forecast mean splits exactly into one piece per term,
and `components` returns each piece:

$$
\mu_\ast^{(m)} = s_y k_m(X_\ast, X) K_y^{-1} \tilde y,
\qquad
\mu_\ast = \bar y + \sum_m \mu_\ast^{(m)}
$$

### Totals over the horizon

`total_interval` gives an interval for a weighted sum of future values, such as
the total over the first day:

$$
w^\top y_\ast \sim \mathcal{N}\left(w^\top \mu_\ast, \ w^\top \Sigma_\ast w\right)
$$

It uses the full covariance $\Sigma_\ast$, so it accounts for forecast errors at
different steps being correlated.

### Backtest

`backtest` places $N$ forecast origins (`n_origins`) $h$ steps apart
(`horizon`), so that the last block ends at the final observation. At each
origin $o$ it refits on the $W$ observations before $o$ (`window`) and forecasts
$y_o, \ldots, y_{o+h-1}$. It reports:

- the mean absolute error of the forecast;
- the same for a seasonal naive forecast that repeats the last season of length
  $S$ (`season`): $\hat y_{o+j} = y_{o - S + (j \bmod S)}$;
- coverage, the share of actual values inside the interval, overall and for each
  step ahead.