from importlib.metadata import version

from gpfax.backtest import backtest
from gpfax.kernels import Kernel, linear, periodic, rbf, scale
from gpfax.model import Forecast, GPForecaster, total_interval

__version__ = version("gpfax")

__all__ = [
    "Forecast", "GPForecaster", "Kernel", "backtest",
    "linear", "periodic", "rbf", "scale", "total_interval",
]