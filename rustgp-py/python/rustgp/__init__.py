"""rustgp: genetic programming for symbolic regression, written in Rust."""

import os
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from . import _core

try:
    __version__ = version("rustgp")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0"

__all__ = ["SymbolicRegressor", "__version__"]

_MAX_SEED = np.iinfo(np.int32).max
SIMD_ENABLED = _core.SIMD_ENABLED


class SymbolicRegressor(RegressorMixin, BaseEstimator):
    """Symbolic regression by genetic programming.

    Parameters
    ----------
    population_size : int, default=500
    generations : int, default=200
    function_set : list of str or None, default=None
        E.g. ``["add", "mul", "sin"]``; ``None`` uses the full set.
    fitness : str, default="mse_depth"
        mse, mae, r2 or ac, optionally suffixed by _length, _nodes or
        _depth. Also accepts r2_length_depth, rsquared and default (mse_nodes).
    max_depth : int, default=15
    linear_scaling : bool, default=False
    optimize_constants : bool, default=False
    cache_size : int, default=10000
    n_jobs : int or None, default=None
        Number of threads. ``None`` or ``-1`` uses all cores;
        other negative values follow the joblib convention.
    random_state : int, RandomState or None, default=None
        ``None`` gives a different run each time.
    max_time : int or None, default=None
        Evolution time limit in whole seconds, checked between generations.
        Zero returns the best initial individual. None disables the limit.
    """

    def __init__(self, population_size=500, generations=200, function_set=None,
                 fitness="mse_depth", max_depth=15, linear_scaling=False,
                 optimize_constants=False, cache_size=10000, n_jobs=None,
                 random_state=None, max_time=None):
        self.population_size = population_size
        self.generations = generations
        self.function_set = function_set
        self.fitness = fitness
        self.max_depth = max_depth
        self.linear_scaling = linear_scaling
        self.optimize_constants = optimize_constants
        self.cache_size = cache_size
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.max_time = max_time

    def fit(self, X, y, eval_set=None):
        """Evolve a model on (X, y).

        eval_set : tuple (X_val, y_val), optional
            Validation data, used for the validation metrics.
            Defaults to the training data.
        """
        X, y = validate_data(self, X, y, dtype=np.float32, y_numeric=True)
        y = np.ascontiguousarray(y, dtype=np.float32)

        ex = ey = None
        if eval_set is not None:
            if len(eval_set) != 2:
                raise ValueError("eval_set must be a tuple (X_val, y_val)")
            ex = validate_data(self, eval_set[0], reset=False, dtype=np.float32)
            ey = np.ascontiguousarray(eval_set[1], dtype=np.float32).ravel()

        names = getattr(self, "feature_names_in_", None)
        self.model_ = _core.fit(
            X, y, ex, ey,
            None if names is None else [str(n) for n in names],
            pop=self.population_size,
            generations=self.generations,
            fset=None if self.function_set is None else list(self.function_set),
            fitness=self.fitness,
            max_depth=self.max_depth,
            linear_scaling=self.linear_scaling,
            optimize_constants=self.optimize_constants,
            cache_size=self.cache_size,
            cores=self._cores(),
            seed=self._seed(),
            max_time=self._duration(),
        )
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float32)
        return self.model_.predict(X)

    @property
    def expression_(self):
        """Simplified expression of the fitted model."""
        check_is_fitted(self)
        return self.model_.expression

    @property
    def fitness_(self):
        """Training fitness of the fitted model."""
        check_is_fitted(self)
        return self.model_.fitness

    @property
    def termination_reason_(self):
        """Reason for termination."""
        check_is_fitted(self)
        return self.model_.termination_reason

    @property
    def generations_completed_(self):
        """Number of generations completed."""
        check_is_fitted(self)
        return self.model_.generations_completed

    @property
    def elapsed_(self):
        """Training elapsed time."""
        check_is_fitted(self)
        return self.model_.elapsed

    def _duration(self):
        t = self.max_time
        if t is None:
            return None
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or not 0 <= int(t) < 2 ** 64:
            raise ValueError("max_time must be None or a non-negative integer in seconds (u64)")
        return {"secs": int(t), "nanos": 0}

    def _cores(self):
        n = self.n_jobs
        if n is None or n == -1:
            return None
        if n == 0:
            raise ValueError("n_jobs must not be 0")
        if n < 0:
            return max(1, (os.cpu_count() or 1) + 1 + n)
        return int(n)

    def _seed(self):
        if isinstance(self.random_state, (int, np.integer)):
            return int(self.random_state)
        return int(check_random_state(self.random_state).randint(_MAX_SEED))