import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from rustgp import SymbolicRegressor

SMALL = dict(population_size=50, generations=5, random_state=0, n_jobs=1)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(200, 2))
    y = X[:, 0] * X[:, 1] + X[:, 0]
    return X, y


def test_fit_predict_shapes(data):
    X, y = data
    model = SymbolicRegressor(**SMALL).fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()
    assert isinstance(model.expression_, str) and model.expression_
    assert model.n_features_in_ == 2


def test_same_seed_same_model(data):
    X, y = data
    a = SymbolicRegressor(**SMALL).fit(X, y)
    b = SymbolicRegressor(**SMALL).fit(X, y)
    assert a.expression_ == b.expression_
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_eval_set(data):
    X, y = data
    model = SymbolicRegressor(**SMALL).fit(X[:150], y[:150], eval_set=(X[150:], y[150:]))
    assert model.predict(X[150:]).shape == (50,)
    with pytest.raises(ValueError):
        SymbolicRegressor(**SMALL).fit(X, y, eval_set=(X[:, :1], y))


def test_wrong_number_of_features(data):
    X, y = data
    model = SymbolicRegressor(**SMALL).fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :1])


def test_pandas_feature_names(data):
    pd = pytest.importorskip("pandas")
    X, y = data
    df = pd.DataFrame(X, columns=["speed", "mass"])
    model = SymbolicRegressor(**SMALL).fit(df, y)
    assert list(model.feature_names_in_) == ["speed", "mass"]
    assert model.model_.feature_names == ["speed", "mass"]


def test_invalid_parameters_raise(data):
    X, y = data
    with pytest.raises(ValueError):
        SymbolicRegressor(**{**SMALL, "fitness": "nope"}).fit(X, y)
    with pytest.raises(ValueError):
        SymbolicRegressor(**{**SMALL, "function_set": ["nope"]}).fit(X, y)


def test_sklearn_integration(data):
    X, y = data
    est = clone(SymbolicRegressor(**SMALL))
    scores = cross_val_score(est, X, y, cv=3)
    assert scores.shape == (3,)

@pytest.mark.parametrize("seconds", [0, np.int64(0), None, 3600])
def test_max_time(data, seconds):
    X, y = data
    model = clone(SymbolicRegressor(**SMALL, max_time=seconds)).fit(X, y)
    assert model.termination_reason_ == ("max_time" if seconds == 0 else "max_generations")
    assert model.generations_completed_ == (0 if seconds == 0 else SMALL["generations"])
    assert model.elapsed_ >= 0
    assert np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize("seconds", [-1, 0.5, True, 2**64, "1h"])
def test_invalid_max_time(data, seconds):
    with pytest.raises(ValueError, match="max_time"):
        SymbolicRegressor(**SMALL, max_time=seconds).fit(*data)