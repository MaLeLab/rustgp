//! Python bindings for rustgp: a thin layer that only converts types.
//! Validation and the scikit-learn API live in `python/rustgp/__init__.py`.

use numpy::ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustgp::config::Config;
use rustgp::ui::EvolutionNotifier;

/// A fitted symbolic model.
#[pyclass(module = "rustgp._core", frozen)]
struct Model {
    inner: rustgp::EvolutionResult,
}

#[pymethods]
impl Model {
    /// Simplified expression of the best individual.
    #[getter]
    fn expression(&self) -> String {
        self.inner.expression().to_string()
    }

    /// Training fitness (one value per objective).
    #[getter]
    fn fitness(&self) -> Vec<f32> {
        self.inner.fitness().to_vec()
    }

    /// Why the evolution loop stopped.
    #[getter]
    fn termination_reason(&self) -> &'static str {
        match self.inner.termination_reason() {
            rustgp::TerminationReason::MaxTime => "max_time",
            rustgp::TerminationReason::MaxGenerations => "max_generations",
        }
    }

    #[getter]
    fn generations_completed(&self) -> usize {
        self.inner.generations_completed()
    }

    /// Wall time of evolution, in seconds.

    #[getter]
    fn elapsed(&self) -> f64 {
        self.inner.elapsed().as_secs_f64()
    }

    /// Feature names used during training, if any.
    #[getter]
    fn feature_names(&self) -> Option<Vec<String>> {
        self.inner.feature_names().map(|n| n.to_vec())
    }

    /// Evaluates the model on `x` (float32, shape n_samples x n_features).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let rows = to_rows(x.as_array());
        let y = py
            .detach(|| self.inner.predict(&rows).map_err(|e| e.to_string()))
            .map_err(PyValueError::new_err)?;
        Ok(y.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Model({})", self.inner.expression())
    }
}

/// Runs one evolution. Keyword arguments are the keys of rustgp's TOML config
/// (pop, generations, fset, fitness, max_depth, seed, cores, ...).
#[pyfunction]
#[pyo3(signature = (x, y, eval_x=None, eval_y=None, feature_names=None, **params))]
#[allow(clippy::too_many_arguments)]
fn fit(
    py: Python<'_>,
    x: PyReadonlyArray2<'_, f32>,
    y: PyReadonlyArray1<'_, f32>,
    eval_x: Option<PyReadonlyArray2<'_, f32>>,
    eval_y: Option<PyReadonlyArray1<'_, f32>>,
    feature_names: Option<Vec<String>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Model> {
    let config: Config = match params {
        Some(d) => pythonize::depythonize(d.as_any())?,
        None => Config::default(),
    };
    let (x, y) = (to_rows(x.as_array()), y.as_array().to_vec());
    let eval = match (eval_x, eval_y) {
        (Some(a), Some(b)) => Some((to_rows(a.as_array()), b.as_array().to_vec())),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "eval_x and eval_y must be given together",
            ));
        }
    };
    let inner = py
        .detach(|| {
            rustgp::fit_data(
                &x,
                &y,
                eval.as_ref().map(|(a, b)| (&a[..], &b[..])),
                feature_names,
                &config,
                EvolutionNotifier::new(),
            )
            .map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
    Ok(Model { inner })
}

fn to_rows(a: ArrayView2<'_, f32>) -> Vec<Vec<f32>> {
    a.outer_iter().map(|r| r.to_vec()).collect()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add("SIMD_ENABLED", rustgp::SIMD_ENABLED)?;
    Ok(())
}
