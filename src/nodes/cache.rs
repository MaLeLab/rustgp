use std::sync::Arc;
use moka::sync::Cache;
use std::sync::atomic::{AtomicU64, Ordering};
use ndarray::Array1;

/// Separates cached subtree predictions by the data used to evaluate them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum EvaluationContext {
    /// Observations used to fit and rank individuals.
    Training,
    /// Observations used to report validation scores.
    Validation,
    /// Observations supplied for inference.
    Prediction,
}
type VectorCache = Cache<(EvaluationContext, u64), Arc<Array1<f32>>>;

/// Thread-safe cache of subtree output vectors for a single run.
pub(crate) struct EvalCache {
    cache: VectorCache,
    hits: AtomicU64,
    requests: AtomicU64,
}

impl EvalCache {
    /// Creates a cache with room for at least one vector, even when `size` is zero.
    pub(crate) fn new(size: usize) -> Self {
        Self {
            cache: Cache::new(size.max(1) as u64),
            hits: AtomicU64::new(0),
            requests: AtomicU64::new(0),
        }
    }

    pub(super) fn get(&self, key: &(EvaluationContext, u64)) -> Option<Arc<Array1<f32>>> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.cache.get(key).inspect(|_| {
            self.hits.fetch_add(1, Ordering::Relaxed);
        })
    }

    pub(super) fn insert(&self, key: (EvaluationContext, u64), value: Array1<f32>) {
        self.cache.insert(key, Arc::new(value));
    }

    /// Returns the cumulative hit percentage, or zero before the first lookup.
    pub(crate) fn hit_ratio(&self) -> f32 {
        let hits = self.hits.load(Ordering::Relaxed);
        let requests = self.requests.load(Ordering::Relaxed);
        if requests == 0 {
            0.0
        } else {
            hits as f32 / requests as f32 * 100.0
        }
    }
}

#[cfg(test)] mod tests {
    use ndarray::Array1;
    use crate::nodes::{EvalCache, EvaluationContext};

    #[test]
    fn cache_isolates_entries_and_statistics() {
        let first = EvalCache::new(16);
        let second = EvalCache::new(16);
        let key = (EvaluationContext::Training, 1);
        assert_eq!(first.hit_ratio(), 0.0);
        first.insert(key, Array1::ones(1));
        assert!(first.get(&key).is_some());
        assert!(first.get(&(EvaluationContext::Validation, 1)).is_none());
        assert!(second.get(&key).is_none());
        assert_eq!(first.hit_ratio(), 50.0);
        assert_eq!(second.hit_ratio(), 0.0);
    }

}