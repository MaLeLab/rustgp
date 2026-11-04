use std::sync::{Arc, OnceLock};
use moka::sync::Cache;
use std::sync::atomic::{AtomicU64, Ordering};
use ndarray::Array1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvaluationContext {
    Training,
    Validation,
}
type VectorCache = Cache<(EvaluationContext, u64), Arc<Array1<f32>>>;

static VECTOR_CACHE: OnceLock<VectorCache> = OnceLock::new();
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_REQUESTS: AtomicU64 = AtomicU64::new(0);

pub fn initialize_cache(size: usize) -> Result<(), Box<dyn std::error::Error>> {
    VECTOR_CACHE
        .set(Cache::new(size.max(1) as u64))
        .map_err(|_| "Cache already initialized")?;

    Ok(())
}

pub fn get_vector_cache(key: &(EvaluationContext, u64)) -> Option<Arc<Array1<f32>>> {
    increment_cache_request();
    VECTOR_CACHE.get()?.get(key).inspect(|_| increment_cache_hit())
}

pub fn put_vector_cache(key: (EvaluationContext, u64), value: Array1<f32>) {
    if let Some(cache) = VECTOR_CACHE.get() {
        cache.insert(key, Arc::new(value));
    }
}

pub fn increment_cache_hit() {
    CACHE_HITS.fetch_add(1, Ordering::Relaxed);
}

pub fn increment_cache_request() {
    CACHE_REQUESTS.fetch_add(1, Ordering::Relaxed);
}

pub fn get_cache_hit_ratio() -> f32 {
    let hits = CACHE_HITS.load(Ordering::Relaxed);
    let requests = CACHE_REQUESTS.load(Ordering::Relaxed);
    if requests == 0 {
        0.0
    } else {
        hits as f32 / requests as f32 * 100.0
    }
}

