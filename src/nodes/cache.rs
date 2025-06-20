use std::sync::Mutex;
use once_cell::sync::Lazy;
use lru::LruCache;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvaluationContext {
    Training,
    Validation,
    Test,
    General,
}

// Cache globale LRU per la valutazione scalare
static SCALAR_CACHE: Lazy<Mutex<LruCache<(EvaluationContext, u64, Vec<u64>), f64>>> = Lazy::new(|| {
    Mutex::new(LruCache::new(NonZeroUsize::new(100000).unwrap()))
});

// Cache globale LRU per la valutazione vettorizzata
static VECTOR_CACHE: Lazy<Mutex<LruCache<(EvaluationContext,u64, u64), ndarray::Array1<f64>>>> = Lazy::new(|| {
    // Capacità maggiore (i risultati vettoriali sono più grandi)
    Mutex::new(LruCache::new(NonZeroUsize::new(10000).unwrap()))
});
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_REQUESTS: AtomicU64 = AtomicU64::new(0);

/// Crea una chiave per la cache scalare basata sull'hash del nodo e sui dati
pub fn create_scalar_cache_key(context: EvaluationContext, node_hash: u64, data: &[f64]) -> (EvaluationContext, u64, Vec<u64>) {
    let data_hash: Vec<u64> = data.iter().map(|&x| x.to_bits()).collect();
    (context, node_hash, data_hash)
}

/// Crea una chiave per la cache vettoriale basata sull'hash del nodo e sui dati
pub fn create_vector_cache_key(context: EvaluationContext, node_hash: u64, data: &ndarray::ArrayView2<f64>) -> (EvaluationContext, u64, u64) {
    use std::hash::{Hash, Hasher};
    use std::collections::hash_map::DefaultHasher;

    let mut hasher = DefaultHasher::new();
    data.shape().hash(&mut hasher);
    for &value in data.iter() {
        value.to_bits().hash(&mut hasher);
    }
    let data_hash = hasher.finish();

    (context, node_hash, data_hash)
}

/// Ottiene un valore dalla cache scalare
pub fn get_scalar_cache(key: &(EvaluationContext, u64, Vec<u64>)) -> Option<f64> {
    increment_cache_request();
    let result = SCALAR_CACHE.lock().ok()?.get(key).copied();
    if result.is_some() {
        increment_cache_hit();
    }
    result
}


/// Inserisce un valore nella cache scalare
pub fn put_scalar_cache(key: (EvaluationContext, u64, Vec<u64>), value: f64) {
    if let Ok(mut cache) = SCALAR_CACHE.lock() {
        cache.put(key, value);
    }
}

/// Ottiene un valore dalla cache vettoriale
pub fn get_vector_cache(key: &(EvaluationContext, u64, u64)) -> Option<ndarray::Array1<f64>> {
    increment_cache_request();
    let result = VECTOR_CACHE.lock().ok()?.get(key).cloned();
    if result.is_some() {
        increment_cache_hit();
    }
    result
}


/// Inserisce un valore nella cache vettoriale
pub fn put_vector_cache(key: (EvaluationContext, u64, u64), value: ndarray::Array1<f64>) {
    if let Ok(mut cache) = VECTOR_CACHE.lock() {
        cache.put(key, value);
    }
}

/// Pulisce entrambe le cache
pub fn clear_caches(context: EvaluationContext) {
    if let Ok(mut cache) = SCALAR_CACHE.lock() {
        cache.iter().filter(|(k, _)| k.0 == context).map(|(k, _)| k.clone()).collect::<Vec<_>>()
            .into_iter().for_each(|key| { cache.pop(&key); });
    }

    if let Ok(mut cache) = VECTOR_CACHE.lock() {
        cache.iter().filter(|(k, _)| k.0 == context).map(|(k, _)| k.clone()).collect::<Vec<_>>()
            .into_iter().for_each(|key| { cache.pop(&key); });
    }
}

/// Restituisce statistiche sulla cache scalare
pub fn scalar_cache_stats() -> (usize, usize) {
    if let Ok(cache) = SCALAR_CACHE.lock() {
        (cache.len(), cache.cap().get())
    } else {
        (0, 0)
    }
}

/// Restituisce statistiche sulla cache vettoriale
pub fn vector_cache_stats() -> (usize, usize) {
    if let Ok(cache) = VECTOR_CACHE.lock() {
        (cache.len(), cache.cap().get())
    } else {
        (0, 0)
    }
}

pub fn increment_cache_hit() {
    CACHE_HITS.fetch_add(1, Ordering::Relaxed);
}

pub fn increment_cache_request() {
    CACHE_REQUESTS.fetch_add(1, Ordering::Relaxed);
}

pub fn get_cache_hit_ratio() -> f64 {
    let hits = CACHE_HITS.load(Ordering::Relaxed);
    let requests = CACHE_REQUESTS.load(Ordering::Relaxed);
    if requests == 0 {
        0.0
    } else {
        hits as f64 / requests as f64 * 100.0
    }
}

pub fn reset_cache_stats() {
    CACHE_HITS.store(0, Ordering::Relaxed);
    CACHE_REQUESTS.store(0, Ordering::Relaxed);
}

