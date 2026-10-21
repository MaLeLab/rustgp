use std::sync::Mutex;
use once_cell::sync::Lazy;
use lru::LruCache;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvaluationContext {
    Training,
    Validation,
}

// Cache globale LRU per la valutazione vettorizzata
static VECTOR_CACHE: Lazy<Mutex<Option<LruCache<(EvaluationContext,u64), ndarray::Array1<f32>>>>> = Lazy::new(|| {
    // Capacità maggiore (i risultati vettoriali sono più grandi)
    Mutex::new(None)
});
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_REQUESTS: AtomicU64 = AtomicU64::new(0);

pub fn initialize_cache(size: usize) -> Result<(), Box<dyn std::error::Error>> {
    let capacity = NonZeroUsize::new(size.max(1))
        .ok_or("La dimensione della cache deve essere maggiore di 0")?;

    if let Ok(mut cache) = VECTOR_CACHE.lock() {
        *cache = Some(LruCache::new(capacity));
    } else {
        return Err("Impossibile inizializzare la cache vettoriale".into());
    }

    Ok(())
}


/// Crea una chiave per la cache vettoriale basata sull'hash del nodo e sui dati
pub fn create_vector_cache_key(context: EvaluationContext, node_hash: u64) -> (EvaluationContext, u64) {
    // use std::hash::{Hash, Hasher};
    // use std::collections::hash_map::DefaultHasher;
    // 
    // let mut hasher = DefaultHasher::new();
    // data.shape().hash(&mut hasher);
    // for &value in data.iter() {
    //     value.to_bits().hash(&mut hasher);
    // }
    // let data_hash = hasher.finish();
    // 
    // (context, node_hash, data_hash)
    (context, node_hash)
}


/// Ottiene un valore dalla cache vettoriale
pub fn get_vector_cache(key: &(EvaluationContext, u64)) -> Option<ndarray::Array1<f32>> {
    increment_cache_request();

    if let Ok(mut cache_opt) = VECTOR_CACHE.lock() {
        if let Some(ref mut cache) = cache_opt.as_mut() {
            let result = cache.get(key).cloned();
            if result.is_some() {
                increment_cache_hit();
            }
            return result;
        }
    }
    None
}



/// Inserisce un valore nella cache vettoriale
pub fn put_vector_cache(key: (EvaluationContext, u64), value: ndarray::Array1<f32>) {
    if let Ok(mut cache_opt) = VECTOR_CACHE.lock() {
        if let Some(ref mut cache) = cache_opt.as_mut() {
            cache.put(key, value);
        }
    }
}

/// Pulisce entrambe le cache
pub fn clear_cache(context: EvaluationContext) {
    if let Ok(mut cache_opt) = VECTOR_CACHE.lock() {
        if let Some(ref mut cache) = cache_opt.as_mut() {
            let keys_to_remove: Vec<_> = cache.iter()
                .filter(|(k, _)| k.0 == context)
                .map(|(k, _)| k.clone())
                .collect();

            for key in keys_to_remove {
                cache.pop(&key);
            }
        }
    }
}


/// Restituisce statistiche sulla cache vettoriale
pub fn cache_stats() -> (usize, usize) {
    if let Ok(cache_opt) = VECTOR_CACHE.lock() {
        if let Some(ref cache) = cache_opt.as_ref() {
            return (cache.len(), cache.cap().get());
        }
    }
    (0, 0)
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

pub fn reset_cache_stats() {
    CACHE_HITS.store(0, Ordering::Relaxed);
    CACHE_REQUESTS.store(0, Ordering::Relaxed);
}

