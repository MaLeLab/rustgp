use std::sync::Mutex;
use once_cell::sync::Lazy;
use lru::LruCache;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use crate::types::Fprec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvaluationContext {
    Training,
    Validation,
}

// Cache globale LRU per la valutazione scalare
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
static SCALAR_CACHE: Lazy<Mutex<Option<LruCache<(EvaluationContext, u64), Fprec>>>> = Lazy::new(|| {
    Mutex::new(None)
});

// Cache globale LRU per la valutazione vettorizzata
#[cfg(any(feature = "vectorized", feature = "compiled"))]
static VECTOR_CACHE: Lazy<Mutex<Option<LruCache<(EvaluationContext,u64), ndarray::Array1<Fprec>>>>> = Lazy::new(|| {
    // Capacità maggiore (i risultati vettoriali sono più grandi)
    Mutex::new(None)
});
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_REQUESTS: AtomicU64 = AtomicU64::new(0);

pub fn initialize_cache(size: usize) -> Result<(), Box<dyn std::error::Error>> {
    let capacity = NonZeroUsize::new(size.max(1))
        .ok_or("La dimensione della cache deve essere maggiore di 0")?;

    #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
    if let Ok(mut cache) = SCALAR_CACHE.lock() {
        *cache = Some(LruCache::new(capacity));
    } else {
        return Err("Impossibile inizializzare la cache scalare".into());
    }
    #[cfg(any(feature = "vectorized", feature = "compiled"))]
    if let Ok(mut cache) = VECTOR_CACHE.lock() {
        *cache = Some(LruCache::new(capacity));
    } else {
        return Err("Impossibile inizializzare la cache vettoriale".into());
    }

    Ok(())
}


/// Crea una chiave per la cache scalare basata sull'hash del nodo e sui dati
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
pub fn create_scalar_cache_key(context: EvaluationContext, node_hash: u64) -> (EvaluationContext, u64) {
    // let data_hash: Vec<u64> = data.iter().map(|&x| x.to_bits()).collect();
    // (context, node_hash, data_hash)
    (context, node_hash)
}

/// Crea una chiave per la cache vettoriale basata sull'hash del nodo e sui dati
#[cfg(any(feature = "vectorized", feature = "compiled"))]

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

/// Ottiene un valore dalla cache scalare
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
pub fn get_scalar_cache(key: &(EvaluationContext, u64)) -> Option<Fprec> {
    increment_cache_request();

    if let Ok(mut cache_opt) = SCALAR_CACHE.lock() {
        if let Some(ref mut cache) = cache_opt.as_mut() {
            let result = cache.get(key).copied();
            if result.is_some() {
                increment_cache_hit();
            }
            return result;
        }
    }
    None
}



/// Inserisce un valore nella cache scalare
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
pub fn put_scalar_cache(key: (EvaluationContext, u64), value: Fprec) {
    if let Ok(mut cache_opt) = SCALAR_CACHE.lock() {
        if let Some(ref mut cache) = cache_opt.as_mut() {
            cache.put(key, value);
        }
    }
}


/// Ottiene un valore dalla cache vettoriale
#[cfg(any(feature = "vectorized", feature = "compiled"))]
pub fn get_vector_cache(key: &(EvaluationContext, u64)) -> Option<ndarray::Array1<Fprec>> {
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
#[cfg(any(feature = "vectorized", feature = "compiled"))]
pub fn put_vector_cache(key: (EvaluationContext, u64), value: ndarray::Array1<Fprec>) {
    if let Ok(mut cache_opt) = VECTOR_CACHE.lock() {
        if let Some(ref mut cache) = cache_opt.as_mut() {
            cache.put(key, value);
        }
    }
}

/// Pulisce entrambe le cache
pub fn clear_cache(context: EvaluationContext) {
    #[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
    if let Ok(mut cache_opt) = SCALAR_CACHE.lock() {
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
    #[cfg(any(feature = "vectorized", feature = "compiled"))]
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

/// Restituisce statistiche sulla cache scalare
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
pub fn cache_stats() -> (usize, usize) {
    if let Ok(cache_opt) = SCALAR_CACHE.lock() {
        if let Some(ref cache) = cache_opt.as_ref() {
            return (cache.len(), cache.cap().get());
        }
    }
    (0, 0)
}

/// Restituisce statistiche sulla cache vettoriale
#[cfg(any(feature = "vectorized", feature = "compiled"))]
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

pub fn get_cache_hit_ratio() -> Fprec {
    let hits = CACHE_HITS.load(Ordering::Relaxed);
    let requests = CACHE_REQUESTS.load(Ordering::Relaxed);
    if requests == 0 {
        0.0
    } else {
        hits as Fprec / requests as Fprec * 100.0
    }
}

pub fn reset_cache_stats() {
    CACHE_HITS.store(0, Ordering::Relaxed);
    CACHE_REQUESTS.store(0, Ordering::Relaxed);
}

