pub mod core;
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
pub mod eval;
#[cfg(feature = "vectorized")]
pub mod vectorized;
mod cache;
#[cfg(feature = "compiled")]
pub mod compiled;
mod simplify;

// Re-export delle strutture principali
pub use core::{Node, NodeBox, NodeType};

// Re-export delle funzioni di utilità
pub use core::{count_nodes, swap_nodes, dominates};

// Re-export dei trait
#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
pub use eval::ScalarEval;
#[cfg(feature = "vectorized")]
pub use vectorized::VectorizedEval;
#[cfg(feature = "compiled")]
pub use compiled::CompiledEval;
pub use cache::{get_cache_hit_ratio, EvaluationContext, clear_cache, initialize_cache};
pub use simplify::{Simplifier, Simplify}
;

