pub mod core;
pub mod eval;
pub mod vectorized;
mod cache;

// Re-export delle strutture principali
pub use core::{Node, NodeBox, NodeType};

// Re-export delle funzioni di utilità
pub use core::{count_nodes, swap_nodes, dominates};

// Re-export dei trait
#[cfg(not(feature = "vectorized"))]
pub use eval::ScalarEval;
#[cfg(feature = "vectorized")]
pub use vectorized::VectorizedEval;
pub use cache::{get_cache_hit_ratio, EvaluationContext, clear_cache, initialize_cache};

