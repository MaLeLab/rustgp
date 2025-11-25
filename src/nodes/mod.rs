pub mod core;
#[cfg(not(feature = "vectorized"))]
pub mod eval;
#[cfg(feature = "vectorized")]
pub mod vectorized;
mod cache;
mod simplify;

// Re-export delle strutture principali
pub use core::{Node, NodeBox, NodeType};

// Re-export delle funzioni di utilità
pub use core::{count_nodes, swap_nodes, dominates, nodes_by_depth, random_node_at_random_depth};

// Re-export dei trait
#[cfg(not(feature = "vectorized"))]
pub use eval::ScalarEval;
#[cfg(feature = "vectorized")]
pub use vectorized::VectorizedEval;
pub use cache::{get_cache_hit_ratio, EvaluationContext, initialize_cache};
pub use simplify::{Simplifier};

