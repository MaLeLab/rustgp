pub mod core;
pub mod vectorized;
mod cache;
mod simplify;

// Re-export delle strutture principali
pub use core::{Node, NodeBox, NodeType};

// Re-export delle funzioni di utilità
pub use core::{count_nodes, swap_nodes, dominates, nodes_by_depth, random_node_at_random_depth};

// Re-export dei trait
pub use vectorized::VectorizedEval;
pub use cache::{get_cache_hit_ratio, EvaluationContext, initialize_cache};
pub use simplify::{Simplifier};

