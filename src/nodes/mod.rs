/// Expression trees, tree traversal and operations on numeric constants.
pub(crate) mod core;
/// Batch evaluation against a matrix of observations.
pub(crate) mod vectorized;
mod cache;
mod simplify;

// Re-export delle strutture principali
pub use core::NodeType;
pub(crate) use core::{Node, NodeBox, Individual, Coefficients};

// Re-export delle funzioni di utilità
pub(crate) use core::{count_nodes, swap_nodes, dominates, nodes_by_depth, random_node_at_random_depth};

// Re-export dei trait
pub(crate) use vectorized::VectorizedEval;
pub(crate) use cache::{EvalCache, EvaluationContext};
pub(crate) use simplify::{Simplifier};

