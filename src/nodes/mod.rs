pub mod core;
pub mod eval;
pub mod vectorized;

// Re-export delle strutture principali
pub use core::{Node, NodeBox, NodeType};

// Re-export delle funzioni di utilità
pub use core::{count_nodes, swap_nodes};

// Re-export dei trait
pub use eval::ScalarEval;
pub use vectorized::VectorizedEval;
