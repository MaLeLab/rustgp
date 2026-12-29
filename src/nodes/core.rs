use std::hash::{ Hash, Hasher};
use std::mem::discriminant;
use rustc_hash::{FxHashMap, FxHasher};

pub type NodeBox = Box<Node>;
use rand::Rng;

#[derive(Clone)]
pub enum Node {
    Constant(f32),
    Variable(usize, Option<String>), // e.g. "x", "y"
    Sum(NodeBox, NodeBox),
    Sub(NodeBox, NodeBox),
    Mul(NodeBox, NodeBox),
    Div(NodeBox, NodeBox),
    Cos(NodeBox),
    Sin(NodeBox),
    Exp(NodeBox),
    Log(NodeBox),
    Pow(NodeBox, NodeBox),
    Sqrt(NodeBox),
    Abs(NodeBox),
    ReLU(NodeBox),
    Tanh(NodeBox),
    Sigmoid(NodeBox),
    Square(NodeBox),
    Cube(NodeBox),
    Min(NodeBox, NodeBox),
    Max(NodeBox, NodeBox),
}

#[derive(Clone, Debug)]
#[derive(PartialEq)]
pub enum NodeType {
    Sum, Sub, Mul, Div, Pow, Min, Max,
    Cos, Sin, Exp, Log, Sqrt, Abs, ReLU, Tanh, Sigmoid, Square, Cube,
}

pub type HashMemo = FxHashMap<*const Node, u64>;

impl Node {
    /// Calculate node hash based on its textual representation
    pub fn calculate_hash(&self) -> u64 {
        let mut memo = HashMemo::default();
        self.calculate_hash_cached(&mut memo)
    }

    pub fn calculate_hash_cached(&self, memo: &mut HashMemo) -> u64 {
        let key = self as *const Node;

        if let Some(&cached) = memo.get(&key) {
            return cached;
        }

        let mut hasher = FxHasher::default();
        discriminant(self).hash(&mut hasher);

        match self {
            Node::Constant(val) => {
                val.to_bits().hash(&mut hasher);
            }
            Node::Variable(index, name) => {
                index.hash(&mut hasher);
                name.hash(&mut hasher);
            }
            Node::Sum(left, right)
            | Node::Sub(left, right)
            | Node::Mul(left, right)
            | Node::Div(left, right)
            | Node::Min(left, right)
            | Node::Max(left, right)
            | Node::Pow(left, right) => {
                let left_hash = left.calculate_hash_cached(memo);
                let right_hash = right.calculate_hash_cached(memo);
                left_hash.hash(&mut hasher);
                right_hash.hash(&mut hasher);
            }
            Node::Cos(node)
            | Node::Sin(node)
            | Node::Exp(node)
            | Node::Log(node)
            | Node::Sqrt(node)
            | Node::Abs(node)
            | Node::ReLU(node)
            | Node::Tanh(node)
            | Node::Sigmoid(node)
            | Node::Square(node)
            | Node::Cube(node) => {
                let child_hash = node.calculate_hash_cached(memo);
                child_hash.hash(&mut hasher);
            }
        }

        let hash = hasher.finish();
        memo.insert(key, hash);
        hash
    }

    /// Textual description of the node
    pub fn describe(&self) -> String {
        match self {
            Node::Constant(val) => format!("{}", val),
            Node::Variable(index, _name) => _name.clone().unwrap_or(format!("x{}", index)),
            Node::Sum(left, right) => format!("( {} + {} )", left.describe(), right.describe()),
            Node::Sub(left, right) => format!("( {} - {} )", left.describe(), right.describe()),
            Node::Mul(left, right) => format!("( {} * {} )", left.describe(), right.describe()),
            Node::Div(left, right) => format!("( {} / {} )", left.describe(), right.describe()),
            Node::Cos(node) => format!("cos({})", node.describe()),
            Node::Sin(node) => format!("sin({})", node.describe()),
            Node::Exp(node) => format!("exp({})", node.describe()),
            Node::Log(node) => format!("log({})", node.describe()),
            Node::Pow(left, right) => format!("pow({}, {})", left.describe(), right.describe()),
            Node::Sqrt(node) => format!("sqrt({})", node.describe()),
            Node::Abs(node) => format!("abs({})", node.describe()),
            Node::ReLU(node) => format!("relu({})", node.describe()),
            Node::Tanh(node) => format!("tanh({})", node.describe()),
            Node::Sigmoid(node) => format!("sigmoid({})", node.describe()),
            Node::Square(node) => format!("({})²", node.describe()),
            Node::Cube(node) => format!("({})³", node.describe()),
            Node::Min(left, right) => format!("min({}, {})", left.describe(), right.describe()),
            Node::Max(left, right) => format!("max({}, {})", left.describe(), right.describe()),
        }
    }

    /// Check if the node is a leaf (constant or variable)
    pub fn is_leaf(&self) -> bool {
        matches!(self, Node::Constant(_) | Node::Variable(_, _))
    }

    /// Calculate tree depth
    pub fn depth(&self) -> usize {
        calc_depth(self, 0)
    }

    // /// Clone a subtree specified by node number
    // pub fn clone_subtree(&self, node_number: usize) -> Option<NodeBox> {
    //     if node_number == 0 {
    //         return Some(Box::new(self.clone()));
    //     }
    //     match self {
    //         Node::Constant(_) => Some(Box::new(self.clone())),
    //         Node::Variable(_, _) => Some(Box::new(self.clone())),
    //         Node::Sum(left, right) |
    //         Node::Sub(left, right) |
    //         Node::Mul(left, right) |
    //         Node::Div(left, right) |
    //         Node::Min(left, right) |
    //         Node::Max(left, right) |
    //         Node::Pow(left, right) => {
    //             let left_count = count_nodes(&left);
    //             if node_number <= left_count {
    //                 left.clone_subtree(node_number - 1)
    //             } else {
    //                 right.clone_subtree(node_number - left_count - 1)
    //             }
    //         },
    //         Node::Cos(node) |
    //         Node::Sin(node) |
    //         Node::Exp(node) |
    //         Node::Log(node) |
    //         Node::Sqrt(node) |
    //         Node::Abs(node) |
    //         Node::ReLU(node) |
    //         Node::Tanh(node) |
    //         Node::Sigmoid(node) |
    //         Node::Square(node) |
    //         Node::Cube(node) => {
    //             node.clone_subtree(node_number - 1)
    //         }
    //     }
    // }

    /// Insert a subtree at the specified position
    pub fn insert_subtree(&mut self, node_number: usize, child: NodeBox) {
        if node_number == 0 {
            *self = *child;
            return;
        }

        match self {
            Node::Constant(_) | Node::Variable(_, _) => { return; },
            Node::Sum(left, right) |
            Node::Sub(left, right) |
            Node::Mul(left, right) |
            Node::Div(left, right) |
            Node::Min(left, right) |
            Node::Max(left, right) |
            Node::Pow(left, right) => {
                let left_count = count_nodes(left);
                if node_number == 1 {
                    *left = child;
                } else if node_number == left_count + 1 {
                    *right = child;
                } else if node_number <= left_count {
                    left.insert_subtree(node_number - 1, child);
                } else {
                    right.insert_subtree(node_number - left_count - 1, child);
                }
            },
            Node::Cos(node) |
            Node::Sin(node) |
            Node::Exp(node) |
            Node::Log(node) |
            Node::Sqrt(node) |
            Node::Abs(node) |
            Node::ReLU(node) |
            Node::Tanh(node) |
            Node::Sigmoid(node) |
            Node::Square(node) |
            Node::Cube(node) => {
                if node_number == 1 {
                    *node = child;
                } else {
                    node.insert_subtree(node_number - 1, child);
                }
            }
        }
    }
}

/// Count total number of nodes in the tree
pub fn count_nodes(node: &Node) -> usize {
    match node {
        Node::Constant(_) | Node::Variable(_, _) => 1,
        Node::Sum(left, right) | Node::Sub(left, right) |
        Node::Mul(left, right) | Node::Div(left, right) |
        Node::Pow(left, right) | Node::Min(left, right) |
        Node::Max(left, right)=> {
            1 + count_nodes(left) + count_nodes(right)
        },
        Node::Cos(node) | Node::Sin(node) |
        Node::Exp(node) | Node::Log(node) |
        Node::Sqrt(node) | Node::Abs(node) | Node::ReLU(node) | Node::Tanh(node) | Node::Sigmoid(node) | Node::Square(node) | Node::Cube(node) => {
            1 + count_nodes(node)
        }
    }
}

/// For each depth of the tree, store the list of node indices (computed globally in pre-order) at that depth, return the total number of nodes
pub fn nodes_by_depth(node: &Node, nodes_at_depth: &mut Vec<Vec<usize>>) -> usize {
    let mut current_index: usize = 0;
    let node_count = nodes_by_depth_recursive_step(node, 0, nodes_at_depth, &mut current_index);
    node_count
}

fn nodes_by_depth_recursive_step(node: &Node, depth: usize, nodes_at_depth: &mut Vec<Vec<usize>>, current_index: &mut usize) -> usize {
    if nodes_at_depth.len() <= depth {
        nodes_at_depth.push(Vec::new());
    }
    nodes_at_depth[depth].push(*current_index);
    *current_index += 1;
    let result = match node {
        Node::Constant(_) | Node::Variable(_, _) => 1,
        Node::Sum(left, right) |
        Node::Sub(left, right) |
        Node::Mul(left, right) |
        Node::Div(left, right) |
        Node::Min(left, right) |
        Node::Max(left, right) |
        Node::Pow(left, right) => {
            1 + nodes_by_depth_recursive_step(left, depth + 1, nodes_at_depth, current_index) + nodes_by_depth_recursive_step(right, depth + 1, nodes_at_depth, current_index)
        },
        Node::Cos(child) |
        Node::Sin(child) |
        Node::Exp(child) |
        Node::Log(child) |
        Node::Sqrt(child) |
        Node::Abs(child) |
        Node::ReLU(child) |
        Node::Tanh(child) |
        Node::Sigmoid(child) |
        Node::Square(child) |
        Node::Cube(child) => {
            1 + nodes_by_depth_recursive_step(child, depth + 1, nodes_at_depth, current_index)
        }
    };
    result
}

/// Randomly sample a depth in a uniform way from the tree and then return the global index (pre-order) of a node at that depth in a random uniform way
pub fn random_node_at_random_depth(rng: &mut impl Rng, nodes_at_depth: &[Vec<usize>]) -> usize {
    let nodes_at_chosen_depth = &nodes_at_depth[rng.random_range(0..nodes_at_depth.len())];
    let selected_index = nodes_at_chosen_depth[rng.random_range(0..nodes_at_chosen_depth.len())];
    selected_index
}

/// Return a reference to the node at the specified index
fn node_at(node: &mut Node, index: usize) -> Option<&mut Node> {
    if index <= 0 {
        return Some(node);
    }
    match node {
        Node::Constant(_) | Node::Variable(_, _) => None,
        Node::Sum(left, right) |
        Node::Sub(left, right) |
        Node::Mul(left, right) |
        Node::Div(left, right) |
        Node::Min(left, right) |
        Node::Max(left, right) |
        Node::Pow(left, right) => {
            let left_count = count_nodes(left);
            if index <= left_count {
                node_at(left, index - 1)
            } else {
                node_at(right, index - left_count - 1)
            }
        },
        Node::Cos(child) |
        Node::Sin(child) |
        Node::Exp(child) |
        Node::Log(child) |
        Node::Sqrt(child) |
        Node::Abs(child) |
        Node::ReLU(child) |
        Node::Tanh(child) |
        Node::Sigmoid(child) |
        Node::Square(child) |
        Node::Cube(child) => {
            node_at(child, index - 1)
        }
    }
}

/// Swap two nodes between different trees
pub fn swap_nodes(first: &mut Node, n_first: usize, second: &mut Node, n_second: usize) {
    let node1 = node_at(first, n_first);
    let node2 = node_at(second, n_second);

    if let (Some(n1), Some(n2)) = (node1, node2) {
        std::mem::swap(n1, n2);
    }
}

/// Recursively calculate tree depth
fn calc_depth(node: &Node, d: usize) -> usize {
    match node {
        Node::Constant(_) | Node::Variable(_, _) => { return d; },
        Node::Sum(left, right) |
        Node::Sub(left, right) |
        Node::Mul(left, right) |
        Node::Div(left, right) |
        Node::Min(left, right) |
        Node::Max(left, right) |
        Node::Pow(left, right) => {
            let l_depth = calc_depth(left, d + 1);
            let r_depth = calc_depth(right, d + 1);
            usize::max(l_depth, r_depth)
        },
        Node::Cos(child) |
        Node::Sin(child) |
        Node::Exp(child) |
        Node::Log(child) |
        Node::Sqrt(child) |
        Node::Abs(child) | Node::ReLU(child) | Node::Tanh(child) | Node::Sigmoid(child) | Node::Square(child) | Node::Cube(child) => {
            calc_depth(child, d + 1)
        }
    }
}

pub fn dominates(first_objectives: &[f32], second_objectives: &[f32]) -> bool {
    debug_assert_eq!(first_objectives.len(), second_objectives.len());
    if first_objectives.len() == 1 && second_objectives.len() == 1 {
        return first_objectives[0] < second_objectives[0];
    }

    let mut is_dominating = false;
    for i in 0..first_objectives.len() {
        if first_objectives[i] < second_objectives[i] {
            is_dominating = true;
        } else if  second_objectives[i] < first_objectives[i] {
            return false;
        }
    }
    is_dominating
}

pub fn extract_constants(node: &Node, constants: &mut Vec<f32>) {
    match node {
        Node::Constant(value) => constants.push(*value),
        Node::Variable(_, _) => return,
        Node::Sum(left, right)
        | Node::Sub(left, right)
        | Node::Mul(left, right)
        | Node::Div(left, right)
        | Node::Min(left, right)
        | Node::Max(left, right)
        | Node::Pow(left, right)=> {
            extract_constants(left, constants);
            extract_constants(right, constants);
        },
        Node::Cos(child)
        | Node::Sin(child)
        | Node::Exp(child)
        | Node::Log(child)
        | Node::Sqrt(child)
        | Node::Abs(child)
        | Node::ReLU(child)
        | Node::Tanh(child)
        | Node::Sigmoid(child)
        | Node::Square(child)
        | Node::Cube(child)=> extract_constants(child, constants),
    }
}

pub fn apply_constants(node: &mut Node, constants: &[f32], pos: &mut usize) {
    match node {
        Node::Constant(value) => {
            let c = constants[*pos];
            *pos+=1;
            *value = c;

        }
        Node::Variable(_, _) => return,
        Node::Sum(left, right)
        | Node::Sub(left, right)
        | Node::Mul(left, right)
        | Node::Div(left, right)
        | Node::Min(left, right)
        | Node::Max(left, right)
        | Node::Pow(left, right)=> {
            apply_constants(left, constants, pos);
            apply_constants(right, constants, pos);
        },
        Node::Cos(child)
        | Node::Sin(child)
        | Node::Exp(child)
        | Node::Log(child)
        | Node::Sqrt(child)
        | Node::Abs(child)
        | Node::ReLU(child)
        | Node::Tanh(child)
        | Node::Sigmoid(child)
        | Node::Square(child)
        | Node::Cube(child)=> apply_constants(child, constants, pos),
    }
}

#[derive(Clone, Copy)]
pub struct Coefficients {
    pub(crate) a: f32,
    pub(crate) b: f32
}

#[derive(Clone)]
pub struct Individual {
    pub(crate) tree: Node,
    pub(crate) fitness: Option<Vec<f32>>,
    pub(crate) ttl: i16,
    pub(crate) coefficients: Option<Coefficients>,
}