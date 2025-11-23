use std::hash::{DefaultHasher, Hash, Hasher};
pub type NodeBox = Box<Node>;
use crate::types::Fprec;

#[derive(Clone)]
pub enum Node {
    Constant(Fprec),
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

impl Node {
    /// Calculate node hash based on its textual representation
    pub fn calculate_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.describe().hash(&mut hasher);
        hasher.finish()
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
            Node::Square(node) => format!("square({})", node.describe()),
            Node::Cube(node) => format!("cube({})", node.describe()),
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

/// Return a reference to the node at the specified index
fn node_at(node: &Node, index: usize) -> Option<&Node> {
    if index <= 0 {
        return Some(node);
    }
    match node {
        Node::Constant(_) | Node::Variable(_, _) => { return None; },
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
        Node::Abs(child) | Node::ReLU(child) | Node::Tanh(child) | Node::Sigmoid(child) | Node::Square(child) | Node::Cube(child) => {
            node_at(child, index - 1)
        }
    }
}

/// Swap two nodes between different trees
pub fn swap_nodes(first: &mut Node, n_first: usize, second: &mut Node, n_second: usize) {
    let first_swap = node_at(&first, n_first).unwrap().clone();
    let second_swap = node_at(second, n_second).unwrap().clone();
    first.insert_subtree(n_first, Box::new(second_swap));
    second.insert_subtree(n_second, Box::new(first_swap));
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

pub fn dominates(first_objectives: &Vec<Fprec>, second_objectives: &Vec<Fprec>) -> bool {
    assert_eq!(first_objectives.len(), second_objectives.len());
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
