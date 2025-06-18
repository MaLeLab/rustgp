pub type NodeBox = Box<Node>;
#[derive(Clone)]
pub enum Node {
    Constant(f64),
    Variable(usize, Option<String>), // es. "x", "y"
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
    Min(NodeBox, NodeBox),
    Max(NodeBox, NodeBox),
}

#[derive(Clone)]
pub enum NodeType {
    Sum, Sub, Mul, Div, Pow, Min, Max,
    Cos, Sin, Exp, Log, Sqrt, Abs,
}

impl Node {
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
            Node::Min(left, right) => format!("min({}, {})", left.describe(), right.describe()),
            Node::Max(left, right) => format!("max({}, {})", left.describe(), right.describe()),
        }
    }
    pub fn eval(&self, data: &[f64]) -> f64 {
        match self {
            Node::Constant(val) => *val,
            Node::Variable(index, _name) => {
                data.get(*index).expect("Indice variabile fuori limite").clone()
            },
            Node::Sum(left, right) => left.eval(data) + right.eval(data),
            Node::Sub(left, right) => left.eval(data) - right.eval(data),
            Node::Mul(left, right) => left.eval(data) * right.eval(data),
            Node::Div(left, right) => {
                let denominator = right.eval(data);
                if denominator.abs() < f64::EPSILON {
                    f64::INFINITY
                } else {
                    left.eval(data) / denominator
                }
            },
            Node::Cos(node) => node.eval(data).cos(),
            Node::Sin(node) => node.eval(data).sin(),
            Node::Exp(node) => node.eval(data).exp(),
            Node::Log(node) => {
                let val = node.eval(data);
                if val <= 0.0 {
                    f64::NEG_INFINITY // Gestione logaritmo di numero negativo/zero
                } else {
                    val.ln()
                }
            },
            Node::Pow(left, right) => left.eval(data).powf(right.eval(data)),
            Node::Sqrt(node) => {
                let val = node.eval(data);
                if val < 0.0 {
                    f64::NAN // Gestione radice di numero negativo
                } else {
                    val.sqrt()
                }
            },
            Node::Abs(node) => node.eval(data).abs(),
            Node::Min(left, right) => f64::min(left.eval(data), right.eval(data)),
            Node::Max(left, right) => f64::max(left.eval(data), right.eval(data)),
        }
    }
    
    pub fn is_leaf(&self) -> bool {
        match self {
            Node::Constant(_) | Node::Variable(_, _) => true,
            _ => false
        }
    }

    pub fn arity(&self) -> usize {
        match self {
            Node::Constant(_) | Node::Variable(_, _) => 0,
            Node::Cos(_) | Node::Sin(_) | Node::Exp(_) | Node::Log(_) |
            Node::Sqrt(_) | Node::Abs(_) => 1,
            Node::Sum(_, _) | Node::Sub(_, _) | Node::Mul(_, _) | Node::Div(_, _) |
            Node::Pow(_, _) | Node::Min(_, _) | Node::Max(_, _) => 2,
        }
    }


    pub fn eval_batch(&self, data: &[Vec<f64>]) -> Vec<f64> {
        data.iter().map(|row| self.eval(row)).collect()
    }
    
    pub fn clone_subtree(&self, node_number: usize) -> Option<NodeBox> {
        if node_number == 0 {
            return Some(Box::new(self.clone()));
        }
        match self {
            Node::Constant(_) => Some(Box::new(self.clone())),
            Node::Variable(_, _) => Some(Box::new(self.clone())),
            Node::Sum(left, right) |
            Node::Sub(left, right) |
            Node::Mul(left, right) |
            Node::Div(left, right) |
            Node::Min(left, right) |
            Node::Max(left, right) |
            Node::Pow(left, right) => {
                let left_count = count_nodes(&left);
                if node_number <= left_count {
                    left.clone_subtree(node_number - 1)
                } else {
                    right.clone_subtree(node_number - left_count - 1)
                }
            },
            Node::Cos(node) |
            Node::Sin(node) |
            Node::Exp(node) |
            Node::Log(node) |
            Node::Sqrt(node) |
            Node::Abs(node) => {
                node.clone_subtree(node_number - 1)
            }
        }
    }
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
            Node::Abs(node) => {
                if node_number == 1 {
                    *node = child;
                } else {
                    node.insert_subtree(node_number - 1, child);
                }
            }
        }
    }
    
    pub fn depth(&self) -> usize {
        calc_depth(self, 0)
    }
}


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
        Node::Sqrt(node) | Node::Abs(node) => {
            1 + count_nodes(node)
        }
    }
}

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
        Node::Abs(child) => {
            node_at(child, index - 1)
        }
    }
}
pub fn swap_nodes( first: &mut Node, n_first: usize, second: &mut Node, n_second: usize) {
    let first_swap = node_at(&first, n_first).unwrap().clone();
    let second_swap = node_at(second, n_second).unwrap().clone();
    first.insert_subtree(n_first, Box::new(second_swap));
    second.insert_subtree(n_second, Box::new(first_swap));
}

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
        Node::Abs(child) => {
            calc_depth(child, d + 1)
        }
    }
}