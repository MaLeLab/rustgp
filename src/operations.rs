use rand::Rng;
use crate::nodes::{count_nodes, swap_nodes, nodes_by_depth, random_node_at_random_depth, Node, NodeBox, NodeType};

const NODE_TYPES: &[NodeType] = &[
    NodeType::Sum, NodeType::Sub, NodeType::Mul, NodeType::Div,
    NodeType::Pow, NodeType::Min, NodeType::Max,
    NodeType::Cos, NodeType::Sin, NodeType::Exp, NodeType::Log,
    NodeType::Sqrt, NodeType::Abs,
    NodeType::ReLU, NodeType::Tanh, NodeType::Sigmoid, NodeType::Square, NodeType::Cube
];

/// Feature positions and display names used when generating variable leaves.
#[derive(Clone)]
pub struct Variables{
    /// Positions in the feature matrix. Leaves sample from `0..indices.len()`.
    pub indices: Vec<usize>,
    /// Names in feature order. Unnamed positions are displayed as `x0`, `x1`, etc.
    pub names: Option<Vec<String>>
}

fn grow(rng: &mut impl Rng, depth: usize, max: usize, variables: &Variables, fset: Option<&[NodeType]>) -> Node {
    if depth > max {
        return random_leaf(rng, variables)
    }
    if rng.random_bool(0.5) {
        let (n,a) = random_node(rng, fset);
        let mut children:Vec<NodeBox> = Vec::new();
        for _ in 0..a {
            let node = NodeBox::new(grow(rng, depth+1, max, variables, fset));
            children.push(node);
        }
        create_node_from_type(n, children)
    } else {
        random_leaf(rng, variables)
    }
}

fn full(rng: &mut impl Rng, depth: usize, max: usize, variables: &Variables, fset: Option<&[NodeType]>) -> Node {
    if depth > max {
        return random_leaf(rng, variables)
    }
    let (n,a) = random_node(rng, fset);
    let mut children:Vec<NodeBox> = Vec::new();
    for _ in 0..a {
        let node = NodeBox::new(full(rng, depth+1, max, variables, fset));
        children.push(node);
    }
    create_node_from_type(n, children)
}

/// Generates a random tree using ramped half-and-half initialization.
///
/// Samples a depth parameter uniformly from `min..=max` and chooses the full
/// or grow method with equal probability. Grow may produce a leaf immediately.
/// Passing `None` for `fset` makes every operator available.
///
/// # Panics
///
/// An inverted depth range panics. Sampling from an empty feature list or an
/// explicitly empty operator set also panics.
pub(crate) fn ramped_half_and_half(rng: &mut impl Rng, min: usize, max: usize, variables: &Variables, fset: Option<&[NodeType]>) -> Node {
    // Choose a depth between min and max (inclusive)
    let d = rng.random_range(min..=max);
    if rng.random_bool(0.5) {
        grow(rng,1, d, variables, fset)
    } else {
        full(rng,1, d, variables, fset)
    }
}

/// Returns a copy with a randomly generated subtree substituted at a sampled point.
///
/// A single leaf is replaced directly. For larger trees, up to three insertions
/// are attempted before returning a clone of the original. With
/// `depth_wise_sampling`, a depth is chosen before the insertion point.
pub(crate) fn mutate(rng: &mut impl Rng, node: &mut Node, variables: &Variables, fset: Option<&[NodeType]>, max_depth: usize, depth_wise_sampling: bool) -> Node {
    let node_count;
    let mut nodes_at_depth = Vec::with_capacity(max_depth);
    if depth_wise_sampling {
        node_count = nodes_by_depth(node, &mut nodes_at_depth);
    } else {
        node_count = count_nodes(node);
    }
    for _ in 0..3 {
        let d;
        let spawned = grow(rng, 1, 3, variables, fset);
        if node_count < 2 {
            return spawned;
        }
        if depth_wise_sampling {
            d = random_node_at_random_depth(rng, &nodes_at_depth);
        } else {
            d = rng.random_range(1..node_count);
        }
        let mut new_node = node.clone();
        new_node.insert_subtree(d, NodeBox::from(spawned));
        if new_node.depth() <= max_depth {
            return new_node;
        }
    }
    node.clone()
}

/// Exchanges subtrees between copies of two parents.
///
/// Returns copies of the parents if either is a leaf or if three attempts fail
/// to keep both children within `max_depth`. Set `depth_wise_sampling` to
/// choose a depth first and then a node at that depth.
pub(crate) fn crossover(rng: &mut impl Rng, first: &mut Node, second: &mut Node, max_depth: usize, depth_wise_sampling: bool) -> (Node, Node) {
    let first_count;
    let second_count;
    let mut nodes_at_depth_first = Vec::with_capacity(max_depth);
    let mut nodes_at_depth_second = Vec::with_capacity(max_depth);
    if depth_wise_sampling {
        first_count = nodes_by_depth(first, &mut nodes_at_depth_first);
        second_count = nodes_by_depth(second, &mut nodes_at_depth_second);
    } else {
        first_count = count_nodes(first);
        second_count = count_nodes(second);
    }
    if first_count < 2 || second_count < 2 {
        return (first.clone(), second.clone());
    }
    for _ in 0..3 {
        let x;
        let y;
        if depth_wise_sampling {
            x = random_node_at_random_depth(rng, &nodes_at_depth_first);
            y = random_node_at_random_depth(rng, &nodes_at_depth_second);
        } else {
            x = rng.random_range(1..first_count);
            y = rng.random_range(1..second_count);
        }
        let mut new_first = first.clone();
        let mut new_second = second.clone();
        swap_nodes(&mut new_first, x, &mut new_second, y);
        if new_first.depth() <= max_depth && new_second.depth() <= max_depth {
            return (new_first, new_second);
        }
    }
    (first.clone(), second.clone())
}

fn random_node(rng: &mut impl Rng, available: Option<&[NodeType]>) -> (NodeType, usize) {

    let fst = available.unwrap_or(NODE_TYPES);
    let choice = rng.random_range(0..fst.len());
    let node_type = &fst[choice];

    let arity = match node_type {
        NodeType::Sum | NodeType::Sub | NodeType::Mul | NodeType::Div |
        NodeType::Pow | NodeType::Min | NodeType::Max => 2,
        NodeType::Cos | NodeType::Sin | NodeType::Exp | NodeType::Log |
        NodeType::Sqrt | NodeType::Abs |
        NodeType::ReLU | NodeType::Tanh | NodeType::Sigmoid | NodeType::Square | NodeType::Cube => 1,
    };

    (node_type.clone(), arity)
}

fn constant_distribution(rng: &mut impl Rng) -> f32 {
    let distribution_choice = rng.random_range(0..4);

    match distribution_choice {
        0 => {
            rng.random_range(-2.0..=2.0)
        },
        1 => {
            rng.random_range(-10.0..=10.0)
        },
        2 => {
            rng.random_range(-100.0..=100.0)
        },
        3 => {
            rng.random_range(-0.1..=0.1)
        },
        _ => unreachable!()
    }
}


fn random_leaf(rng: &mut impl Rng, variables: &Variables) -> Node {
    if rng.random_bool(0.5) {
        Node::Constant(constant_distribution(rng))
    } else {
        let var_index = rng.random_range(0..variables.indices.len());
        let name = variables.names.as_ref()
            .and_then(|names| names.get(var_index))
            .map(|s| s.clone())
            .or_else(|| Some(format!("x{}", var_index)));

        Node::Variable(var_index, name)
    }
}


fn create_node_from_type(node_type: NodeType, children: Vec<NodeBox>) -> Node {
    match node_type {
        NodeType::Sum => Node::Sum(children[0].clone(), children[1].clone()),
        NodeType::Sub => Node::Sub(children[0].clone(), children[1].clone()),
        NodeType::Mul => Node::Mul(children[0].clone(), children[1].clone()),
        NodeType::Div => Node::Div(children[0].clone(), children[1].clone()),
        NodeType::Pow => Node::Pow(children[0].clone(), children[1].clone()),
        NodeType::Min => Node::Min(children[0].clone(), children[1].clone()),
        NodeType::Max => Node::Max(children[0].clone(), children[1].clone()),
        
        NodeType::Cos => Node::Cos(children[0].clone()),
        NodeType::Sin => Node::Sin(children[0].clone()),
        NodeType::Exp => Node::Exp(children[0].clone()),
        NodeType::Log => Node::Log(children[0].clone()),
        NodeType::Sqrt => Node::Sqrt(children[0].clone()),
        NodeType::Abs => Node::Abs(children[0].clone()),
        NodeType::ReLU => Node::ReLU(children[0].clone()),
        NodeType::Tanh => Node::Tanh(children[0].clone()),
        NodeType::Sigmoid => Node::Sigmoid(children[0].clone()),
        NodeType::Square => Node::Square(children[0].clone()),
        NodeType::Cube => Node::Cube(children[0].clone()),
    }
}
