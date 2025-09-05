#![allow(dead_code)]
use std::fmt;
use crate::types::Fprec;

#[allow(dead_code)]
pub type NodeBox = Box<dyn NodeTrait>;

#[allow(dead_code)]
pub trait NodeTrait: fmt::Debug + NodeClone {
    fn eval(&self, data: &[Fprec]) -> Fprec;
    fn describe(&self) -> String;
    fn arity(&self) -> usize;
    fn is_leaf(&self) -> bool { self.arity() == 0 }
    fn get_children(&self) -> Vec<&NodeBox>;
    fn with_children(&self, children: Vec<NodeBox>) -> NodeBox;
    fn clone_subtree(&self, node_number: usize) -> Option<NodeBox>;
}

// Trait helper per il clone
#[allow(dead_code)]
pub trait NodeClone {
    fn clone_box(&self) -> NodeBox;
}

#[allow(dead_code)]
impl<T> NodeClone for T  where T: 'static + NodeTrait + Clone {
    fn clone_box(&self) -> NodeBox {
        Box::new(self.clone())
    }
}

#[allow(dead_code)]
impl Clone for NodeBox {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

// Struct per i nodi foglia
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Constant {
    pub value: Fprec,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Variable {
    pub index: usize,
    pub name: Option<String>,
}

// Struct per i nodi binari
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BinaryNode {
    pub left: NodeBox,
    pub right: NodeBox,
}

// Struct per i nodi unari
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct UnaryNode {
    pub child: NodeBox,
}

// Implementazioni per i nodi foglia
#[allow(dead_code)]
impl NodeTrait for Constant {
    fn eval(&self, _data: &[Fprec]) -> Fprec {
        self.value
    }

    fn describe(&self) -> String {
        format!("{}", self.value)
    }

    fn arity(&self) -> usize { 0 }

    fn get_children(&self) -> Vec<&NodeBox> { vec![] }

    fn with_children(&self, _children: Vec<NodeBox>) -> NodeBox {
        Box::new(self.clone())
    }

    fn clone_subtree(&self, node_number: usize) -> Option<NodeBox> {
        if node_number == 0 {
            Some(Box::new(self.clone()))
        } else {
            None
        }
    }
}

#[allow(dead_code)]
impl NodeTrait for Variable {
    fn eval(&self, data: &[Fprec]) -> Fprec {
        data.get(self.index).expect("Indice variabile fuori limite").clone()
    }

    fn describe(&self) -> String {
        self.name.clone().unwrap_or(format!("x{}", self.index))
    }

    fn arity(&self) -> usize { 0 }

    fn get_children(&self) -> Vec<&NodeBox> { vec![] }

    fn with_children(&self, _children: Vec<NodeBox>) -> NodeBox {
        Box::new(self.clone())
    }

    fn clone_subtree(&self, node_number: usize) -> Option<NodeBox> {
        if node_number == 0 {
            Some(Box::new(self.clone()))
        } else {
            None
        }
    }
}

// Trait per operazioni binarie
#[allow(dead_code)]
pub trait BinaryOperation: fmt::Debug + Clone + 'static {
    fn apply(&self, left: Fprec, right: Fprec) -> Fprec;
    fn symbol(&self) -> &str;
}

// Trait per operazioni unarie
#[allow(dead_code)]
pub trait UnaryOperation: fmt::Debug + Clone + 'static {
    fn apply(&self, value: Fprec) -> Fprec;
    fn symbol(&self) -> &str;
}

// Implementazioni delle operazioni
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Sum;
impl BinaryOperation for Sum {
    fn apply(&self, left: Fprec, right: Fprec) -> Fprec { left + right }
    fn symbol(&self) -> &str { "+" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Sub;
impl BinaryOperation for Sub {
    fn apply(&self, left: Fprec, right: Fprec) -> Fprec { left - right }
    fn symbol(&self) -> &str { "-" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Mul;
impl BinaryOperation for Mul {
    fn apply(&self, left: Fprec, right: Fprec) -> Fprec { left * right }
    fn symbol(&self) -> &str { "*" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Div;
impl BinaryOperation for Div {
    fn apply(&self, left: Fprec, right: Fprec) -> Fprec {
        if right.abs() < Fprec::EPSILON {
            Fprec::INFINITY
        } else {
            left / right
        }
    }
    fn symbol(&self) -> &str { "/" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Pow;
impl BinaryOperation for Pow {
    fn apply(&self, left: Fprec, right: Fprec) -> Fprec { left.powf(right) }
    fn symbol(&self) -> &str { "pow" }
}

// Operazioni unarie
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Square;
impl UnaryOperation for Square {
    fn apply(&self, value: Fprec) -> Fprec { value.powi(2) }
    fn symbol(&self) -> &str { "square" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Cube;
impl UnaryOperation for Cube {
    fn apply(&self, value: Fprec) -> Fprec { value.powi(3) }
    fn symbol(&self) -> &str { "cube" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Tanh;
impl UnaryOperation for Tanh {
    fn apply(&self, value: Fprec) -> Fprec { value.tanh() }
    fn symbol(&self) -> &str { "tanh" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Sigmoid;
impl UnaryOperation for Sigmoid {
    fn apply(&self, value: Fprec) -> Fprec { 1.0 / (1.0 + (-value).exp()) }
    fn symbol(&self) -> &str { "sigmoid" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ReLU;
impl UnaryOperation for ReLU {
    fn apply(&self, value: Fprec) -> Fprec { value.max(0.0) }
    fn symbol(&self) -> &str { "relu" }
}


#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Cos;
impl UnaryOperation for Cos {
    fn apply(&self, value: Fprec) -> Fprec { value.cos() }
    fn symbol(&self) -> &str { "cos" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Sin;
impl UnaryOperation for Sin {
    fn apply(&self, value: Fprec) -> Fprec { value.sin() }
    fn symbol(&self) -> &str { "sin" }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Sqrt;
impl UnaryOperation for Sqrt {
    fn apply(&self, value: Fprec) -> Fprec {
        if value < 0.0 { Fprec::NAN } else { value.sqrt() }
    }
    fn symbol(&self) -> &str { "sqrt" }
}

// Implementazione generica per nodi binari
#[allow(dead_code)]
impl<T: BinaryOperation> NodeTrait for (BinaryNode, T) {
    fn eval(&self, data: &[Fprec]) -> Fprec {
        let left_val = self.0.left.eval(data);
        let right_val = self.0.right.eval(data);
        self.1.apply(left_val, right_val)
    }

    fn describe(&self) -> String {
        if self.1.symbol() == "pow" {
            format!("pow({}, {})", self.0.left.describe(), self.0.right.describe())
        } else {
            format!("( {} {} {} )", self.0.left.describe(), self.1.symbol(), self.0.right.describe())
        }
    }

    fn arity(&self) -> usize { 2 }

    fn get_children(&self) -> Vec<&NodeBox> {
        vec![&self.0.left, &self.0.right]
    }

    fn with_children(&self, mut children: Vec<NodeBox>) -> NodeBox {
        assert_eq!(children.len(), 2);
        let right = children.pop().unwrap();
        let left = children.pop().unwrap();
        Box::new((BinaryNode { left, right }, self.1.clone()))
    }

    fn clone_subtree(&self, node_number: usize) -> Option<NodeBox> {
        if node_number == 0 {
            return Some(Box::new(self.clone()));
        }
        let left_count = count_nodes(&self.0.left);
        if node_number <= left_count {
            self.0.left.clone_subtree(node_number - 1)
        } else {
            self.0.right.clone_subtree(node_number - left_count - 1)
        }
    }
}

// Implementazione generica per nodi unari
#[allow(dead_code)]
impl<T: UnaryOperation> NodeTrait for (UnaryNode, T) {
    fn eval(&self, data: &[Fprec]) -> Fprec {
        let child_val = self.0.child.eval(data);
        self.1.apply(child_val)
    }

    fn describe(&self) -> String {
        format!("{}({})", self.1.symbol(), self.0.child.describe())
    }

    fn arity(&self) -> usize { 1 }

    fn get_children(&self) -> Vec<&NodeBox> {
        vec![&self.0.child]
    }

    fn with_children(&self, mut children: Vec<NodeBox>) -> NodeBox {
        assert_eq!(children.len(), 1);
        let child = children.pop().unwrap();
        Box::new((UnaryNode { child }, self.1.clone()))
    }

    fn clone_subtree(&self, node_number: usize) -> Option<NodeBox> {
        if node_number == 0 {
            Some(Box::new(self.clone()))
        } else {
            self.0.child.clone_subtree(node_number - 1)
        }
    }
}

#[allow(dead_code)]
fn count_nodes(node: &NodeBox) -> usize {
    1 + node.get_children().iter().map(|child| count_nodes(child)).sum::<usize>()
}

// Funzioni helper per creare i nodi
#[allow(dead_code)]
pub fn sum(left: NodeBox, right: NodeBox) -> NodeBox {
    Box::new((BinaryNode { left, right }, Sum))
}

#[allow(dead_code)]
pub fn mul(left: NodeBox, right: NodeBox) -> NodeBox {
    Box::new((BinaryNode { left, right }, Mul))
}

#[allow(dead_code)]
pub fn cos(child: NodeBox) -> NodeBox {
    Box::new((UnaryNode { child }, Cos))
}

#[allow(dead_code)]
pub fn constant(value: Fprec) -> NodeBox {
    Box::new(Constant { value })
}

#[allow(dead_code)]
pub fn variable(index: usize, name: Option<String>) -> NodeBox {
    Box::new(Variable { index, name })
}

// Enum per i tipi di nodo (per compatibilità con operations)
#[allow(dead_code)]
#[derive(Clone)]
pub enum NodeType {
    Sum, Sub, Mul, Div, Pow, Min, Max,
    Cos, Sin, Exp, Log, Sqrt, Abs, ReLU, Tanh, Sigmoid, Square, Cube
}

#[allow(dead_code)]
pub fn create_node_from_type(node_type: NodeType, children: Vec<NodeBox>) -> NodeBox {
    match node_type {
        NodeType::Sum => sum(children[0].clone(), children[1].clone()),
        NodeType::Mul => mul(children[0].clone(), children[1].clone()),
        NodeType::Cos => cos(children[0].clone()),
        // Aggiungi altre implementazioni...
        _ => todo!("Implementa gli altri tipi di nodo")
    }
}
