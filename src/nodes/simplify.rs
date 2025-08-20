use crate::nodes::{Node, NodeBox};
use crate::types::Fprec;

/// Struct per gestire la semplificazione di espressioni simboliche
pub struct Simplifier {
    /// Numero massimo di passate di semplificazione
    max_passes: usize,
    /// Abilita le regole più aggressive (che potrebbero essere instabili)
    aggressive: bool,
}

impl Simplifier {
    pub fn new() -> Self {
        Self {
            max_passes: 10,
            aggressive: false,
        }
    }

    pub fn with_max_passes(mut self, passes: usize) -> Self {
        self.max_passes = passes;
        self
    }

    pub fn with_aggressive(mut self, aggressive: bool) -> Self {
        self.aggressive = aggressive;
        self
    }

    /// Semplifica un albero applicando le regole di algebra simbolica
    pub fn simplify(&self, node: &Node) -> Node {
        let mut current = node.clone();
        
        for _ in 0..self.max_passes {
            let simplified = self.simplify_once(&current);
            if self.nodes_equal(&current, &simplified) {
                break; // Nessun cambiamento, fermiamo qui
            }
            current = simplified;
        }
        
        current
    }

    /// Applica un singolo passaggio di semplificazione
    fn simplify_once(&self, node: &Node) -> Node {
        match node {
            // Foglie - non possono essere semplificate
            Node::Constant(_) | Node::Variable(_, _) => node.clone(),
            
            // Operazioni binarie
            Node::Sum(left, right) => self.simplify_sum(left, right),
            Node::Sub(left, right) => self.simplify_sub(left, right),
            Node::Mul(left, right) => self.simplify_mul(left, right),
            Node::Div(left, right) => self.simplify_div(left, right),
            Node::Pow(left, right) => self.simplify_pow(left, right),
            Node::Min(left, right) => self.simplify_min(left, right),
            Node::Max(left, right) => self.simplify_max(left, right),
            
            // Operazioni unarie
            Node::Sin(child) => self.simplify_sin(child),
            Node::Cos(child) => self.simplify_cos(child),
            Node::Exp(child) => self.simplify_exp(child),
            Node::Log(child) => self.simplify_log(child),
            Node::Sqrt(child) => self.simplify_sqrt(child),
            Node::Abs(child) => self.simplify_abs(child),
        }
    }

    /// Semplifica operazioni di somma
    fn simplify_sum(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // x + 0 → x
            (expr, Node::Constant(0.0)) => expr.clone(),
            (Node::Constant(0.0), expr) => expr.clone(),
            
            // Raccolta termini costanti: c1 + c2 → c1+c2
            (Node::Constant(a), Node::Constant(b)) => Node::Constant(a + b),
            
            // x + x → 2*x (se aggressive)
            (expr1, expr2) if self.aggressive && self.nodes_equal(expr1, expr2) => {
                Node::Mul(
                    NodeBox::new(Node::Constant(2.0)),
                    NodeBox::new(expr1.clone())
                )
            },
            
            // Altrimenti ricostruisci con i figli semplificati
            _ => Node::Sum(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni di sottrazione
    fn simplify_sub(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // x - 0 → x
            (expr, Node::Constant(0.0)) => expr.clone(),
            
            // 0 - x → -x (convertiamo in -1 * x)
            (Node::Constant(0.0), expr) => {
                Node::Mul(
                    NodeBox::new(Node::Constant(-1.0)),
                    NodeBox::new(expr.clone())
                )
            },
            
            // Termini costanti: c1 - c2 → c1-c2
            (Node::Constant(a), Node::Constant(b)) => Node::Constant(a - b),
            
            // x - x → 0 (se aggressive)
            (expr1, expr2) if self.aggressive && self.nodes_equal(expr1, expr2) => {
                Node::Constant(0.0)
            },
            
            _ => Node::Sub(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni di moltiplicazione
    fn simplify_mul(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // x * 0 → 0 (operatore assorbente)
            (_, Node::Constant(0.0)) | (Node::Constant(0.0), _) => Node::Constant(0.0),
            
            // x * 1 → x (identità neutra)
            (expr, Node::Constant(1.0)) => expr.clone(),
            (Node::Constant(1.0), expr) => expr.clone(),
            
            // Termini costanti: c1 * c2 → c1*c2
            (Node::Constant(a), Node::Constant(b)) => Node::Constant(a * b),
            
            _ => Node::Mul(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni di divisione
    fn simplify_div(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // 0 / x → 0 (operatore assorbente, se x ≠ 0)
            (Node::Constant(0.0), Node::Constant(b)) if *b != 0.0 => Node::Constant(0.0),
            (Node::Constant(0.0), _) => Node::Constant(0.0), // Assumiamo x ≠ 0
            
            // x / 1 → x
            (expr, Node::Constant(1.0)) => expr.clone(),
            
            // Termini costanti: c1 / c2 → c1/c2
            (Node::Constant(a), Node::Constant(b)) if *b != 0.0 => Node::Constant(a / b),
            
            // x / x → 1 (solo se aggressive e non rischiamo divisione per 0)
            (expr1, expr2) if self.aggressive && self.nodes_equal(expr1, expr2) => {
                // Nota: questa regola potrebbe essere instabile per x=0
                Node::Constant(1.0)
            },
            
            _ => Node::Div(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni di potenza
    fn simplify_pow(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // x^0 → 1
            (_, Node::Constant(0.0)) => Node::Constant(1.0),
            
            // x^1 → x
            (expr, Node::Constant(1.0)) => expr.clone(),
            
            // 1^x → 1
            (Node::Constant(1.0), _) => Node::Constant(1.0),
            
            // 0^x → 0 (per x > 0)
            (Node::Constant(0.0), Node::Constant(b)) if *b > 0.0 => Node::Constant(0.0),
            
            // Termini costanti: c1^c2 → c1^c2
            (Node::Constant(a), Node::Constant(b)) => {
                if a.is_finite() && b.is_finite() {
                    let result = a.powf(*b);
                    if result.is_finite() {
                        Node::Constant(result)
                    } else {
                        Node::Pow(NodeBox::new(left_simp), NodeBox::new(right_simp))
                    }
                } else {
                    Node::Pow(NodeBox::new(left_simp), NodeBox::new(right_simp))
                }
            },
            
            _ => Node::Pow(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni min/max
    fn simplify_min(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // min(c1, c2) → min(c1,c2)
            (Node::Constant(a), Node::Constant(b)) => Node::Constant(a.min(*b)),
            
            // min(x, x) → x
            (expr1, expr2) if self.nodes_equal(expr1, expr2) => expr1.clone(),
            
            _ => Node::Min(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    fn simplify_max(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // max(c1, c2) → max(c1,c2)
            (Node::Constant(a), Node::Constant(b)) => Node::Constant(a.max(*b)),
            
            // max(x, x) → x
            (expr1, expr2) if self.nodes_equal(expr1, expr2) => expr1.clone(),
            
            _ => Node::Max(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica funzioni trigonometriche e trascendenti
    fn simplify_sin(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);
        
        match &child_simp {
            Node::Constant(x) => Node::Constant(x.sin()),
            _ => Node::Sin(NodeBox::new(child_simp)),
        }
    }

    fn simplify_cos(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);
        
        match &child_simp {
            Node::Constant(x) => Node::Constant(x.cos()),
            _ => Node::Cos(NodeBox::new(child_simp)),
        }
    }

    fn simplify_exp(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);
        
        match &child_simp {
            // exp(0) → 1
            Node::Constant(0.0) => Node::Constant(1.0),
            
            // exp(ln(x)) → x (funzioni inverse)
            Node::Log(inner) if self.aggressive => (**inner).clone(),
            
            Node::Constant(x) => {
                let result = x.exp();
                if result.is_finite() {
                    Node::Constant(result)
                } else {
                    Node::Exp(NodeBox::new(child_simp))
                }
            },
            
            _ => Node::Exp(NodeBox::new(child_simp)),
        }
    }

    fn simplify_log(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);
        
        match &child_simp {
            // log(1) → 0
            Node::Constant(1.0) => Node::Constant(0.0),
            
            // log(exp(x)) → x (funzioni inverse)
            Node::Exp(inner) if self.aggressive => (**inner).clone(),
            
            Node::Constant(x) if *x > 0.0 => Node::Constant(x.ln()),
            
            _ => Node::Log(NodeBox::new(child_simp)),
        }
    }

    fn simplify_sqrt(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);
        
        match &child_simp {
            Node::Constant(x) if *x >= 0.0 => Node::Constant(x.sqrt()),
            _ => Node::Sqrt(NodeBox::new(child_simp)),
        }
    }

    fn simplify_abs(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);
        
        match &child_simp {
            Node::Constant(x) => Node::Constant(x.abs()),
            
            // abs(abs(x)) → abs(x)
            Node::Abs(inner) => Node::Abs(inner.clone()),
            
            _ => Node::Abs(NodeBox::new(child_simp)),
        }
    }

    /// Verifica se due nodi sono strutturalmente uguali
    fn nodes_equal(&self, node1: &Node, node2: &Node) -> bool {
        match (node1, node2) {
            (Node::Constant(a), Node::Constant(b)) => (a - b).abs() < Fprec::EPSILON,
            (Node::Variable(i1, _), Node::Variable(i2, _)) => i1 == i2,
            
            (Node::Sum(l1, r1), Node::Sum(l2, r2)) |
            (Node::Sub(l1, r1), Node::Sub(l2, r2)) |
            (Node::Mul(l1, r1), Node::Mul(l2, r2)) |
            (Node::Div(l1, r1), Node::Div(l2, r2)) |
            (Node::Pow(l1, r1), Node::Pow(l2, r2)) |
            (Node::Min(l1, r1), Node::Min(l2, r2)) |
            (Node::Max(l1, r1), Node::Max(l2, r2)) => {
                self.nodes_equal(l1, l2) && self.nodes_equal(r1, r2)
            },
            
            (Node::Sin(c1), Node::Sin(c2)) |
            (Node::Cos(c1), Node::Cos(c2)) |
            (Node::Exp(c1), Node::Exp(c2)) |
            (Node::Log(c1), Node::Log(c2)) |
            (Node::Sqrt(c1), Node::Sqrt(c2)) |
            (Node::Abs(c1), Node::Abs(c2)) => {
                self.nodes_equal(c1, c2)
            },
            
            _ => false,
        }
    }
}

impl Default for Simplifier {
    fn default() -> Self {
        Self::new()
    }
}

/// Trait per aggiungere metodi di semplificazione ai nodi
pub trait Simplify {
    fn simplify(&self) -> Self;
    fn simplify_with(&self, simplifier: &Simplifier) -> Self;
}

impl Simplify for Node {
    fn simplify(&self) -> Self {
        let simplifier = Simplifier::default();
        simplifier.simplify(self)
    }
    
    fn simplify_with(&self, simplifier: &Simplifier) -> Self {
        simplifier.simplify(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_simplification() {
        let simplifier = Simplifier::new().with_aggressive(true);
        
        // x + 0 → x
        let node = Node::Sum(
            NodeBox::new(Node::Variable(0, Some("x".to_string()))),
            NodeBox::new(Node::Constant(0.0))
        );
        let simplified = simplifier.simplify(&node);
        assert!(matches!(simplified, Node::Variable(0, _)));
        
        // 3 + 4 → 7
        let node = Node::Sum(
            NodeBox::new(Node::Constant(3.0)),
            NodeBox::new(Node::Constant(4.0))
        );
        let simplified = simplifier.simplify(&node);
        assert!(matches!(simplified, Node::Constant(7.0)));

        // x + x → 2x
        let node = Node::Sum(
            NodeBox::new(Node::Variable(0, Some("x".to_string()))),
            NodeBox::new(Node::Variable(0, Some("x".to_string())))
        );
        let simplified = simplifier.simplify(&node);
        match &simplified {
            Node::Mul(left, right) => {
                // Dovrebbe essere 2*x o x*2
                let is_correct = match (left.as_ref(), right.as_ref()) {
                    (Node::Constant(2.0), Node::Variable(0, _)) => true,
                    (Node::Variable(0, _), Node::Constant(2.0)) => true,
                    _ => false,
                };
                assert!(is_correct, "Expected 2*x or x*2, got: {}", simplified.clone().describe());
            },
            _ => panic!("Expected multiplication, got: {}", simplified.clone().describe()),
        }

    }
    
    #[test]
    fn test_mul_simplification() {
        let simplifier = Simplifier::new();
        
        // x * 0 → 0
        let node = Node::Mul(
            NodeBox::new(Node::Variable(0, Some("x".to_string()))),
            NodeBox::new(Node::Constant(0.0))
        );
        let simplified = simplifier.simplify(&node);
        assert!(matches!(simplified, Node::Constant(0.0)));
        
        // x * 1 → x
        let node = Node::Mul(
            NodeBox::new(Node::Variable(0, Some("x".to_string()))),
            NodeBox::new(Node::Constant(1.0))
        );
        let simplified = simplifier.simplify(&node);
        assert!(matches!(simplified, Node::Variable(0, _)));
    }
    
    #[test]
    fn test_pow_simplification() {
        let simplifier = Simplifier::new();
        
        // x^0 → 1
        let node = Node::Pow(
            NodeBox::new(Node::Variable(0, Some("x".to_string()))),
            NodeBox::new(Node::Constant(0.0))
        );
        let simplified = simplifier.simplify(&node);
        assert!(matches!(simplified, Node::Constant(1.0)));
        
        // x^1 → x
        let node = Node::Pow(
            NodeBox::new(Node::Variable(0, Some("x".to_string()))),
            NodeBox::new(Node::Constant(1.0))
        );
        let simplified = simplifier.simplify(&node);
        assert!(matches!(simplified, Node::Variable(0, _)));
    }
}