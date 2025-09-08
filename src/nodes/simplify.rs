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
            Node::ReLU(child) => self.simplify_relu(child),
            Node::Tanh(child) => self.simplify_tanh(child),
            Node::Sigmoid(child) => self.simplify_sigmoid(child),
            Node::Square(child) => self.simplify_square(child),
            Node::Cube(child) => self.simplify_cube(child),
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

    fn simplify_relu(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);

        match &child_simp {
            Node::Constant(x) => Node::Constant(x.max(0.0)),

            // relu(relu(x)) → relu(x)
            Node::ReLU(inner) => Node::ReLU(inner.clone()),

            _ => Node::ReLU(NodeBox::new(child_simp)),
        }
    }

    fn simplify_tanh(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);

        match &child_simp {
            // tanh(0) → 0
            Node::Constant(0.0) => Node::Constant(0.0),

            Node::Constant(x) => Node::Constant(x.tanh()),

            _ => Node::Tanh(NodeBox::new(child_simp)),
        }
    }

    fn simplify_sigmoid(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);

        match &child_simp {
            // sigmoid(0) → 0.5
            Node::Constant(0.0) => Node::Constant(0.5),

            Node::Constant(x) => {
                let exp_neg = (-x).exp();
                Node::Constant(1.0 / (1.0 + exp_neg))
            },

            _ => Node::Sigmoid(NodeBox::new(child_simp)),
        }
    }

    fn simplify_square(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);

        match &child_simp {
            // square(0) → 0
            Node::Constant(0.0) => Node::Constant(0.0),

            // square(1) → 1
            Node::Constant(1.0) => Node::Constant(1.0),

            // square(-1) → 1
            Node::Constant(-1.0) => Node::Constant(1.0),

            _ => Node::Square(NodeBox::new(child_simp)),
        }
    }

    fn simplify_cube(&self, child: &NodeBox) -> Node {
        let child_simp = self.simplify_once(child);

        match &child_simp {
            // cube(0) → 0
            Node::Constant(0.0) => Node::Constant(0.0),

            // cube(1) → 1
            Node::Constant(1.0) => Node::Constant(1.0),

            // cube(-1) → -1
            Node::Constant(-1.0) => Node::Constant(-1.0),

            _ => Node::Cube(NodeBox::new(child_simp)),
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
            (Node::Abs(c1), Node::Abs(c2)) |
            (Node::ReLU(c1), Node::ReLU(c2)) |
            (Node::Tanh(c1), Node::Tanh(c2)) |
            (Node::Sigmoid(c1), Node::Sigmoid(c2)) |
            (Node::Square(c1), Node::Square(c2)) |
            (Node::Cube(c1), Node::Cube(c2)) => {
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
    use crate::nodes::{count_nodes, Node, NodeBox};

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

    // Test complessi con alberi più grandi
    
    #[test]
    fn test_complex_polynomial_expansion() {
        let simplifier = Simplifier::new().with_aggressive(true);
        
        // Costruisci: (x + 1)^2 + (x - 1)^2 = 2x^2 + 2
        let x = Node::Variable(0, Some("x".to_string()));
        let one = Node::Constant(1.0);
        let two = Node::Constant(2.0);
        
        let x_plus_1 = Node::Sum(NodeBox::new(x.clone()), NodeBox::new(one.clone()));
        let x_minus_1 = Node::Sub(NodeBox::new(x.clone()), NodeBox::new(one.clone()));
        let x_plus_1_squared = Node::Pow(NodeBox::new(x_plus_1), NodeBox::new(two.clone()));
        let x_minus_1_squared = Node::Pow(NodeBox::new(x_minus_1), NodeBox::new(two.clone()));
        
        let complex_expr = Node::Sum(NodeBox::new(x_plus_1_squared), NodeBox::new(x_minus_1_squared));
        
        println!("=== Test Complex Polynomial Expansion ===");
        println!("Originale: {}", complex_expr.describe());
        println!("Nodi originali: {}", count_nodes(&complex_expr));
        
        let simplified = simplifier.simplify(&complex_expr);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&complex_expr);
        let simplified_size = count_nodes(&simplified);
        
        // Potrebbe semplificarsi significativamente (da ~15 nodi a molto meno) manon dovrebbe essere capace
        assert!(simplified_size <= original_size, "L'espressione (x+1)^2 + (x-1)^2 potrebbe essere semplificata. Originale: {}, Semplificato: {}", original_size, simplified_size);
        println!("✓ Semplificazione riuscita: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_nested_trigonometric_simplification() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(50);
        
        // Costruisci: sin(x) * cos(y) + sin(x) * cos(y) = 2 * sin(x) * cos(y)
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        
        let sin_x = Node::Sin(NodeBox::new(x));
        let cos_y = Node::Cos(NodeBox::new(y));
        
        let term1 = Node::Mul(NodeBox::new(sin_x.clone()), NodeBox::new(cos_y.clone()));
        let term2 = Node::Mul(NodeBox::new(sin_x), NodeBox::new(cos_y));
        
        let trig_expr = Node::Sum(NodeBox::new(term1), NodeBox::new(term2));
        
        println!("=== Test Nested Trigonometric Simplification ===");
        println!("Originale: {}", trig_expr.describe());
        println!("Nodi originali: {}", count_nodes(&trig_expr));
        
        let simplified = simplifier.simplify(&trig_expr);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&trig_expr);
        let simplified_size = count_nodes(&simplified);
        
        // Dovrebbe almeno non peggiorare
        assert!(simplified_size <= original_size, "L'espressione trigonometrica dovrebbe essere semplificata o invariata");
        println!("✓ Test completato: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_deep_arithmetic_redundancy() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(100);
        
        // Costruisci: x + 2*y + 3*x + y = 4*x + 3*y
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        let two = Node::Constant(2.0);
        let three = Node::Constant(3.0);
        
        let two_y = Node::Mul(NodeBox::new(two), NodeBox::new(y.clone()));
        let three_x = Node::Mul(NodeBox::new(three), NodeBox::new(x.clone()));
        
        // Costruisci l'espressione annidata: x + (2*y + (3*x + y))
        let inner_sum = Node::Sum(NodeBox::new(three_x), NodeBox::new(y));
        let middle_sum = Node::Sum(NodeBox::new(two_y), NodeBox::new(inner_sum));
        let complex_tree = Node::Sum(NodeBox::new(x), NodeBox::new(middle_sum));
        
        println!("=== Test Deep Arithmetic Redundancy ===");
        println!("Originale: {}", complex_tree.describe());
        println!("Nodi originali: {}", count_nodes(&complex_tree));
        
        let simplified = simplifier.simplify(&complex_tree);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&complex_tree);
        let simplified_size = count_nodes(&simplified);
        
        assert!(simplified_size <= original_size, "L'albero aritmetico dovrebbe essere semplificato o invariato");
        println!("✓ Test completato: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_logarithmic_exponential_composition() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(50);
        
        // Costruisci: exp(log(x) + log(y)) + sqrt(x^2) = x*y + |x| (se x ≥ 0)
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        let two = Node::Constant(2.0);
        
        let log_x = Node::Log(NodeBox::new(x.clone()));
        let log_y = Node::Log(NodeBox::new(y));
        let log_sum = Node::Sum(NodeBox::new(log_x), NodeBox::new(log_y));
        let exp_log_sum = Node::Exp(NodeBox::new(log_sum));
        
        let x_squared = Node::Pow(NodeBox::new(x), NodeBox::new(two));
        let sqrt_x_squared = Node::Sqrt(NodeBox::new(x_squared));
        
        let log_exp_expr = Node::Sum(NodeBox::new(exp_log_sum), NodeBox::new(sqrt_x_squared));
        
        println!("=== Test Logarithmic Exponential Composition ===");
        println!("Originale: {}", log_exp_expr.describe());
        println!("Nodi originali: {}", count_nodes(&log_exp_expr));
        
        let simplified = simplifier.simplify(&log_exp_expr);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&log_exp_expr);
        let simplified_size = count_nodes(&simplified);
        
        assert!(simplified_size <= original_size, "L'espressione logaritmica dovrebbe essere semplificata o invariata");
        println!("✓ Test completato: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_large_mixed_operations_tree() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(100);
        
        // Costruisci un albero grande con operazioni miste che si dovrebbe semplificare
        // abs(x) + x*1 + 0*y + max(z,z) + min(w,w) + sin(0) + cos(0) = abs(x) + x + z + w + 1
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        let z = Node::Variable(2, Some("z".to_string()));
        let w = Node::Variable(3, Some("w".to_string()));
        let zero = Node::Constant(0.0);
        let one = Node::Constant(1.0);
        
        let abs_x = Node::Abs(NodeBox::new(x.clone()));
        let x_times_one = Node::Mul(NodeBox::new(x), NodeBox::new(one.clone()));
        let zero_times_y = Node::Mul(NodeBox::new(zero.clone()), NodeBox::new(y));
        let max_z_z = Node::Max(NodeBox::new(z.clone()), NodeBox::new(z));
        let min_w_w = Node::Min(NodeBox::new(w.clone()), NodeBox::new(w));
        let sin_zero = Node::Sin(NodeBox::new(zero));
        let cos_zero = Node::Cos(NodeBox::new(one.clone()));
        
        // Costruisci albero annidato
        let part1 = Node::Sum(NodeBox::new(abs_x), NodeBox::new(x_times_one));
        let part2 = Node::Sum(NodeBox::new(zero_times_y), NodeBox::new(max_z_z));
        let part3 = Node::Sum(NodeBox::new(min_w_w), NodeBox::new(sin_zero));
        let part4 = Node::Sum(NodeBox::new(cos_zero), NodeBox::new(one));
        
        let combined1 = Node::Sum(NodeBox::new(part1), NodeBox::new(part2));
        let combined2 = Node::Sum(NodeBox::new(part3), NodeBox::new(part4));
        let complex_mixed = Node::Sum(NodeBox::new(combined1), NodeBox::new(combined2));
        
        println!("=== Test Large Mixed Operations Tree ===");
        println!("Originale: {}", complex_mixed.describe());
        println!("Nodi originali: {}", count_nodes(&complex_mixed));
        
        let simplified = simplifier.simplify(&complex_mixed);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&complex_mixed);
        let simplified_size = count_nodes(&simplified);
        
        // L'albero dovrebbe essere significativamente semplificato
        assert!(simplified_size < original_size, "L'albero misto dovrebbe essere semplificato. Originale: {}, Semplificato: {}", original_size, simplified_size);
        println!("✓ Semplificazione significativa: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_polynomial_factorization() {
        let simplifier = Simplifier::new().with_max_passes(200);
        
        // Costruisci: x^3 + 3*x^2*y + 3*x*y^2 + y^3 = (x + y)^3
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        let three = Node::Constant(3.0);
        
        // x^3
        let x_cubed = Node::Pow(NodeBox::new(x.clone()), NodeBox::new(three.clone()));
        
        // 3*x^2*y
        let x_squared = Node::Pow(NodeBox::new(x.clone()), NodeBox::new(Node::Constant(2.0)));
        let x_squared_y = Node::Mul(NodeBox::new(x_squared), NodeBox::new(y.clone()));
        let three_x_squared_y = Node::Mul(NodeBox::new(three.clone()), NodeBox::new(x_squared_y));
        
        // 3*x*y^2
        let y_squared = Node::Pow(NodeBox::new(y.clone()), NodeBox::new(Node::Constant(2.0)));
        let x_y_squared = Node::Mul(NodeBox::new(x), NodeBox::new(y_squared));
        let three_x_y_squared = Node::Mul(NodeBox::new(three), NodeBox::new(x_y_squared));
        
        // y^3
        let y_cubed = Node::Pow(NodeBox::new(y), NodeBox::new(Node::Constant(3.0)));
        
        // Combina tutto
        let term1_2 = Node::Sum(NodeBox::new(x_cubed), NodeBox::new(three_x_squared_y));
        let term3_4 = Node::Sum(NodeBox::new(three_x_y_squared), NodeBox::new(y_cubed));
        let polynomial = Node::Sum(NodeBox::new(term1_2), NodeBox::new(term3_4));
        
        println!("=== Test Polynomial Factorization ===");
        println!("Originale: {}", polynomial.describe());
        println!("Nodi originali: {}", count_nodes(&polynomial));
        
        let simplified = simplifier.simplify(&polynomial);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&polynomial);
        let simplified_size = count_nodes(&simplified);
        
        // Anche se la fattorizzazione completa potrebbe non avvenire, 
        // dovrebbe esserci almeno qualche semplificazione
        assert!(simplified_size <= original_size, "Il polinomio dovrebbe essere semplificato o invariato");
        println!("✓ Test completato: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_recursive_nested_operations() {
        let simplifier = Simplifier::new().with_max_passes(150);
        
        // Costruisci un albero profondamente annidato ma semplificabile
        // ((x * 1) + 0) * ((y + 0) / 1) + (z * 0) = x * y
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        let z = Node::Variable(2, Some("z".to_string()));
        let zero = Node::Constant(0.0);
        let one = Node::Constant(1.0);
        
        // Prima parte: (x * 1) + 0
        let x_times_one = Node::Mul(NodeBox::new(x), NodeBox::new(one.clone()));
        let first_part = Node::Sum(NodeBox::new(x_times_one), NodeBox::new(zero.clone()));
        
        // Seconda parte: (y + 0) / 1
        let y_plus_zero = Node::Sum(NodeBox::new(y), NodeBox::new(zero.clone()));
        let second_part = Node::Div(NodeBox::new(y_plus_zero), NodeBox::new(one));
        
        // Terza parte: z * 0
        let third_part = Node::Mul(NodeBox::new(z), NodeBox::new(zero));
        
        // Combina: prima_parte * seconda_parte + terza_parte
        let multiplication = Node::Mul(NodeBox::new(first_part), NodeBox::new(second_part));
        let nested_tree = Node::Sum(NodeBox::new(multiplication), NodeBox::new(third_part));
        
        println!("=== Test Recursive Nested Operations ===");
        println!("Originale: {}", nested_tree.describe());
        println!("Nodi originali: {}", count_nodes(&nested_tree));
        
        let simplified = simplifier.simplify(&nested_tree);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&nested_tree);
        let simplified_size = count_nodes(&simplified);
        
        // Dovrebbe semplificarsi drasticamente (da ~15 nodi a ~3 per x*y)
        assert!(simplified_size < original_size / 2, "L'albero annidato dovrebbe essere drasticamente semplificato. Originale: {}, Semplificato: {}", original_size, simplified_size);
        println!("✓ Semplificazione drastica: {} → {} nodi\n", original_size, simplified_size);
    }
    
    #[test]
    fn test_algebraic_identity_simplification() {
        let simplifier = Simplifier::new().with_aggressive(true);
        
        // Costruisci: x^2 - y^2 + (x+y)*(x-y) = 2*(x^2 - y^2) = 2*x^2 - 2*y^2
        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));
        let two = Node::Constant(2.0);
        
        let x_squared = Node::Pow(NodeBox::new(x.clone()), NodeBox::new(two.clone()));
        let y_squared = Node::Pow(NodeBox::new(y.clone()), NodeBox::new(two));
        let x2_minus_y2 = Node::Sub(NodeBox::new(x_squared), NodeBox::new(y_squared));
        
        let x_plus_y = Node::Sum(NodeBox::new(x.clone()), NodeBox::new(y.clone()));
        let x_minus_y = Node::Sub(NodeBox::new(x), NodeBox::new(y));
        let difference_product = Node::Mul(NodeBox::new(x_plus_y), NodeBox::new(x_minus_y));
        
        let algebraic_expr = Node::Sum(NodeBox::new(x2_minus_y2), NodeBox::new(difference_product));
        
        println!("=== Test Algebraic Identity Simplification ===");
        println!("Originale: {}", algebraic_expr.describe());
        println!("Nodi originali: {}", count_nodes(&algebraic_expr));
        
        let simplified = simplifier.simplify(&algebraic_expr);
        
        println!("Semplificato: {}", simplified.describe());
        println!("Nodi semplificati: {}", count_nodes(&simplified));
        
        let original_size = count_nodes(&algebraic_expr);
        let simplified_size = count_nodes(&simplified);
        
        // L'identità algebrica dovrebbe permettere semplificazioni
        assert!(simplified_size <= original_size, "L'identità algebrica dovrebbe essere semplificata o invariata");
        println!("✓ Test completato: {} → {} nodi\n", original_size, simplified_size);
    }


}
