use std::cmp::Ordering;
use crate::nodes::{count_nodes, Node, NodeBox};

/// Struct per gestire la semplificazione di espressioni simboliche
pub(crate) struct Simplifier {
    /// Numero massimo di passate di semplificazione
    max_passes: usize,
    /// Abilita le regole più aggressive (che potrebbero essere instabili)
    aggressive: bool,

}

impl Simplifier {
    /// Creates a simplifier with a ten-pass limit and aggressive rules disabled.
    pub(crate) fn new() -> Self {
        Self {
            max_passes: 10,
            aggressive: false,
        }
    }

    /// Sets the maximum number of simplification passes per expression.
    pub(crate) fn with_max_passes(mut self, passes: usize) -> Self {
        self.max_passes = passes;
        self
    }

    /// Enables or disables additional rewrites that can change numerical behavior.
    pub(crate) fn with_aggressive(mut self, aggressive: bool) -> Self {
        self.aggressive = aggressive;
        self
    }

    fn is_symbolic_zero(value: f32) -> bool {
        value == 0.0
    }

    fn is_symbolic_one(value: f32) -> bool {
        value == 1.0
    }

    fn is_safe_constant_divisor(value: f32) -> bool {
        value.abs() >= f32::EPSILON
    }

    fn is_safe_self_cancellation_operand(&self, node: &Node) -> bool {
        match node {
            Node::Constant(value) => value.is_finite(),
            Node::Variable(_, _) => true,
            _ => false,
        }
    }

    /// Semplifica un albero applicando le regole di algebra simbolica
    pub(crate) fn simplify(&self, node: &Node) -> Node {
        let mut current = node.clone();
        let mut best_node = current.clone();
        let mut min_size = count_nodes(&current);

        for _ in 0..self.max_passes {
            let simplified = self.simplify_once(&current);
            let new_size = count_nodes(&simplified);
            if new_size < min_size {
                min_size = new_size;
                best_node = simplified.clone();
            } else if new_size == min_size {
                best_node = simplified.clone();
            }
            if self.nodes_equal(&current, &simplified) {
                break; // Nessun cambiamento, fermiamo qui
            }
            current = simplified;
        }
        let final_size = count_nodes(&current);
        if final_size > min_size {
            return best_node;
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

    fn collect_sum_terms(&self, node: &Node, terms: &mut Vec<Node>) {
        match node {
            Node::Sum(l, r) => {
                self.collect_sum_terms(l, terms);
                self.collect_sum_terms(r, terms);
            }
            _ => terms.push(node.clone()),
        }
    }

    fn collect_mul_terms(&self, node: &Node, terms: &mut Vec<Node>) {
        match node {
            Node::Mul(l, r) => {
                self.collect_mul_terms(l, terms);
                self.collect_mul_terms(r, terms);
            }
            _ => terms.push(node.clone()),
        }
    }

    /// Semplifica operazioni di somma
    fn simplify_sum(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);

        // 1. Appiattisci: raccogli tutti i termini di somme annidate
        let mut terms = Vec::new();
        self.collect_sum_terms(&left_simp, &mut terms);
        self.collect_sum_terms(&right_simp, &mut terms);

        // 2. Separa costanti pure e prepara termini lineari (coeff, base)
        // Es: x + 2*x + 5 -> Costanti: [5], Termini: [(1.0, x), (2.0, x)]
        let (constants, mut linear_terms): (Vec<f32>, Vec<(f32, Node)>) = terms.into_iter().fold(
            (Vec::new(), Vec::new()),
            |(mut c, mut t), node| {
                match node {
                    Node::Constant(val) => c.push(val),
                    _ => {
                        // Se aggressive, decomponiamo i coefficienti (es. 2*x -> (2, x))
                        // Altrimenti trattiamo il nodo come unitario (1, node)
                        if self.aggressive {
                            let (coeff, base) = self.extract_coefficient(&node);
                            t.push((coeff, base));
                        } else {
                            t.push((1.0, node));
                        }
                    }
                }
                (c, t)
            }
        );

        // 3. Combina le costanti
        let sum_const: f32 = constants.iter().sum();

        // 4. Ordina i termini per base (Canonicizzazione Commutativa)
        linear_terms.sort_by(|(_, base_a), (_, base_b)| self.compare_nodes(base_a, base_b));

        // 5. Raggruppa termini con la stessa base sommando i coefficienti
        let mut grouped_nodes = Vec::new();
        if !linear_terms.is_empty() {
            let (mut curr_coeff, mut curr_base) = linear_terms[0].clone();

            for (coeff, base) in linear_terms.into_iter().skip(1) {
                if self.nodes_equal(&curr_base, &base) {
                    curr_coeff += coeff;
                } else {
                    self.push_sum_term(&mut grouped_nodes, curr_coeff, curr_base);
                    curr_coeff = coeff;
                    curr_base = base;
                }
            }
            self.push_sum_term(&mut grouped_nodes, curr_coeff, curr_base);
        }

        // 6. Ricostruisci l'albero
        // Se non ci sono termini variabili, ritorna la costante
        if grouped_nodes.is_empty() {
            return Node::Constant(sum_const);
        }

        // Se la costante è zero, non la includiamo a meno che non sia l'unico termine
        let mut result;
        let start_idx;

        if !Self::is_symbolic_zero(sum_const) {
            result = Node::Sum(NodeBox::new(Node::Constant(sum_const)), NodeBox::new(grouped_nodes[0].clone()));
            start_idx = 1;
        } else {
            result = grouped_nodes[0].clone();
            start_idx = 1;
        }

        for term in grouped_nodes.iter().skip(start_idx) {
            result = Node::Sum(NodeBox::new(result), NodeBox::new(term.clone()));
        }

        result
    }

    fn extract_coefficient(&self, node: &Node) -> (f32, Node) {
        match node {
            Node::Mul(l, r) => {
                match (l.as_ref(), r.as_ref()) {
                    (Node::Constant(c), base) => (*c, base.clone()),
                    (base, Node::Constant(c)) => (*c, base.clone()),
                    _ => (1.0, node.clone())
                }
            },
            _ => (1.0, node.clone())
        }
    }

    fn push_sum_term(&self, terms: &mut Vec<Node>, coeff: f32, base: Node) {
        if Self::is_symbolic_zero(coeff) {
            // 0 * x -> 0 (ignorato nella somma)
            return;
        } else if Self::is_symbolic_one(coeff) {
            // 1 * x -> x
            terms.push(base);
        } else {
            // c * x
            terms.push(Node::Mul(
                NodeBox::new(Node::Constant(coeff)),
                NodeBox::new(base)
            ));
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
            (expr1, expr2)
                if self.aggressive
                    && self.nodes_equal(expr1, expr2)
                    && self.is_safe_self_cancellation_operand(expr1) =>
            {
                Node::Constant(0.0)
            },
            
            _ => Node::Sub(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni di moltiplicazione con canonicizzazione
    fn simplify_mul(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);

        // 1. Appiattisci
        let mut terms = Vec::new();
        self.collect_mul_terms(&left_simp, &mut terms);
        self.collect_mul_terms(&right_simp, &mut terms);

        // 2. Separa costanti e prepara termini potenza (exponent, base)
        // Es: x * x^2 * 3 -> Costanti: [3], Termini: [(1.0, x), (2.0, x)]
        let (constants, mut power_terms): (Vec<f32>, Vec<(f32, Node)>) = terms.into_iter().fold(
            (Vec::new(), Vec::new()),
            |(mut c, mut t), node| {
                match node {
                    Node::Constant(val) => c.push(val),
                    _ => {
                        if self.aggressive {
                            let (exp, base) = self.extract_exponent(&node);
                            t.push((exp, base));
                        } else {
                            t.push((1.0, node));
                        }
                    }
                }
                (c, t)
            }
        );

        // 3. Moltiplica le costanti
        let mul_const: f32 = constants.iter().product();
        if Self::is_symbolic_zero(mul_const) {
            return Node::Constant(0.0); // Zero assorbente
        }
        let has_explicit_constants = !constants.is_empty();

        // 4. Ordina per base
        power_terms.sort_by(|(_, base_a), (_, base_b)| self.compare_nodes(base_a, base_b));

        // 5. Raggruppa sommando gli esponenti
        let mut grouped_nodes = Vec::new();
        if !power_terms.is_empty() {
            let (mut curr_exp, mut curr_base) = power_terms[0].clone();

            for (exp, base) in power_terms.into_iter().skip(1) {
                if self.nodes_equal(&curr_base, &base) {
                    curr_exp += exp;
                } else {
                    self.push_mul_term(&mut grouped_nodes, curr_exp, curr_base);
                    curr_exp = exp;
                    curr_base = base;
                }
            }
            self.push_mul_term(&mut grouped_nodes, curr_exp, curr_base);
        }

        // 6. Ricostruisci
        if grouped_nodes.is_empty() {
            return Node::Constant(mul_const);
        }

        let mut result;

        if !Self::is_symbolic_one(mul_const) {
            result = Node::Mul(NodeBox::new(Node::Constant(mul_const)), NodeBox::new(grouped_nodes[0].clone()));
        } else if grouped_nodes.len() == 0 && has_explicit_constants {
            return Node::Constant(1.0);
        } else {
            result = grouped_nodes[0].clone();
        }

        for term in grouped_nodes.iter().skip(1) {
            result = Node::Mul(NodeBox::new(result), NodeBox::new(term.clone()));
        }

        result
    }

    fn extract_exponent(&self, node: &Node) -> (f32, Node) {
        match node {
            Node::Pow(base, exp) => {
                match exp.as_ref() {
                    Node::Constant(c) => (*c, *base.clone()),
                    _ => (1.0, node.clone())
                }
            },
            _ => (1.0, node.clone())
        }
    }

    fn push_mul_term(&self, terms: &mut Vec<Node>, exp: f32, base: Node) {
        if Self::is_symbolic_zero(exp) {
            // x^0 -> 1 (ignorato nel prodotto)
            return;
        } else if Self::is_symbolic_one(exp) {
            // x^1 -> x
            terms.push(base);
        } else {
            // x^c
            terms.push(Node::Pow(
                NodeBox::new(base),
                NodeBox::new(Node::Constant(exp))
            ));
        }
    }

    /// Semplifica operazioni di divisione
    fn simplify_div(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // 0 / x → 0 (operatore assorbente, se x ≠ 0)
            (Node::Constant(0.0), Node::Constant(b)) if Self::is_safe_constant_divisor(*b) => {
                Node::Constant(0.0)
            }
            
            // x / 1 → x
            (expr, Node::Constant(1.0)) => expr.clone(),
            
            // Termini costanti: c1 / c2 → c1/c2
            (Node::Constant(a), Node::Constant(b)) if Self::is_safe_constant_divisor(*b) => {
                Node::Constant(a / b)
            }
            
            _ => Node::Div(NodeBox::new(left_simp), NodeBox::new(right_simp)),
        }
    }

    /// Semplifica operazioni di potenza
    fn simplify_pow(&self, left: &NodeBox, right: &NodeBox) -> Node {
        let left_simp = self.simplify_once(left);
        let right_simp = self.simplify_once(right);
        
        match (&left_simp, &right_simp) {
            // 0^0 resta simbolico: senza un contratto esplicito evitiamo il folding
            (Node::Constant(0.0), Node::Constant(0.0)) => {
                Node::Pow(NodeBox::new(left_simp), NodeBox::new(right_simp))
            }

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

            _ => {
                if self.compare_nodes(&left_simp, &right_simp) == Ordering::Greater {
                    Node::Min(NodeBox::new(right_simp), NodeBox::new(left_simp))
                } else {
                    Node::Min(NodeBox::new(left_simp), NodeBox::new(right_simp))
                }
            }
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

            _ => {
                if self.compare_nodes(&left_simp, &right_simp) == Ordering::Greater {
                    Node::Max(NodeBox::new(right_simp), NodeBox::new(left_simp))
                } else {
                    Node::Max(NodeBox::new(left_simp), NodeBox::new(right_simp))
                }
            }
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
            Node::Constant(x) if x.is_finite() => {
                let result = x * x;
                if result.is_finite() {
                    Node::Constant(result)
                } else {
                    Node::Square(NodeBox::new(child_simp))
                }
            }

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
            Node::Constant(x) if x.is_finite() => {
                let result = x * x * x;
                if result.is_finite() {
                    Node::Constant(result)
                } else {
                    Node::Cube(NodeBox::new(child_simp))
                }
            }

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
            (Node::Constant(a), Node::Constant(b)) => (a - b).abs() < f32::EPSILON,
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

    fn compare_nodes(&self, a: &Node, b: &Node) -> Ordering {
        let rank_a = self.node_rank(a);
        let rank_b = self.node_rank(b);

        if rank_a != rank_b {
            return rank_a.cmp(&rank_b);
        }

        match (a, b) {
            (Node::Constant(ca), Node::Constant(cb)) => ca
                .partial_cmp(cb)
                .unwrap_or_else(|| ca.to_bits().cmp(&cb.to_bits())),
            (Node::Variable(idx_a, _), Node::Variable(idx_b, _)) => idx_a.cmp(idx_b),

            (Node::Sum(left_a, right_a), Node::Sum(left_b, right_b))
            | (Node::Sub(left_a, right_a), Node::Sub(left_b, right_b))
            | (Node::Mul(left_a, right_a), Node::Mul(left_b, right_b))
            | (Node::Div(left_a, right_a), Node::Div(left_b, right_b))
            | (Node::Pow(left_a, right_a), Node::Pow(left_b, right_b))
            | (Node::Min(left_a, right_a), Node::Min(left_b, right_b))
            | (Node::Max(left_a, right_a), Node::Max(left_b, right_b)) => {
                let left_cmp = self.compare_nodes(left_a, left_b);
                if left_cmp != Ordering::Equal {
                    left_cmp
                } else {
                    self.compare_nodes(right_a, right_b)
                }
            }

            (Node::Sin(child_a), Node::Sin(child_b))
            | (Node::Cos(child_a), Node::Cos(child_b))
            | (Node::Exp(child_a), Node::Exp(child_b))
            | (Node::Log(child_a), Node::Log(child_b))
            | (Node::Sqrt(child_a), Node::Sqrt(child_b))
            | (Node::Abs(child_a), Node::Abs(child_b))
            | (Node::ReLU(child_a), Node::ReLU(child_b))
            | (Node::Tanh(child_a), Node::Tanh(child_b))
            | (Node::Sigmoid(child_a), Node::Sigmoid(child_b))
            | (Node::Square(child_a), Node::Square(child_b))
            | (Node::Cube(child_a), Node::Cube(child_b)) => self.compare_nodes(child_a, child_b),

            _ => Ordering::Equal,
        }
    }

    fn node_rank(&self, node: &Node) -> u8 {
        match node {
            Node::Constant(_) => 0,
            Node::Variable(_, _) => 1,
            Node::Sum(_, _) => 2,
            Node::Sub(_, _) => 3,
            Node::Mul(_, _) => 4,
            Node::Div(_, _) => 5,
            Node::Pow(_, _) => 6,
            Node::Min(_, _) => 7,
            Node::Max(_, _) => 8,
            Node::Cos(_) => 9,
            Node::Sin(_) => 10,
            Node::Exp(_) => 11,
            Node::Log(_) => 12,
            Node::Sqrt(_) => 13,
            Node::Abs(_) => 14,
            Node::ReLU(_) => 15,
            Node::Tanh(_) => 16,
            Node::Sigmoid(_) => 17,
            Node::Square(_) => 18,
            Node::Cube(_) => 19,
        }
    }
}

impl Default for Simplifier {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::{count_nodes, Node, NodeBox};

    fn variable(index: usize, name: &str) -> Node {
        Node::Variable(index, Some(name.to_string()))
    }

    fn assert_constant(node: &Node, expected: f32) {
        match node {
            Node::Constant(value) => {
                assert!(
                    (value - expected).abs() < 1e-4,
                    "Expected constant {}, got {}",
                    expected,
                    value
                );
            }
            _ => panic!("Expected constant {}, got {}", expected, node.describe()),
        }
    }

    fn assert_same_tree(simplifier: &Simplifier, actual: &Node, expected: &Node) {
        assert!(
            simplifier.nodes_equal(actual, expected),
            "Expected {}, got {}",
            expected.describe(),
            actual.describe()
        );
    }

    fn count_matching(node: &Node, predicate: &impl Fn(&Node) -> bool) -> usize {
        let here = usize::from(predicate(node));

        here + match node {
            Node::Constant(_) | Node::Variable(_, _) => 0,
            Node::Sum(left, right)
            | Node::Sub(left, right)
            | Node::Mul(left, right)
            | Node::Div(left, right)
            | Node::Pow(left, right)
            | Node::Min(left, right)
            | Node::Max(left, right) => {
                count_matching(left, predicate) + count_matching(right, predicate)
            }
            Node::Sin(child)
            | Node::Cos(child)
            | Node::Exp(child)
            | Node::Log(child)
            | Node::Sqrt(child)
            | Node::Abs(child)
            | Node::ReLU(child)
            | Node::Tanh(child)
            | Node::Sigmoid(child)
            | Node::Square(child)
            | Node::Cube(child) => count_matching(child, predicate),
        }
    }

    fn eval_without_cache(node: &Node, row: &[f32]) -> f32 {
        match node {
            Node::Constant(value) => *value,
            Node::Variable(index, _) => row[*index],
            Node::Sum(left, right) => {
                eval_without_cache(left, row) + eval_without_cache(right, row)
            }
            Node::Sub(left, right) => {
                eval_without_cache(left, row) - eval_without_cache(right, row)
            }
            Node::Mul(left, right) => {
                eval_without_cache(left, row) * eval_without_cache(right, row)
            }
            Node::Div(left, right) => {
                let denominator = eval_without_cache(right, row);
                if denominator.abs() < f32::EPSILON {
                    f32::INFINITY
                } else {
                    eval_without_cache(left, row) / denominator
                }
            }
            Node::Sin(child) => eval_without_cache(child, row).sin(),
            Node::Cos(child) => eval_without_cache(child, row).cos(),
            Node::Exp(child) => eval_without_cache(child, row).exp(),
            Node::Log(child) => {
                let value = eval_without_cache(child, row);
                if value <= 0.0 {
                    f32::NEG_INFINITY
                } else {
                    value.ln()
                }
            }
            Node::Pow(left, right) => {
                eval_without_cache(left, row).powf(eval_without_cache(right, row))
            }
            Node::Sqrt(child) => {
                let value = eval_without_cache(child, row);
                if value < 0.0 {
                    f32::NAN
                } else {
                    value.sqrt()
                }
            }
            Node::Abs(child) => eval_without_cache(child, row).abs(),
            Node::ReLU(child) => eval_without_cache(child, row).max(0.0),
            Node::Tanh(child) => eval_without_cache(child, row).tanh(),
            Node::Sigmoid(child) => {
                let value = eval_without_cache(child, row);
                1.0 / (1.0 + (-value).exp())
            }
            Node::Square(child) => {
                let value = eval_without_cache(child, row);
                value * value
            }
            Node::Cube(child) => {
                let value = eval_without_cache(child, row);
                value * value * value
            }
            Node::Min(left, right) => {
                f32::min(eval_without_cache(left, row), eval_without_cache(right, row))
            }
            Node::Max(left, right) => {
                f32::max(eval_without_cache(left, row), eval_without_cache(right, row))
            }
        }
    }

    fn assert_same_outputs(original: &Node, simplified: &Node, rows: &[Vec<f32>]) {
        for row in rows {
            let before = eval_without_cache(original, row);
            let after = eval_without_cache(simplified, row);

            if before.is_nan() {
                assert!(
                    after.is_nan(),
                    "Expected NaN preservation on row {:?}, got {}",
                    row,
                    after
                );
            } else if before.is_infinite() {
                assert!(
                    after.is_infinite() && before.is_sign_positive() == after.is_sign_positive(),
                    "Expected infinite value preservation on row {:?}, got {} instead of {}",
                    row,
                    after,
                    before
                );
            } else {
                assert!(
                    (before - after).abs() < 1e-4,
                    "Semantic mismatch on row {:?}: before={}, after={}",
                    row,
                    before,
                    after
                );
            }
        }
    }

    #[test]
    fn test_pysr_local_rewrites_reduce_to_canonical_linear_form() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(20);

        let x = variable(0, "x");
        let expr = Node::Sum(
            NodeBox::new(Node::Sum(
                NodeBox::new(x.clone()),
                NodeBox::new(Node::Mul(
                    NodeBox::new(Node::Constant(2.0)),
                    NodeBox::new(x.clone()),
                )),
            )),
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Mul(
                    NodeBox::new(Node::Constant(3.0)),
                    NodeBox::new(x.clone()),
                )),
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Constant(4.0)),
                    NodeBox::new(Node::Constant(5.0)),
                )),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let expected = Node::Sum(
            NodeBox::new(Node::Constant(9.0)),
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Constant(6.0)),
                NodeBox::new(x.clone()),
            )),
        );

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_same_outputs(&expr, &simplified, &[vec![-2.0], vec![0.0], vec![3.5]]);
    }

    #[test]
    fn test_pysr_constant_propagation_collapses_constant_subtrees() {
        let simplifier = Simplifier::new().with_max_passes(20);

        let expr = Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Constant(3.0)),
                    NodeBox::new(Node::Constant(4.0)),
                )),
                NodeBox::new(Node::Sub(
                    NodeBox::new(Node::Constant(2.0)),
                    NodeBox::new(Node::Constant(1.0)),
                )),
            )),
            NodeBox::new(Node::Sin(NodeBox::new(Node::Constant(0.0)))),
        );

        let simplified = simplifier.simplify(&expr);

        assert_constant(&simplified, 7.0);
        assert_same_outputs(&expr, &simplified, &[Vec::new()]);
    }

    #[test]
    fn test_pysr_conservative_simplification_keeps_global_polynomial_structure() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(50);

        let x = variable(0, "x");
        let expr = Node::Sum(
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Sum(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(1.0)),
                )),
                NodeBox::new(Node::Constant(2.0)),
            )),
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Sub(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(1.0)),
                )),
                NodeBox::new(Node::Constant(2.0)),
            )),
        );

        let simplified = simplifier.simplify(&expr);

        assert_eq!(count_nodes(&simplified), count_nodes(&expr));
        assert_eq!(
            count_matching(&simplified, &|node| matches!(node, Node::Pow(_, _))),
            2,
            "PySR-style simplification should keep the two local power nodes instead of expanding the identity"
        );
        assert_same_outputs(&expr, &simplified, &[vec![-2.0], vec![0.0], vec![3.0]]);
    }

    #[test]
    fn test_pysr_conservative_simplification_does_not_apply_global_log_rules() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(50);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let expr = Node::Exp(NodeBox::new(Node::Sum(
            NodeBox::new(Node::Log(NodeBox::new(x.clone()))),
            NodeBox::new(Node::Log(NodeBox::new(y.clone()))),
        )));

        let simplified = simplifier.simplify(&expr);

        assert!(matches!(simplified, Node::Exp(_)), "Expected the outer exp to remain, got {}", simplified.describe());
        assert_eq!(count_nodes(&simplified), count_nodes(&expr));
        assert_same_outputs(&expr, &simplified, &[vec![1.0, 2.0], vec![3.0, 4.0]]);
    }

    #[test]
    fn test_pysr_contract_zero_over_symbolic_denominator_is_guarded() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let expr = Node::Div(NodeBox::new(Node::Constant(0.0)), NodeBox::new(x));
        let simplified = simplifier.simplify(&expr);

        assert!(matches!(simplified, Node::Div(_, _)), "Expected guarded division, got {}", simplified.describe());
        assert_same_outputs(&expr, &simplified, &[vec![0.0], vec![2.0]]);
    }

    #[test]
    fn test_pysr_contract_self_division_is_guarded() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let expr = Node::Div(NodeBox::new(x.clone()), NodeBox::new(x));
        let simplified = simplifier.simplify(&expr);

        assert!(matches!(simplified, Node::Div(_, _)), "Expected guarded division, got {}", simplified.describe());
        assert_same_outputs(&expr, &simplified, &[vec![0.0], vec![2.0]]);
    }

    #[test]
    fn test_pysr_contract_exp_log_requires_domain_guard() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let expr = Node::Exp(NodeBox::new(Node::Log(NodeBox::new(x))));
        let simplified = simplifier.simplify(&expr);

        assert!(matches!(simplified, Node::Exp(_)), "Expected guarded inverse rewrite, got {}", simplified.describe());
        assert_same_outputs(&expr, &simplified, &[vec![-1.0], vec![2.0]]);
    }

    #[test]
    fn test_pysr_contract_log_exp_requires_overflow_guard() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let expr = Node::Log(NodeBox::new(Node::Exp(NodeBox::new(x.clone()))));
        let simplified = simplifier.simplify(&expr);
        let large_value: f32 = if std::mem::size_of::<f32>() == 4 {
            100.0
        } else {
            1000.0
        };

        assert_same_tree(&simplifier, &simplified, &expr);
        assert_same_outputs(&expr, &simplified, &[vec![1.0], vec![large_value]]);
    }

    #[test]
    fn test_pysr_contract_log_nonpositive_constants_remain_symbolic() {
        let simplifier = Simplifier::new();

        let zero_expr = Node::Log(NodeBox::new(Node::Constant(0.0)));
        let negative_expr = Node::Log(NodeBox::new(Node::Constant(-1.0)));

        let zero_simplified = simplifier.simplify(&zero_expr);
        let negative_simplified = simplifier.simplify(&negative_expr);

        assert_same_tree(&simplifier, &zero_simplified, &zero_expr);
        assert_same_tree(&simplifier, &negative_simplified, &negative_expr);
        assert_same_outputs(&zero_expr, &zero_simplified, &[Vec::new()]);
        assert_same_outputs(&negative_expr, &negative_simplified, &[Vec::new()]);
    }

    #[test]
    fn test_pysr_contract_sqrt_negative_constants_remain_symbolic() {
        let simplifier = Simplifier::new();

        let expr = Node::Sqrt(NodeBox::new(Node::Constant(-1.0)));
        let simplified = simplifier.simplify(&expr);

        assert_same_tree(&simplifier, &simplified, &expr);
        assert_same_outputs(&expr, &simplified, &[Vec::new()]);
    }

    #[test]
    fn test_pysr_contract_zero_pow_zero_is_not_folded() {
        let simplifier = Simplifier::new();

        let expr = Node::Pow(
            NodeBox::new(Node::Constant(0.0)),
            NodeBox::new(Node::Constant(0.0)),
        );
        let simplified = simplifier.simplify(&expr);

        assert!(matches!(simplified, Node::Pow(_, _)), "Expected symbolic 0^0, got {}", simplified.describe());
    }

    #[test]
    fn test_pysr_contract_constant_square_and_cube_are_folded() {
        let simplifier = Simplifier::new();

        let squared = simplifier.simplify(&Node::Square(NodeBox::new(Node::Constant(2.0))));
        let cubed = simplifier.simplify(&Node::Cube(NodeBox::new(Node::Constant(-2.0))));

        assert_constant(&squared, 4.0);
        assert_constant(&cubed, -8.0);
    }

    #[test]
    fn test_pysr_contract_min_max_are_canonicalized() {
        let simplifier = Simplifier::new();

        let x = variable(0, "x");
        let y = variable(1, "y");

        let min_xy = simplifier.simplify(&Node::Min(NodeBox::new(x.clone()), NodeBox::new(y.clone())));
        let min_yx = simplifier.simplify(&Node::Min(NodeBox::new(y.clone()), NodeBox::new(x.clone())));
        let max_xy = simplifier.simplify(&Node::Max(NodeBox::new(x.clone()), NodeBox::new(y.clone())));
        let max_yx = simplifier.simplify(&Node::Max(NodeBox::new(y.clone()), NodeBox::new(x.clone())));

        assert_same_tree(&simplifier, &min_xy, &min_yx);
        assert_same_tree(&simplifier, &max_xy, &max_yx);
    }

    #[test]
    fn test_review_finding_epsilon_threshold_must_not_drop_nonzero_terms() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let small_nonzero = f32::EPSILON / 2.0;

        let sum_expr = Node::Sum(
            NodeBox::new(x.clone()),
            NodeBox::new(Node::Constant(small_nonzero)),
        );
        let sum_expected = Node::Sum(
            NodeBox::new(Node::Constant(small_nonzero)),
            NodeBox::new(x.clone()),
        );
        let sum_simplified = simplifier.simplify(&sum_expr);
        assert_same_tree(&simplifier, &sum_simplified, &sum_expected);

        let scaled_expr = Node::Mul(
            NodeBox::new(Node::Constant(small_nonzero)),
            NodeBox::new(x.clone()),
        );
        let scaled_simplified = simplifier.simplify(&scaled_expr);
        assert_same_tree(&simplifier, &scaled_simplified, &scaled_expr);
        assert_same_outputs(&scaled_expr, &scaled_simplified, &[vec![1.0e8], vec![-1.0e8]]);

        let powered_expr = Node::Mul(
            NodeBox::new(Node::Pow(
                NodeBox::new(x.clone()),
                NodeBox::new(Node::Constant(small_nonzero)),
            )),
            NodeBox::new(y.clone()),
        );
        let powered_simplified = simplifier.simplify(&powered_expr);
        assert_same_tree(&simplifier, &powered_simplified, &powered_expr);
    }

    #[test]
    fn test_review_finding_near_zero_constant_division_must_remain_guarded() {
        let simplifier = Simplifier::new().with_aggressive(true);
        let near_zero = f32::EPSILON / 2.0;

        let zero_expr = Node::Div(
            NodeBox::new(Node::Constant(0.0)),
            NodeBox::new(Node::Constant(near_zero)),
        );
        let zero_simplified = simplifier.simplify(&zero_expr);
        assert_same_tree(&simplifier, &zero_simplified, &zero_expr);
        assert_same_outputs(&zero_expr, &zero_simplified, &[Vec::new()]);

        let one_expr = Node::Div(
            NodeBox::new(Node::Constant(1.0)),
            NodeBox::new(Node::Constant(near_zero)),
        );
        let one_simplified = simplifier.simplify(&one_expr);
        assert_same_tree(&simplifier, &one_simplified, &one_expr);
        assert_same_outputs(&one_expr, &one_simplified, &[Vec::new()]);
    }

    #[test]
    fn test_review_finding_self_cancellation_must_not_erase_nan_producers() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let expr = Node::Sub(
            NodeBox::new(Node::Log(NodeBox::new(Node::Constant(0.0)))),
            NodeBox::new(Node::Log(NodeBox::new(Node::Constant(0.0)))),
        );
        let simplified = simplifier.simplify(&expr);

        assert_same_tree(&simplifier, &simplified, &expr);
        assert_same_outputs(&expr, &simplified, &[Vec::new()]);
    }

    #[test]
    fn test_review_finding_variable_names_must_not_affect_canonical_form() {
        let simplifier = Simplifier::new();

        let expr_a = Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(variable(2, "b")),
                NodeBox::new(variable(3, "x")),
            )),
            NodeBox::new(Node::Mul(
                NodeBox::new(variable(0, "a")),
                NodeBox::new(variable(1, "x")),
            )),
        );
        let expr_b = Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(variable(2, "a")),
                NodeBox::new(variable(3, "x")),
            )),
            NodeBox::new(Node::Mul(
                NodeBox::new(variable(0, "z")),
                NodeBox::new(variable(1, "x")),
            )),
        );

        assert!(
            simplifier.nodes_equal(&expr_a, &expr_b),
            "Precondition failed: nodes should differ only by variable labels"
        );

        let simplified_a = simplifier.simplify(&expr_a);
        let simplified_b = simplifier.simplify(&expr_b);

        assert!(
            simplifier.nodes_equal(&simplified_a, &simplified_b),
            "Variable names should not affect canonical form: left={}, right={}",
            simplified_a.describe(),
            simplified_b.describe()
        );
    }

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
    fn test_polynomial_identity_is_only_canonicalized_locally() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let expr = Node::Sum(
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Sum(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(1.0)),
                )),
                NodeBox::new(Node::Constant(2.0)),
            )),
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Sub(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(1.0)),
                )),
                NodeBox::new(Node::Constant(2.0)),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let expected = Node::Sum(
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Constant(1.0)),
                    NodeBox::new(x.clone()),
                )),
                NodeBox::new(Node::Constant(2.0)),
            )),
            NodeBox::new(Node::Pow(
                NodeBox::new(Node::Sub(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(1.0)),
                )),
                NodeBox::new(Node::Constant(2.0)),
            )),
        );

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_eq!(count_nodes(&simplified), count_nodes(&expr));
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Pow(_, _))), 2);
        assert_same_outputs(&expr, &simplified, &[vec![-2.0], vec![0.0], vec![3.0]]);
    }

    #[test]
    fn test_duplicate_trigonometric_term_is_combined() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(50);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let expr = Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Sin(NodeBox::new(x.clone()))),
                NodeBox::new(Node::Cos(NodeBox::new(y.clone()))),
            )),
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Sin(NodeBox::new(x.clone()))),
                NodeBox::new(Node::Cos(NodeBox::new(y.clone()))),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let expected = Node::Mul(
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Constant(2.0)),
                NodeBox::new(Node::Cos(NodeBox::new(y.clone()))),
            )),
            NodeBox::new(Node::Sin(NodeBox::new(x.clone()))),
        );

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Sin(_))), 1);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Cos(_))), 1);
        assert_same_outputs(&expr, &simplified, &[vec![0.0, 0.0], vec![1.5, -0.3]]);
    }

    #[test]
    fn test_nested_linear_terms_are_collected() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(100);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let expr = Node::Sum(
            NodeBox::new(x.clone()),
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Mul(
                    NodeBox::new(Node::Constant(2.0)),
                    NodeBox::new(y.clone()),
                )),
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Mul(
                        NodeBox::new(Node::Constant(3.0)),
                        NodeBox::new(x.clone()),
                    )),
                    NodeBox::new(y.clone()),
                )),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let expected = Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Constant(4.0)),
                NodeBox::new(x.clone()),
            )),
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Constant(3.0)),
                NodeBox::new(y.clone()),
            )),
        );

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_same_outputs(&expr, &simplified, &[vec![0.0, 0.0], vec![2.0, -1.0]]);
    }

    #[test]
    fn test_log_sum_inside_exp_is_left_unchanged() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(50);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let expr = Node::Sum(
            NodeBox::new(Node::Exp(NodeBox::new(Node::Sum(
                NodeBox::new(Node::Log(NodeBox::new(x.clone()))),
                NodeBox::new(Node::Log(NodeBox::new(y.clone()))),
            )))),
            NodeBox::new(Node::Sqrt(NodeBox::new(Node::Pow(
                NodeBox::new(x.clone()),
                NodeBox::new(Node::Constant(2.0)),
            )))),
        );

        let simplified = simplifier.simplify(&expr);

        assert_same_tree(&simplifier, &simplified, &expr);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Log(_))), 2);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Exp(_))), 1);
        assert_same_outputs(&expr, &simplified, &[vec![1.0, 2.0], vec![3.0, 4.0]]);
    }

    #[test]
    fn test_mixed_tree_removes_local_neutral_and_idempotent_nodes() {
        let simplifier = Simplifier::new().with_aggressive(true).with_max_passes(100);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let z = variable(2, "z");
        let w = variable(3, "w");
        let one = Node::Constant(1.0);
        let expr = Node::Sum(
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Abs(NodeBox::new(x.clone()))),
                    NodeBox::new(Node::Mul(
                        NodeBox::new(x.clone()),
                        NodeBox::new(one.clone()),
                    )),
                )),
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Mul(
                        NodeBox::new(Node::Constant(0.0)),
                        NodeBox::new(y.clone()),
                    )),
                    NodeBox::new(Node::Max(
                        NodeBox::new(z.clone()),
                        NodeBox::new(z.clone()),
                    )),
                )),
            )),
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Min(
                        NodeBox::new(w.clone()),
                        NodeBox::new(w.clone()),
                    )),
                    NodeBox::new(Node::Sin(NodeBox::new(Node::Constant(0.0)))),
                )),
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Cos(NodeBox::new(one.clone()))),
                    NodeBox::new(one.clone()),
                )),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let cosine_input: f32 = 1.0;
        let expected = Node::Sum(
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Sum(
                        NodeBox::new(Node::Constant(cosine_input.cos() + 1.0)),
                        NodeBox::new(x.clone()),
                    )),
                    NodeBox::new(z.clone()),
                )),
                NodeBox::new(w.clone()),
            )),
            NodeBox::new(Node::Abs(NodeBox::new(x.clone()))),
        );

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Max(_, _))), 0);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Min(_, _))), 0);
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Sin(_))), 0);
        assert_same_outputs(&expr, &simplified, &[vec![2.0, 7.0, -1.0, 3.0], vec![-2.0, 1.0, 4.0, -5.0]]);
    }

    #[test]
    fn test_polynomial_terms_are_reordered_without_factorization() {
        let simplifier = Simplifier::new().with_max_passes(200);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let expr = Node::Sum(
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Pow(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(3.0)),
                )),
                NodeBox::new(Node::Mul(
                    NodeBox::new(Node::Constant(3.0)),
                    NodeBox::new(Node::Mul(
                        NodeBox::new(Node::Pow(
                            NodeBox::new(x.clone()),
                            NodeBox::new(Node::Constant(2.0)),
                        )),
                        NodeBox::new(y.clone()),
                    )),
                )),
            )),
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Mul(
                    NodeBox::new(Node::Constant(3.0)),
                    NodeBox::new(Node::Mul(
                        NodeBox::new(x.clone()),
                        NodeBox::new(Node::Pow(
                            NodeBox::new(y.clone()),
                            NodeBox::new(Node::Constant(2.0)),
                        )),
                    )),
                )),
                NodeBox::new(Node::Pow(
                    NodeBox::new(y.clone()),
                    NodeBox::new(Node::Constant(3.0)),
                )),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let expected = Node::Sum(
            NodeBox::new(Node::Sum(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Mul(
                        NodeBox::new(Node::Mul(
                            NodeBox::new(Node::Constant(3.0)),
                            NodeBox::new(x.clone()),
                        )),
                        NodeBox::new(Node::Pow(
                            NodeBox::new(y.clone()),
                            NodeBox::new(Node::Constant(2.0)),
                        )),
                    )),
                    NodeBox::new(Node::Mul(
                        NodeBox::new(Node::Mul(
                            NodeBox::new(Node::Constant(3.0)),
                            NodeBox::new(y.clone()),
                        )),
                        NodeBox::new(Node::Pow(
                            NodeBox::new(x.clone()),
                            NodeBox::new(Node::Constant(2.0)),
                        )),
                    )),
                )),
                NodeBox::new(Node::Pow(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(3.0)),
                )),
            )),
            NodeBox::new(Node::Pow(
                NodeBox::new(y.clone()),
                NodeBox::new(Node::Constant(3.0)),
            )),
        );

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_eq!(count_nodes(&simplified), count_nodes(&expr));
        assert_eq!(count_matching(&simplified, &|node| matches!(node, Node::Pow(_, _))), 4);
        assert_same_outputs(&expr, &simplified, &[vec![1.0, 2.0], vec![-1.0, 3.0]]);
    }

    #[test]
    fn test_nested_neutral_elements_collapse_to_product() {
        let simplifier = Simplifier::new().with_max_passes(150);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let z = variable(2, "z");
        let expr = Node::Sum(
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Sum(
                    NodeBox::new(Node::Mul(
                        NodeBox::new(x.clone()),
                        NodeBox::new(Node::Constant(1.0)),
                    )),
                    NodeBox::new(Node::Constant(0.0)),
                )),
                NodeBox::new(Node::Div(
                    NodeBox::new(Node::Sum(
                        NodeBox::new(y.clone()),
                        NodeBox::new(Node::Constant(0.0)),
                    )),
                    NodeBox::new(Node::Constant(1.0)),
                )),
            )),
            NodeBox::new(Node::Mul(
                NodeBox::new(z.clone()),
                NodeBox::new(Node::Constant(0.0)),
            )),
        );

        let simplified = simplifier.simplify(&expr);
        let expected = Node::Mul(NodeBox::new(x.clone()), NodeBox::new(y.clone()));

        assert_same_tree(&simplifier, &simplified, &expected);
        assert_eq!(count_nodes(&simplified), 3);
        assert_same_outputs(&expr, &simplified, &[vec![2.0, 3.0, 4.0], vec![-1.0, 5.0, 0.0]]);
    }

    #[test]
    fn test_global_algebraic_identity_is_left_unchanged() {
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = variable(0, "x");
        let y = variable(1, "y");
        let expr = Node::Sum(
            NodeBox::new(Node::Sub(
                NodeBox::new(Node::Pow(
                    NodeBox::new(x.clone()),
                    NodeBox::new(Node::Constant(2.0)),
                )),
                NodeBox::new(Node::Pow(
                    NodeBox::new(y.clone()),
                    NodeBox::new(Node::Constant(2.0)),
                )),
            )),
            NodeBox::new(Node::Mul(
                NodeBox::new(Node::Sum(
                    NodeBox::new(x.clone()),
                    NodeBox::new(y.clone()),
                )),
                NodeBox::new(Node::Sub(
                    NodeBox::new(x.clone()),
                    NodeBox::new(y.clone()),
                )),
            )),
        );

        let simplified = simplifier.simplify(&expr);

        assert_same_tree(&simplifier, &simplified, &expr);
        assert_eq!(count_nodes(&simplified), count_nodes(&expr));
        assert_same_outputs(&expr, &simplified, &[vec![2.0, 1.0], vec![3.0, -1.0]]);
    }


    #[test]
    fn test_canonicalization_commutativity() {
        let simplifier = Simplifier::new();

        let x = Node::Variable(0, Some("x".to_string()));
        let y = Node::Variable(1, Some("y".to_string()));

        // Test x + y vs y + x
        let sum1 = Node::Sum(NodeBox::new(x.clone()), NodeBox::new(y.clone()));
        let sum2 = Node::Sum(NodeBox::new(y.clone()), NodeBox::new(x.clone()));

        let s1 = simplifier.simplify(&sum1);
        let s2 = simplifier.simplify(&sum2);

        assert!(simplifier.nodes_equal(&s1, &s2), "La somma non è commutativa: {} != {}", s1.describe(), s2.describe());

        // Test x * y vs y * x
        let mul1 = Node::Mul(NodeBox::new(x.clone()), NodeBox::new(y.clone()));
        let mul2 = Node::Mul(NodeBox::new(y.clone()), NodeBox::new(x.clone()));

        let m1 = simplifier.simplify(&mul1);
        let m2 = simplifier.simplify(&mul2);

        assert!(simplifier.nodes_equal(&m1, &m2), "La moltiplicazione non è commutativa");
    }

    #[test]
    fn test_canonicalization_associativity_and_constants() {
        let simplifier = Simplifier::new();

        let x = Node::Variable(0, Some("x".to_string()));
        let one = Node::Constant(1.0);
        let two = Node::Constant(2.0);
        let three = Node::Constant(3.0);

        // (x + 1) + 2  -> dovrebbe diventare 3 + x (o x + 3 a seconda dell'ordinamento interno)
        // Grazie al flattening, le costanti 1 e 2 dovrebbero sommarsi
        let inner = Node::Sum(NodeBox::new(x.clone()), NodeBox::new(one));
        let expr = Node::Sum(NodeBox::new(inner), NodeBox::new(two));

        let simplified = simplifier.simplify(&expr);

        // Ci aspettiamo una somma tra una costante (3) e x
        match simplified {
            Node::Sum(l, r) => {
                let has_three = matches!(l.as_ref(), Node::Constant(v) if (v - 3.0).abs() < 1e-6) ||
                    matches!(r.as_ref(), Node::Constant(v) if (v - 3.0).abs() < 1e-6);
                let has_x = matches!(l.as_ref(), Node::Variable(0, _)) ||
                    matches!(r.as_ref(), Node::Variable(0, _));

                assert!(has_three && has_x, "Costanti non raggruppate correttamente: atteso 3+x, ottenuto {}", expr.describe());
            },
            _ => panic!("Risultato inatteso: {}", simplified.describe()),
        }

        // Test moltiplicazione sparsa: 2 * (x * 3) -> 6 * x
        let inner_mul = Node::Mul(NodeBox::new(x.clone()), NodeBox::new(three));
        let expr_mul = Node::Mul(NodeBox::new(Node::Constant(2.0)), NodeBox::new(inner_mul));

        let simplified_mul = simplifier.simplify(&expr_mul);
        match simplified_mul {
            Node::Mul(l, r) => {
                let has_six = matches!(l.as_ref(), Node::Constant(v) if (v - 6.0).abs() < 1e-6) ||
                    matches!(r.as_ref(), Node::Constant(v) if (v - 6.0).abs() < 1e-6);
                assert!(has_six, "Costanti moltiplicative non raggruppate: {}", expr_mul.describe());
            },
            _ => panic!("Risultato moltipicazione inatteso"),
        }
    }

    #[test]
    fn test_n_ary_grouping() {
        // Richiede aggressive per trasformare x+x+x in 3*x
        let simplifier = Simplifier::new().with_aggressive(true);

        let x = Node::Variable(0, Some("x".to_string()));

        // Costruisci x + x + x
        let sum2 = Node::Sum(NodeBox::new(x.clone()), NodeBox::new(x.clone()));
        let sum3 = Node::Sum(NodeBox::new(sum2), NodeBox::new(x.clone()));

        let simplified = simplifier.simplify(&sum3);

        // Ci aspettiamo 3 * x
        match &simplified {
            Node::Mul(l, r) => {
                let check = match (l.as_ref(), r.as_ref()) {
                    (Node::Constant(c), Node::Variable(0, _)) => *c == 3.0,
                    (Node::Variable(0, _), Node::Constant(c)) => *c == 3.0,
                    _ => false
                };
                assert!(check, "Raggruppamento n-ario fallito: atteso 3*x, ottenuto {}", simplified.describe());
            },
            _ => panic!("Attesa moltiplicazione per raggruppamento, ottenuto: {}", simplified.describe()),
        }
    }

    #[test]
    fn test_complex_canonical_sorting() {
        let simplifier = Simplifier::new();

        let a = Node::Variable(0, Some("a".to_string()));
        let b = Node::Variable(1, Some("b".to_string()));
        let c = Node::Variable(2, Some("c".to_string()));

        // (c + a) + b
        let expr1 = Node::Sum(
            NodeBox::new(Node::Sum(NodeBox::new(c.clone()), NodeBox::new(a.clone()))),
            NodeBox::new(b.clone())
        );

        // a + (b + c)
        let expr2 = Node::Sum(
            NodeBox::new(a.clone()),
            NodeBox::new(Node::Sum(NodeBox::new(b.clone()), NodeBox::new(c.clone())))
        );

        // (b + a) + c
        let expr3 = Node::Sum(
            NodeBox::new(Node::Sum(NodeBox::new(b.clone()), NodeBox::new(a.clone()))),
            NodeBox::new(c.clone())
        );

        let s1 = simplifier.simplify(&expr1);
        let s2 = simplifier.simplify(&expr2);
        let s3 = simplifier.simplify(&expr3);

        // Tutte devono convergere alla stessa identica struttura
        assert!(simplifier.nodes_equal(&s1, &s2), "Ordine canonico fallito 1 vs 2");
        assert!(simplifier.nodes_equal(&s2, &s3), "Ordine canonico fallito 2 vs 3");
    }
}
