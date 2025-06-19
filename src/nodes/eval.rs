use super::core::Node;

pub trait ScalarEval {
    fn eval(&self, data: &[f64]) -> f64;
    fn eval_batch(&self, data: &[Vec<f64>]) -> Vec<f64>;
}

impl ScalarEval for Node {
    fn eval(&self, data: &[f64]) -> f64 {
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
                    f64::NEG_INFINITY
                } else {
                    val.ln()
                }
            },
            Node::Pow(left, right) => left.eval(data).powf(right.eval(data)),
            Node::Sqrt(node) => {
                let val = node.eval(data);
                if val < 0.0 {
                    f64::NAN
                } else {
                    val.sqrt()
                }
            },
            Node::Abs(node) => node.eval(data).abs(),
            Node::Min(left, right) => f64::min(left.eval(data), right.eval(data)),
            Node::Max(left, right) => f64::max(left.eval(data), right.eval(data)),
        }
    }

    fn eval_batch(&self, data: &[Vec<f64>]) -> Vec<f64> {
        data.iter().map(|row| self.eval(row)).collect()
    }
}