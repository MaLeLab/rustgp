#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
use crate::nodes::cache::{create_scalar_cache_key, get_scalar_cache, put_scalar_cache, EvaluationContext};
use super::core::Node;
use crate::types::Fprec;

pub trait ScalarEval {
    // fn eval(&self, data: &[Fprec]) -> Fprec;
    fn eval_batch(&self, data: &[Vec<Fprec>], context: EvaluationContext) -> Vec<Fprec>;
    fn eval_cached(&self, data: &[Fprec], context: EvaluationContext) -> Fprec;

}

impl ScalarEval for Node {

    fn eval_cached(&self, data: &[Fprec], context: EvaluationContext) -> Fprec {
        let node_hash = self.calculate_hash();
        let cache_key = create_scalar_cache_key(context, node_hash);

        // Check if result is already in cache
        if let Some(cached_result) = get_scalar_cache(&cache_key) {
            return cached_result;
        }

        // Calculate result using cached evaluation on children
        let result = match self {
            Node::Constant(val) => *val,
            Node::Variable(index, _name) => {
                data.get(*index).expect("Variable index out of bounds").clone()
            },
            Node::Sum(left, right) => left.eval_cached(data, context) + right.eval_cached(data, context),
            Node::Sub(left, right) => left.eval_cached(data, context) - right.eval_cached(data, context),
            Node::Mul(left, right) => left.eval_cached(data, context) * right.eval_cached(data, context),
            Node::Div(left, right) => {
                let denominator = right.eval_cached(data, context);
                if denominator.abs() < Fprec::EPSILON {
                    Fprec::INFINITY
                } else {
                    left.eval_cached(data, context) / denominator
                }
            },
            Node::Cos(node) => node.eval_cached(data, context).cos(),
            Node::Sin(node) => node.eval_cached(data, context).sin(),
            Node::Exp(node) => node.eval_cached(data, context).exp(),
            Node::Log(node) => {
                let val = node.eval_cached(data, context);
                if val <= 0.0 {
                    Fprec::NEG_INFINITY
                } else {
                    val.ln()
                }
            },
            Node::Pow(left, right) => left.eval_cached(data, context).powf(right.eval_cached(data, context)),
            Node::Sqrt(node) => {
                let val = node.eval_cached(data, context);
                if val < 0.0 {
                    Fprec::NAN
                } else {
                    val.sqrt()
                }
            },
            Node::Abs(node) => node.eval_cached(data, context).abs(),
            Node::ReLU(node) => {
                let val = node.eval_cached(data, context);
                if val < 0.0 { 0.0 } else { val }
            },
            Node::Tanh(node) => node.eval_cached(data, context).tanh(),
            Node::Sigmoid(node) => {
                let val = node.eval_cached(data, context);
                1.0 / (1.0 + (-val).exp())
            },
            Node::Square(node) => {
                let val = node.eval_cached(data, context);
                val * val
            },
            Node::Cube(node) => {
                let val = node.eval_cached(data, context);
                val * val * val
            },
            Node::Min(left, right) => Fprec::min(left.eval_cached(data, context), right.eval_cached(data, context)),
            Node::Max(left, right) => Fprec::max(left.eval_cached(data, context), right.eval_cached(data, context)),
        };
        // For leaves, it doesn't make sense to use cache
        if self.is_leaf() {
            return result;       
        }
        // Save result in cache
        put_scalar_cache(cache_key, result);
        result
    }


    fn eval_batch(&self, data: &[Vec<Fprec>], evaluation_context: EvaluationContext) -> Vec<Fprec> {
        data.iter().map(|row| self.eval_cached
        (row, evaluation_context)).collect()
    }
}
