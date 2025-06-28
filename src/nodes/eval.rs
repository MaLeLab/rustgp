#[cfg(all(not(feature = "vectorized"), not(feature = "compiled")))]
use crate::nodes::cache::{create_scalar_cache_key, get_scalar_cache, put_scalar_cache, EvaluationContext};
use super::core::Node;

pub trait ScalarEval {
    // fn eval(&self, data: &[f64]) -> f64;
    fn eval_batch(&self, data: &[Vec<f64>], context: EvaluationContext) -> Vec<f64>;
    fn eval_cached(&self, data: &[f64], context: EvaluationContext) -> f64;

}

impl ScalarEval for Node {

    fn eval_cached(&self, data: &[f64], context: EvaluationContext) -> f64 {
        let node_hash = self.calculate_hash();
        let cache_key = create_scalar_cache_key(context, node_hash);

        // Controlla se il risultato è già in cache
        if let Some(cached_result) = get_scalar_cache(&cache_key) {
            return cached_result;
        }

        // Calcola il risultato usando la valutazione con cache sui figli
        let result = match self {
            Node::Constant(val) => *val,
            Node::Variable(index, _name) => {
                data.get(*index).expect("Indice variabile fuori limite").clone()
            },
            Node::Sum(left, right) => left.eval_cached(data, context) + right.eval_cached(data, context),
            Node::Sub(left, right) => left.eval_cached(data, context) - right.eval_cached(data, context),
            Node::Mul(left, right) => left.eval_cached(data, context) * right.eval_cached(data, context),
            Node::Div(left, right) => {
                let denominator = right.eval_cached(data, context);
                if denominator.abs() < f64::EPSILON {
                    f64::INFINITY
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
                    f64::NEG_INFINITY
                } else {
                    val.ln()
                }
            },
            Node::Pow(left, right) => left.eval_cached(data, context).powf(right.eval_cached(data, context)),
            Node::Sqrt(node) => {
                let val = node.eval_cached(data, context);
                if val < 0.0 {
                    f64::NAN
                } else {
                    val.sqrt()
                }
            },
            Node::Abs(node) => node.eval_cached(data, context).abs(),
            Node::Min(left, right) => f64::min(left.eval_cached(data, context), right.eval_cached(data, context)),
            Node::Max(left, right) => f64::max(left.eval_cached(data, context), right.eval_cached(data, context)),
        };
        // Per le foglie, non ha senso usare la cache
        if self.is_leaf() {
            return result;       
        }
        // Salva il risultato in cache
        put_scalar_cache(cache_key, result);
        result
    }


    fn eval_batch(&self, data: &[Vec<f64>], evaluation_context: EvaluationContext) -> Vec<f64> {
        data.iter().map(|row| self.eval_cached
        (row, evaluation_context)).collect()
    }
}
