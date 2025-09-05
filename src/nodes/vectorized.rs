#![cfg(feature = "vectorized")]
use ndarray::{Array1, Array2, ArrayView2, Zip};
use crate::nodes::cache::{create_vector_cache_key, get_vector_cache, put_vector_cache, EvaluationContext};
use super::core::Node;
use crate::types::Fprec;

pub trait VectorizedEval {
    fn eval_batch_vectorized(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Vec<Fprec>;
    fn eval_vectorized_cached(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Array1<Fprec>;

}

impl VectorizedEval for Node {

    fn eval_vectorized_cached(&self, data: ArrayView2<Fprec>, context: EvaluationContext) -> Array1<Fprec> {

        let node_hash = self.calculate_hash();
        let cache_key = create_vector_cache_key(context, node_hash);

        // Check if result is already in cache
        if let Some(cached_result) = get_vector_cache(&cache_key) {
            return cached_result;
        }

        // Calculate result using cached evaluation on children
        let result = match self {
            Node::Constant(val) => Array1::from_elem(data.nrows(), *val),

            Node::Variable(index, _) => {
                if *index < data.ncols() {
                    data.column(*index).to_owned()
                } else {
                    panic!("Variable index out of bounds");
                }
            },

            Node::Sum(left, right) => {
                let left_vals = left.eval_vectorized_cached(data, context);
                let right_vals = right.eval_vectorized_cached(data, context);
                &left_vals + &right_vals
            },

            Node::Sub(left, right) => {
                let left_vals = left.eval_vectorized_cached(data, context);
                let right_vals = right.eval_vectorized_cached(data, context);
                &left_vals - &right_vals
            },

            Node::Mul(left, right) => {
                let left_vals = left.eval_vectorized_cached(data, context);
                let right_vals = right.eval_vectorized_cached(data, context);
                &left_vals * &right_vals
            },


            Node::Div(left, right) => {
                let numerator = left.eval_vectorized_cached(data, context);
                let denominator = right.eval_vectorized_cached(data, context);
                Zip::from(&numerator)
                    .and(&denominator)
                    .map_collect(|&n, &d| {
                        if d.abs() < Fprec::EPSILON {
                            Fprec::INFINITY
                        } else {
                            n / d
                        }
                    })
            },

            Node::Sin(node) => {
                let mut vals = node.eval_vectorized_cached(data, context);
                vals.mapv_inplace(|x| x.sin());
                vals
            },

            Node::Cos(node) => {
                let mut vals = node.eval_vectorized_cached(data, context);
                vals.mapv_inplace(|x| x.cos());
                vals
            },

            Node::Exp(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| x.exp())
            },

            Node::Log(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| {
                    if x <= 0.0 { Fprec::NEG_INFINITY } else { x.ln() }
                })
            },

            Node::Sqrt(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| {
                    if x < 0.0 { Fprec::NAN } else { x.sqrt() }
                })
            },

            Node::Abs(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| x.abs())
            },

            Node::ReLU(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| if x < 0.0 { 0.0 } else { x })
            },

            Node::Tanh(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| x.tanh())
            },

            Node::Sigmoid(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| 1.0 / (1.0 + (-x).exp()))
            },

            Node::Square(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| x * x)
            },

            Node::Cube(node) => {
                node.eval_vectorized_cached(data, context).mapv(|x| x * x * x)
            },

            Node::Pow(left, right) => {
                let base = left.eval_vectorized_cached(data, context);
                let exponent = right.eval_vectorized_cached(data, context);
                base.into_iter()
                    .zip(exponent.into_iter())
                    .map(|(b, e)| b.powf(e))
                    .collect::<Array1<Fprec>>()
            },

            Node::Min(left, right) => {
                let left_vals = left.eval_vectorized_cached(data, context);
                let right_vals = right.eval_vectorized_cached(data, context);
                Array1::from_iter(
                    left_vals.iter()
                        .zip(right_vals.iter())
                        .map(|(&l, &r)| Fprec::min(l, r))
                )
            },

            Node::Max(left, right) => {
                let left_vals = left.eval_vectorized_cached(data, context);
                let right_vals = right.eval_vectorized_cached(data, context);
                Array1::from_iter(
                    left_vals.iter()
                        .zip(right_vals.iter())
                        .map(|(&l, &r)| Fprec::max(l, r))
                )
            },
        };
        if self.is_leaf() {
            return result;
        }
        // Save result in cache
        put_vector_cache(cache_key, result.clone());
        result
    }


    fn eval_batch_vectorized(&self, data: ArrayView2<Fprec>, evaluation_context: EvaluationContext) -> Vec<Fprec> {
        if data.is_empty() {
            return Vec::new();
        }
        self.eval_vectorized_cached(data, evaluation_context).into_raw_vec()
    }
}

pub fn vectorize_data(data: &[Vec<Fprec>]) -> Result<Array2<Fprec>, String> {
    if data.is_empty() {
        return Ok(Array2::zeros((0, 0)));
    }

    let rows = data.len();
    let cols = data[0].len();

    for (i, row) in data.iter().enumerate() {
        if row.len() != cols {
            return Err(format!("Row {} has {} columns, expected {}", i, row.len(), cols));
        }
    }

    let mut array_data = Vec::with_capacity(rows * cols);
    for row in data {
        array_data.extend_from_slice(row);
    }

    Array2::from_shape_vec((rows, cols), array_data)
        .map_err(|e| format!("Error converting to Array2: {}", e))
}
