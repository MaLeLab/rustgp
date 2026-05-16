#![cfg(feature = "vectorized")]
use ndarray::{Array1, Array2, ArrayView2, Zip};
use crate::nodes::cache::{create_vector_cache_key, get_vector_cache, put_vector_cache, EvaluationContext};
use super::core::Node;
use crate::types::Fprec;

pub trait VectorizedEval {
    fn eval_batch_vectorized(&self, data: ArrayView2<Fprec>, context: EvaluationContext, out: &mut Array1<Fprec>, pool: &mut Vec<Array1<Fprec>>);

}

fn take_temp(pool: &mut Vec<Array1<Fprec>>, len: usize) -> Array1<Fprec> {
    pool.pop().unwrap_or_else(|| Array1::zeros(len))
}

fn give_temp(pool: &mut Vec<Array1<Fprec>>, buf: Array1<Fprec>) {
    pool.push(buf);
}

impl VectorizedEval for Node {

    fn eval_batch_vectorized(&self, data: ArrayView2<Fprec>, context: EvaluationContext, out: &mut Array1<Fprec>, pool: &mut Vec<Array1<Fprec>>) {
        if !self.is_leaf() {
            let node_hash = self.calculate_hash();
            let cache_key = create_vector_cache_key(context, node_hash);

            // Check if result is already in cache
            if let Some(cached_result) = get_vector_cache(&cache_key) {
                out.assign(&cached_result);
                return;
            }

            // Calculate result using cached evaluation on children
            match self {

                Node::Sum(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut rhs = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut rhs, pool);

                    *out += &rhs;
                    give_temp(pool, rhs);
                },

                Node::Sub(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut rhs = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut rhs, pool);

                    *out -= &rhs;
                    give_temp(pool, rhs);
                },

                Node::Mul(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut rhs = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut rhs, pool);

                    Zip::from(&mut *out)
                        .and(&rhs)
                        .for_each(|o, &r| *o *= r);

                    give_temp(pool, rhs);
                },

                Node::Div(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut rhs = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut rhs, pool);

                    Zip::from(&mut *out)
                        .and(&rhs)
                        .for_each(|o, &r| {
                            *o = if r.abs() < Fprec::EPSILON {
                                Fprec::INFINITY
                            } else {
                                *o / r
                            };
                        });

                    give_temp(pool, rhs);
                },

                Node::Sin(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| x.sin());
                },

                Node::Cos(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| x.cos());
                },

                Node::Exp(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| x.exp());
                },

                Node::Log(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| {
                        if x <= 0.0 { Fprec::NEG_INFINITY } else { x.ln() }
                    });
                },

                Node::Sqrt(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| {
                        if x < 0.0 { Fprec::NAN } else { x.sqrt() }
                    });
                },

                Node::Abs(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| x.abs());
                },

                Node::ReLU(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| if x < 0.0 { 0.0 } else { x });
                },

                Node::Tanh(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| x.tanh());
                },

                Node::Sigmoid(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| 1.0 / (1.0 + (-x).exp()));
                },

                Node::Square(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x| x * x);
                },

                Node::Cube(node) => {
                    node.eval_batch_vectorized(data, context, out, pool);
                    out.mapv_inplace(|x|  x * x * x);
                },

                Node::Pow(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut exponent = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut exponent, pool);

                    Zip::from(&mut *out)
                        .and(&exponent)
                        .for_each(|b, &e| {
                            *b = b.powf(e);
                        });

                    give_temp(pool, exponent);
                },

                Node::Min(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut right_vals = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut right_vals, pool);

                    Zip::from(&mut *out)
                        .and(&right_vals)
                        .for_each(|b, &r| {
                            *b = Fprec::min(*b, r);
                        });

                    give_temp(pool, right_vals);
                },

                Node::Max(left, right) => {
                    left.eval_batch_vectorized(data, context, out, pool);

                    let mut right_vals = take_temp(pool, out.len());
                    right.eval_batch_vectorized(data, context, &mut right_vals, pool);

                    Zip::from(&mut *out)
                        .and(&right_vals)
                        .for_each(|b, &r| {
                            *b = Fprec::max(*b, r);
                        });

                    give_temp(pool, right_vals);
                },

                Node::Constant(val) => out.fill(*val),
                Node::Variable(index, _) => out.assign(&data.column(*index)),
                _ => unreachable!(),
            };
            // Save result in cache
            put_vector_cache(cache_key, out.clone());
            return;
        }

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
