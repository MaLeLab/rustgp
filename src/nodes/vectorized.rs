use ndarray::{Array1, Array2, ArrayView2};
use crate::nodes::cache::{create_vector_cache_key, get_vector_cache, put_vector_cache};
use super::core::Node;

pub trait VectorizedEval {
    //fn eval_vectorized(&self, data: ArrayView2<f64>) -> Array1<f64>;
    fn eval_batch_vectorized(&self, data: ArrayView2<f64>) -> Vec<f64>;
    fn eval_vectorized_cached(&self, data: ArrayView2<f64>) -> Array1<f64>;

}

impl VectorizedEval for Node {
    // fn eval_vectorized(&self, data: ArrayView2<f64>) -> Array1<f64> {
    //     match self {
    //         Node::Constant(val) => Array1::from_elem(data.nrows(), *val),
    // 
    //         Node::Variable(index, _) => {
    //             if *index < data.ncols() {
    //                 data.column(*index).to_owned()
    //             } else {
    //                 panic!("Indice variabile fuori limite");
    //             }
    //         },
    // 
    //         Node::Sum(left, right) => {
    //             left.eval_vectorized(data) + right.eval_vectorized(data)
    //         },
    // 
    //         Node::Sub(left, right) => {
    //             left.eval_vectorized(data) - right.eval_vectorized(data)
    //         },
    // 
    //         Node::Mul(left, right) => {
    //             left.eval_vectorized(data) * right.eval_vectorized(data)
    //         },
    // 
    //         Node::Div(left, right) => {
    //             let numerator = left.eval_vectorized(data);
    //             let denominator = right.eval_vectorized(data);
    //             numerator.mapv(|n| n) / denominator.mapv(|d| {
    //                 if d.abs() < f64::EPSILON { f64::INFINITY } else { d }
    //             })
    //         },
    // 
    //         Node::Sin(node) => {
    //             node.eval_vectorized(data).mapv(|x| x.sin())
    //         },
    // 
    //         Node::Cos(node) => {
    //             node.eval_vectorized(data).mapv(|x| x.cos())
    //         },
    // 
    //         Node::Exp(node) => {
    //             node.eval_vectorized(data).mapv(|x| x.exp())
    //         },
    // 
    //         Node::Log(node) => {
    //             node.eval_vectorized(data).mapv(|x| {
    //                 if x <= 0.0 { f64::NEG_INFINITY } else { x.ln() }
    //             })
    //         },
    // 
    //         Node::Sqrt(node) => {
    //             node.eval_vectorized(data).mapv(|x| {
    //                 if x < 0.0 { f64::NAN } else { x.sqrt() }
    //             })
    //         },
    // 
    //         Node::Abs(node) => {
    //             node.eval_vectorized(data).mapv(|x| x.abs())
    //         },
    // 
    //         Node::Pow(left, right) => {
    //             let base = left.eval_vectorized(data);
    //             let exponent = right.eval_vectorized(data);
    //             base.into_iter()
    //                 .zip(exponent.into_iter())
    //                 .map(|(b, e)| b.powf(e))
    //                 .collect::<Array1<f64>>()
    //         },
    // 
    //         Node::Min(left, right) => {
    //             let left_vals = left.eval_vectorized(data);
    //             let right_vals = right.eval_vectorized(data);
    //             left_vals.into_iter()
    //                 .zip(right_vals.into_iter())
    //                 .map(|(l, r)| f64::min(l, r))
    //                 .collect::<Array1<f64>>()
    //         },
    // 
    //         Node::Max(left, right) => {
    //             let left_vals = left.eval_vectorized(data);
    //             let right_vals = right.eval_vectorized(data);
    //             left_vals.into_iter()
    //                 .zip(right_vals.into_iter())
    //                 .map(|(l, r)| f64::max(l, r))
    //                 .collect::<Array1<f64>>()
    //         },
    //     }
    // }
    fn eval_vectorized_cached(&self, data: ArrayView2<f64>) -> Array1<f64> {

        let node_hash = self.calculate_hash();
        let cache_key = create_vector_cache_key(node_hash, &data);

        // Controlla se il risultato è già in cache
        if let Some(cached_result) = get_vector_cache(&cache_key) {
            return cached_result;
        }

        // Calcola il risultato usando la valutazione con cache sui figli
        let result = match self {
            Node::Constant(val) => Array1::from_elem(data.nrows(), *val),

            Node::Variable(index, _) => {
                if *index < data.ncols() {
                    data.column(*index).to_owned()
                } else {
                    panic!("Indice variabile fuori limite");
                }
            },

            Node::Sum(left, right) => {
                left.eval_vectorized_cached(data) + right.eval_vectorized_cached(data)
            },

            Node::Sub(left, right) => {
                left.eval_vectorized_cached(data) - right.eval_vectorized_cached(data)
            },

            Node::Mul(left, right) => {
                left.eval_vectorized_cached(data) * right.eval_vectorized_cached(data)
            },

            Node::Div(left, right) => {
                let numerator = left.eval_vectorized_cached(data);
                let denominator = right.eval_vectorized_cached(data);
                numerator.mapv(|n| n) / denominator.mapv(|d| {
                    if d.abs() < f64::EPSILON { f64::INFINITY } else { d }
                })
            },

            Node::Sin(node) => {
                node.eval_vectorized_cached(data).mapv(|x| x.sin())
            },

            Node::Cos(node) => {
                node.eval_vectorized_cached(data).mapv(|x| x.cos())
            },

            Node::Exp(node) => {
                node.eval_vectorized_cached(data).mapv(|x| x.exp())
            },

            Node::Log(node) => {
                node.eval_vectorized_cached(data).mapv(|x| {
                    if x <= 0.0 { f64::NEG_INFINITY } else { x.ln() }
                })
            },

            Node::Sqrt(node) => {
                node.eval_vectorized_cached(data).mapv(|x| {
                    if x < 0.0 { f64::NAN } else { x.sqrt() }
                })
            },

            Node::Abs(node) => {
                node.eval_vectorized_cached(data).mapv(|x| x.abs())
            },

            Node::Pow(left, right) => {
                let base = left.eval_vectorized_cached(data);
                let exponent = right.eval_vectorized_cached(data);
                base.into_iter()
                    .zip(exponent.into_iter())
                    .map(|(b, e)| b.powf(e))
                    .collect::<Array1<f64>>()
            },

            Node::Min(left, right) => {
                let left_vals = left.eval_vectorized_cached(data);
                let right_vals = right.eval_vectorized_cached(data);
                left_vals.into_iter()
                    .zip(right_vals.into_iter())
                    .map(|(l, r)| f64::min(l, r))
                    .collect::<Array1<f64>>()
            },

            Node::Max(left, right) => {
                let left_vals = left.eval_vectorized_cached(data);
                let right_vals = right.eval_vectorized_cached(data);
                left_vals.into_iter()
                    .zip(right_vals.into_iter())
                    .map(|(l, r)| f64::max(l, r))
                    .collect::<Array1<f64>>()
            },
        };
        if self.is_leaf() {
            return result;
        }
        // Salva il risultato in cache
        put_vector_cache(cache_key, result.clone());
        result
    }


    fn eval_batch_vectorized(&self, data: ArrayView2<f64>) -> Vec<f64> {
        if data.is_empty() {
            return Vec::new();
        }
        self.eval_vectorized_cached(data).into_raw_vec()
    }
}

pub fn vectorize_data(data: &[Vec<f64>]) -> Result<Array2<f64>, String> {
    if data.is_empty() {
        return Ok(Array2::zeros((0, 0)));
    }

    let rows = data.len();
    let cols = data[0].len();
    
    for (i, row) in data.iter().enumerate() {
        if row.len() != cols {
            return Err(format!("Riga {} ha {} colonne, aspettate {}", i, row.len(), cols));
        }
    }

    let mut array_data = Vec::with_capacity(rows * cols);
    for row in data {
        array_data.extend_from_slice(row);
    }

    Array2::from_shape_vec((rows, cols), array_data)
        .map_err(|e| format!("Errore nella conversione a Array2: {}", e))
}
