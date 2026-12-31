use ndarray::{Array1, Array2, ArrayView2, Zip};
use crate::nodes::cache::{EvalCache, EvaluationContext};
use super::core::{HashMemo, Node};

/// Evaluates an expression for all rows of a feature matrix.
pub(crate) trait VectorizedEval {
    /// Writes one prediction per row of `data` into `out`.
    ///
    /// Use an output array and temporary buffers with one element per row.
    /// Start with an empty `pool` and `hash_memo` for a new tree. A cache entry
    /// depends on the expression and context, so use a fresh cache when replacing
    /// the data for an existing context.
    ///
    /// # Panics
    ///
    /// The [`Node`] implementation can panic if a feature index is out of bounds
    /// or the buffer lengths do not match the row count.
    fn eval_batch_vectorized(&self, data: ArrayView2<f32>, context: EvaluationContext, out: &mut Array1<f32>, pool: &mut Vec<Array1<f32>>, hash_memo: &mut HashMemo, cache: &EvalCache);

}

fn take_temp(pool: &mut Vec<Array1<f32>>, len: usize) -> Array1<f32> {
    pool.pop().unwrap_or_else(|| Array1::zeros(len))
}

fn give_temp(pool: &mut Vec<Array1<f32>>, buf: Array1<f32>) {
    pool.push(buf);
}

impl VectorizedEval for Node {

    fn eval_batch_vectorized(&self, data: ArrayView2<f32>, context: EvaluationContext, out: &mut Array1<f32>, pool: &mut Vec<Array1<f32>>, hash_memo: &mut HashMemo, cache: &EvalCache) {

        if self.is_leaf() {
            match self {
                Node::Constant(val) => out.fill(*val),
                Node::Variable(index, _) => out.assign(&data.column(*index)),
                _ => {}
            }
            return;
        }

        let node_hash = self.calculate_hash_cached(hash_memo);
        let cache_key = (context, node_hash);

        // Check if result is already in cache
        if let Some(cached_result) = cache.get(&cache_key) {
            out.assign(&cached_result);
            return;
        }

        // Calculate result using cached evaluation on children
        match self {

            Node::Sum(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut rhs = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut rhs, pool, hash_memo, cache);

                *out += &rhs;
                give_temp(pool, rhs);
            },

            Node::Sub(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut rhs = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut rhs, pool, hash_memo, cache);

                *out -= &rhs;
                give_temp(pool, rhs);
            },

            Node::Mul(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut rhs = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut rhs, pool, hash_memo, cache);

                Zip::from(&mut *out)
                    .and(&rhs)
                    .for_each(|o, &r| *o *= r);

                give_temp(pool, rhs);
            },

            Node::Div(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut rhs = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut rhs, pool, hash_memo, cache);

                *out /= &rhs;
                give_temp(pool, rhs);
            },

            Node::Sin(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.sin());
            },

            Node::Cos(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.cos());
            },

            Node::Exp(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.exp());
            },

            Node::Log(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.ln());
            },

            Node::Sqrt(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.sqrt());
            },

            Node::Abs(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.abs());
            },

            Node::ReLU(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| if x < 0.0 { 0.0 } else { x });
            },

            Node::Tanh(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x.tanh());
            },

            Node::Sigmoid(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| 1.0 / (1.0 + (-x).exp()));
            },

            Node::Square(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x| x * x);
            },

            Node::Cube(node) => {
                node.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);
                out.mapv_inplace(|x|  x * x * x);
            },

            Node::Pow(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut exponent = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut exponent, pool, hash_memo, cache);

                Zip::from(&mut *out)
                    .and(&exponent)
                    .for_each(|b, &e| {
                        *b = b.powf(e);
                    });

                give_temp(pool, exponent);
            },

            Node::Min(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut right_vals = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut right_vals, pool, hash_memo, cache);

                Zip::from(&mut *out)
                    .and(&right_vals)
                    .for_each(|b, &r| {
                        *b = f32::min(*b, r);
                    });

                give_temp(pool, right_vals);
            },

            Node::Max(left, right) => {
                left.eval_batch_vectorized(data, context, out, pool, hash_memo, cache);

                let mut right_vals = take_temp(pool, out.len());
                right.eval_batch_vectorized(data, context, &mut right_vals, pool, hash_memo, cache);

                Zip::from(&mut *out)
                    .and(&right_vals)
                    .for_each(|b, &r| {
                        *b = f32::max(*b, r);
                    });

                give_temp(pool, right_vals);
            },

            _ => unreachable!(),
        };
        // Save result in cache
        cache.insert(cache_key, out.clone());

    }

}

/// Copies rows into a matrix with observations along the first axis.
///
/// An empty input produces a zero-by-zero matrix.
///
/// # Errors
///
/// Returns an error if row widths differ or the matrix shape is invalid.
pub(crate) fn vectorize_data(data: &[Vec<f32>]) -> Result<Array2<f32>, String> {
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

#[cfg(test)]
mod vectorized_tests {
    use super::*;
    use ndarray::{array, Array1};

    fn make_data() -> Array2<f32> {
        array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    }

    #[test]
    fn test_leaf_nodes() {
        let cache = EvalCache::new(256);
        let data = make_data();
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Costante
        let node = Node::Constant(10.0);
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![10.0, 10.0, 10.0]);

        // Variabile colonna 0
        let node = Node::Variable(0, Some("x".into()));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![1.0, 3.0, 5.0]);

        // Variabile colonna 1
        let node = Node::Variable(1, Some("y".into()));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_binary_operations() {
        let cache = EvalCache::new(256);
        let data = make_data();
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Somma: x + y
        let node = Node::Sum(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![3.0, 7.0, 11.0]);

        // Sottrazione: x - y
        let node = Node::Sub(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![-1.0, -1.0, -1.0]);

        // Moltiplicazione: x * y
        let node = Node::Mul(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![2.0, 12.0, 30.0]);

        // Divisione: x / y
        let node = Node::Div(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![0.5, 0.75, 5.0/6.0]);
    }

    #[test]
    fn test_unary_operations() {
        let cache = EvalCache::new(256);
        let data = array![[2.0], [0.0], [-1.0]];
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Square
        let node = Node::Square(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![4.0, 0.0, 1.0]);

        // Cube
        let node = Node::Cube(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![8.0, 0.0, -1.0]);

        // Abs
        let node = Node::Abs(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![2.0, 0.0, 1.0]);

        // ReLU
        let node = Node::ReLU(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![2.0, 0.0, 0.0]);
    }

    #[test]
    fn test_transcendental_functions() {
        let cache = EvalCache::new(256);
        let data = array![[0.0], [1.0]];
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Sin
        let node = Node::Sin(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 0.0).abs() < 1e-10);
        let x: f32 = 1.0;
        assert!((out[1] - x.sin()).abs() < 1e-10);

        // Cos
        let node = Node::Cos(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 1.0).abs() < 1e-10);
        let x: f32 = 1.0;
        assert!((out[1] - x.cos()).abs() < 1e-10);

        // Exp
        let node = Node::Exp(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 1.0).abs() < 1e-10);
        let x: f32 = 1.0;
        assert!((out[1] - x.exp()).abs() < 1e-10);

        // Tanh
        let node = Node::Tanh(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 0.0).abs() < 1e-10);
        let x: f32 = 1.0;
        assert!((out[1] - x.tanh()).abs() < 1e-10);

        // Sigmoid
        let node = Node::Sigmoid(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 0.5).abs() < 1e-10);
        let x: f32 = 1.0;
        assert!((out[1] - (1.0 / (1.0 + (-x).exp()))).abs() < 1e-10);
    }

    #[test]
    fn test_log_and_sqrt_edge_cases() {
        let cache = EvalCache::new(256);
        let data = array![[1.0], [4.0], [-1.0], [0.0]];
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Log
        let node = Node::Log(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 0.0).abs() < 1e-10);
        let x: f32 = 4.0;
        assert!((out[1] - x.ln()).abs() < 1e-10);
        assert!(out[2].is_nan());
        assert_eq!(out[3], f32::NEG_INFINITY);

        // Sqrt
        let node = Node::Sqrt(Box::new(Node::Variable(0, Some("x".into()))));
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert!((out[0] - 1.0).abs() < 1e-10);
        assert!((out[1] - 2.0).abs() < 1e-10);
        assert!(out[2].is_nan());
        assert!((out[3] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_division_by_zero() {
        let cache = EvalCache::new(256);
        let data = array![[1.0], [0.0]];
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        let node = Node::Div(
            Box::new(Node::Constant(1.0)),
            Box::new(Node::Variable(0, Some("x".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], f32::INFINITY);
    }

    #[test]
    fn test_pow_min_max() {
        let cache = EvalCache::new(256);
        let data = array![[2.0, 3.0], [4.0, 2.0]];
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Pow: x^y
        let node = Node::Pow(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![8.0, 16.0]);

        // Min
        let node = Node::Min(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![2.0, 2.0]);

        // Max
        let node = Node::Max(
            Box::new(Node::Variable(0, Some("x".into()))),
            Box::new(Node::Variable(1, Some("y".into()))),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, array![3.0, 4.0]);
    }

    #[test]
    fn test_complex_expression() {
        let cache = EvalCache::new(256);
        let data = make_data();
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // (x * 2) + (y - 1)
        let node = Node::Sum(
            Box::new(Node::Mul(
                Box::new(Node::Variable(0, Some("x".into()))),
                Box::new(Node::Constant(2.0)),
            )),
            Box::new(Node::Sub(
                Box::new(Node::Variable(1, Some("y".into()))),
                Box::new(Node::Constant(1.0)),
            )),
        );
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        // x=1,y=2: (1*2)+(2-1) = 3
        // x=3,y=4: (3*2)+(4-1) = 9
        // x=5,y=6: (5*2)+(6-1) = 15
        assert_eq!(out, array![3.0, 9.0, 15.0]);
    }

    #[test]
    fn test_buffer_pool_reuse() {
        let cache = EvalCache::new(256);
        let data = make_data();
        let ctx = EvaluationContext::Training;
        let mut out = Array1::<f32>::zeros(data.nrows());
        let mut pool = Vec::new();
        let mut hash_memo = HashMemo::default();

        // Espressione che richiede buffer temporanei
        let node = Node::Sum(
            Box::new(Node::Mul(
                Box::new(Node::Variable(0, Some("x".into()))),
                Box::new(Node::Variable(1, Some("y".into()))),
            )),
            Box::new(Node::Div(
                Box::new(Node::Variable(0, Some("x".into()))),
                Box::new(Node::Variable(1, Some("y".into()))),
            )),
        );

        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);

        let expected = array![2.5, 12.75, 30.0 + 5.0 / 6.0];
        assert_eq!(out, expected);
        assert!(!pool.is_empty());
        let pool_size = pool.len();

        // Una cache vuota forza il ricalcolo con i buffer già disponibili.
        let cache = EvalCache::new(256);
        out.fill(f32::NAN);
        node.eval_batch_vectorized(data.view(), ctx, &mut out, &mut pool, &mut hash_memo, &cache);
        assert_eq!(out, expected);
        assert_eq!(pool.len(), pool_size);
    }

    #[test]
    fn test_vectorize_data_helper() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
        ];

        let result = vectorize_data(&data).unwrap();
        assert_eq!(result.shape(), &[2, 3]);
        assert_eq!(result[[0, 0]], 1.0);
        assert_eq!(result[[0, 2]], 3.0);
        assert_eq!(result[[1, 1]], 5.0);

        // Test con dati vuoti
        let empty: Vec<Vec<f32>> = vec![];
        let result = vectorize_data(&empty).unwrap();
        assert_eq!(result.shape(), &[0, 0]);

        // Test con righe di lunghezza diversa (errore)
        let invalid = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0, 5.0],
        ];
        assert!(vectorize_data(&invalid).is_err());
    }
}