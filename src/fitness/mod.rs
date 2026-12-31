/// Scalar implementations of the fitness functions.
#[cfg(not(feature = "simd"))]
pub(crate) mod fitness;
/// SIMD implementations of the fitness functions.
#[cfg(feature = "simd")]
pub(crate) mod fitness_simd;

#[cfg(not(feature = "simd"))]
pub(crate) use fitness::*;
#[cfg(feature = "simd")]
pub(crate) use fitness_simd::*;