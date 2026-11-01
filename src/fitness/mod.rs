#[cfg(not(feature = "simd"))]
pub mod fitness;
#[cfg(feature = "simd")]
pub mod fitness_simd;

#[cfg(not(feature = "simd"))]
pub use fitness::*;
#[cfg(feature = "simd")]
pub use fitness_simd::*;