#[cfg(not(feature = "float32"))]
pub type Fprec = f64;
#[cfg(feature = "float32")]
pub type Fprec = f32;