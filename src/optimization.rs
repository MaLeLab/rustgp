use rand::Rng;

pub fn optimize_constants<O>(rng: &mut impl Rng, constants: &mut [f32], mut objective: O) where O: FnMut(&[f32]) -> f32{
    todo!()
}