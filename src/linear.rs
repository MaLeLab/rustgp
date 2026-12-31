use std::iter::zip;
#[cfg(feature = "simd")]
use wide::f32x8;

#[cfg(not(feature = "simd"))]
pub(crate) fn linear_scale(pred: &[f32], target: &[f32]) -> (f32, f32) {
    debug_assert_eq!(pred.len(), target.len());
    let mut a = 0.0;
    let mut b = 1.0;

    let mean_pred = pred.iter().sum::<f32>() / pred.len() as f32;
    if !mean_pred.is_finite(){
        return (a, b);
    }
    let mean_target = target.iter().sum::<f32>() / target.len() as f32;
    let threshold = pred.len() as f32 * f32::powf(10.0 * f32::EPSILON,2.0)*mean_pred*mean_pred;
    let s_pt = zip(pred, target).map(|(p, t)| (p - mean_pred) * (t - mean_target)).sum::<f32>();
    let s_pp =  pred.iter().map(|p| (p - mean_pred) * (p - mean_pred)).sum::<f32>();
    if s_pp > threshold {
        b = s_pt/s_pp;
        a = mean_target - b * mean_pred;
    } else {
        a = mean_target;
        b = 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        a = 0f32;
        b = 1f32;
    }
    (a, b)
}

#[cfg(feature = "simd")]
pub(crate) fn linear_scale(pred: &[f32], target: &[f32]) -> (f32, f32) {
    debug_assert_eq!(pred.len(), target.len());
    let mut a = 0.0;
    let mut b = 1.0;

    let pred_simd = pred.chunks_exact(8*2);
    let target_simd = target.chunks_exact(8*2);
    let p_rem = pred_simd.remainder();
    let t_rem = target_simd.remainder();
    let mut p_acc1 = f32x8::ZERO;
    let mut p_acc2 = f32x8::ZERO;
    let mut t_acc1 = f32x8::ZERO;
    let mut t_acc2 = f32x8::ZERO;

    for (p,t) in zip(pred_simd, target_simd) {
        let (p1,p2) = p.split_at(8);
        let p1 = f32x8::from(p1);
        let p2 = f32x8::from(p2);
        let (t1,t2) = t.split_at(8);
        let t1 = f32x8::from(t1);
        let t2 = f32x8::from(t2);
        p_acc1 += p1;
        p_acc2 += p2;
        t_acc1 += t1;
        t_acc2 += t2;
    }

    let mut mean_pred = reduce(p_acc1);
    mean_pred += reduce(p_acc2);
    mean_pred += p_rem.iter().sum::<f32>();
    mean_pred /= pred.len() as f32;
    if !mean_pred.is_finite(){
        return (a, b);
    }
    let mut mean_target = t_rem.iter().sum::<f32>();
    mean_target += reduce(t_acc1);
    mean_target += reduce(t_acc2);
    mean_target /= pred.len() as f32;

    let threshold = pred.len() as f32 * f32::powf(10.0 * f32::EPSILON,2.0)*mean_pred*mean_pred;

    let pred_simd = pred.chunks_exact(8*2);
    let target_simd = target.chunks_exact(8*2);
    let p_rem = pred_simd.remainder();
    let t_rem = target_simd.remainder();
    let mut spt1 = f32x8::ZERO;
    let mut spt2 = f32x8::ZERO;
    let mut spp1 = f32x8::ZERO;
    let mut spp2 = f32x8::ZERO;
    let mp = f32x8::splat(mean_pred);
    let mt = f32x8::splat(mean_target);

    for (p,t) in zip(pred_simd, target_simd) {
        let (p1,p2) = p.split_at(8);
        let p1 = f32x8::from(p1);
        let p2 = f32x8::from(p2);
        let (t1,t2) = t.split_at(8);
        let t1 = f32x8::from(t1);
        let t2 = f32x8::from(t2);
        let dp1 = p1 - mp;
        let dp2 = p2 - mp;
        let dt1 = t1 - mt;
        let dt2 = t2 - mt;
        spt1 = dp1.mul_add(dt1, spt1);
        spt2 = dp2.mul_add(dt2, spt2);
        spp1 = dp1.mul_add(dp1, spp1);
        spp2 = dp2.mul_add(dp2, spp2);
    }

    let mut s_pt = reduce(spt1);
    s_pt += reduce(spt2);
    let mut s_pp =  reduce(spp1);
    s_pp +=  reduce(spp2);

    s_pt += zip(p_rem, t_rem).map(|(p, t)| (p - mean_pred) * (t - mean_target)).sum::<f32>();
    s_pp +=  p_rem.iter().map(|p| (p - mean_pred) * (p - mean_pred)).sum::<f32>();

    if s_pp > threshold {
        b = s_pt/s_pp;
        a = mean_target - b * mean_pred;
    } else {
        a = mean_target;
        b = 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        a = 0f32;
        b = 1f32;
    }
    (a, b)
}

#[cfg(feature = "simd")]
fn reduce(x: f32x8) -> f32 {
    x.to_array().iter().map(|t| *t as f64).sum::<f64>() as f32
}