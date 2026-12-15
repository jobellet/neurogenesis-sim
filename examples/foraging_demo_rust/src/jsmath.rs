//! Math as the browser computes it, so that brain development gives the same result as the HTML version.
//! V8 (Chrome, Node) computes Math.exp, log, pow, sin, cos, tanh with fdlibm ports; the `libm` crate is a port of the same
//! code (FreeBSD msun). Math.hypot in V8 scales by the largest value and sums with Kahan compensation.

pub fn hypot(v: &[f64]) -> f64 {
    let mut max = 0.0f64;
    for &x in v {
        if x.is_nan() { return f64::NAN; }
        let a = x.abs();
        if a > max { max = a; }
    }
    if max == f64::INFINITY { return f64::INFINITY; }
    if max == 0.0 { return 0.0; }
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for &x in v {
        let n = x.abs() / max;
        let summand = n * n - comp;
        let prelim = sum + summand;
        comp = (prelim - sum) - summand;
        sum = prelim;
    }
    sum.sqrt() * max
}

/// Method-call forms (`x.jexp()`), so that code ported from JavaScript keeps its shape.
pub trait JsMath {
    fn jexp(self) -> f64;
    fn jln(self) -> f64;
    fn jsin(self) -> f64;
    fn jcos(self) -> f64;
    fn jtanh(self) -> f64;
    fn jpowf(self, y: f64) -> f64;
    fn jhypot(self, y: f64) -> f64;
}
impl JsMath for f64 {
    #[inline] fn jexp(self) -> f64 { libm::exp(self) }
    #[inline] fn jln(self) -> f64 { libm::log(self) }
    #[inline] fn jsin(self) -> f64 { libm::sin(self) }
    #[inline] fn jcos(self) -> f64 { libm::cos(self) }
    #[inline] fn jtanh(self) -> f64 { libm::tanh(self) }
    #[inline] fn jpowf(self, y: f64) -> f64 { libm::pow(self, y) }
    #[inline] fn jhypot(self, y: f64) -> f64 { hypot(&[self, y]) }
}
