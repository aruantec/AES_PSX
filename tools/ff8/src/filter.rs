// Separable cubic reconstruction with a limited overshoot. For field
// graphics, use the actual map neighbors supplied as a two-pixel gutter.
pub type Color = [u8; 4];
pub fn color(word: u16) -> Color {
    let c = |shift: u32| {
        let v = ((word >> shift) & 31) as u8;
        (v << 3) | (v >> 2)
    };
    [c(0), c(5), c(10), if word == 0 { 0 } else { 255 }]
}
fn cubic(a: i32, b: i32, c: i32, d: i32, t: i32) -> i32 {
    // t in twelfths, Catmull-Rom with a slight negative lobe boost.
    let lo = b.min(c) - 5;
    let hi = b.max(c) + 5;
    let v = b * 3456
        + t * (144 * (c - a) + t * (12 * (2 * a - 5 * b + 4 * c - d) + t * (3 * (b - c) + d - a)));
    ((v + 1728) / 3456).clamp(lo, hi)
}
fn axis(p: [Color; 4], t: i32) -> Color {
    let center = if t <= 6 { p[1] } else { p[2] };
    if center[3] == 0 {
        return [0; 4];
    }
    let mut res = center;
    let sample = |i: usize, k: usize| {
        if p[i][3] == 0 {
            center[k] as i32
        } else {
            p[i][k] as i32
        }
    };
    for k in 0..3 {
        res[k] =
            cubic(sample(0, k), sample(1, k), sample(2, k), sample(3, k), t).clamp(0, 255) as u8;
    }
    res
}
pub fn resize<const SCALE: usize>(w: usize, h: usize, get: impl Fn(i32, i32) -> Color) -> Vec<u8> {
    let span = |n: usize| {
        let at = (n * 12 / SCALE) as i32 + 6 / SCALE as i32 - 6;
        (at.div_euclid(12), at.rem_euclid(12))
    };
    let width = w * SCALE;
    let mut rows = Vec::with_capacity(width * (h + 4));
    for y in -2..h as i32 + 2 {
        for x in 0..width {
            let (i, t) = span(x);
            rows.push(axis(
                [get(i - 1, y), get(i, y), get(i + 1, y), get(i + 2, y)],
                t,
            ));
        }
    }
    let mut out = Vec::with_capacity(width * h * SCALE * 4);
    for y in 0..h * SCALE {
        let (j, t) = span(y);
        for x in 0..width {
            let p = (j + 1) as usize * width + x;
            let col = axis(
                [
                    rows[p],
                    rows[p + width],
                    rows[p + 2 * width],
                    rows[p + 3 * width],
                ],
                t,
            );
            out.extend_from_slice(&col);
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mask() {
        for n in [2, 3] {
            let f = |x: i32, _| if x == 0 { color(31) } else { color(0) };
            let out = if n == 2 {
                resize::<2>(2, 1, f)
            } else {
                resize::<3>(2, 1, f)
            };
            for (i, p) in out.chunks_exact(4).enumerate() {
                assert_eq!(p[3] != 0, i % (2 * n) < n);
            }
        }
    }
}
