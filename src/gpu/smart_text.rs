//! Smart HD Text is a presentation-only pass. Identify small glyphs from
//! their draw-time coverage and placement, then replace staircase edges
//! with subpixel trapezoids in the existing host draw stream.

use super::{HwOp, HwPrim, hw_flags as f, texel_at};

const MAX_SIDE: usize = 24;
const MAX_CANDIDATES: usize = 512;
const MAX_EXTRA_OPS: usize = 4096;

#[derive(Default)]
pub(super) struct Detector {
    glyphs: Vec<Glyph>,
}

struct Glyph {
    op: usize,
    rows: [Row; MAX_SIDE],
    ink: usize,
    enhance: bool,
}

fn dimensions(p: &HwPrim) -> Option<(usize, usize)> {
    if p.n != 4
        || p.flags & f::TEXTURED == 0
        || p.flags & (f::GOURAUD | f::XFLIP | f::YFLIP | f::LINE) != 0
        || p.texwin & 0x3ff != 0
        || p.tpage & 0x100 != 0
    {
        return None;
    }
    let [a, b, c, d] = p.verts;
    let (w, h) = (b.x - a.x, c.y - a.y);
    if !(3..=MAX_SIDE as i16).contains(&w)
        || !(6..=MAX_SIDE as i16).contains(&h)
        || w * 2 > h * 3
        || a.u + w > 256
        || a.v + h > 256
    {
        return None;
    }
    // Both GP0 sprites and untransformed FT4s can carry bitmap fonts.
    if [(a, 0, 0), (b, w, 0), (c, 0, h), (d, w, h)]
        .iter()
        .any(|&(v, x, y)| {
            v.xf != (a.x + x) as f32 || v.yf != (a.y + y) as f32 || v.u != a.u + x || v.v != a.v + y
        })
    {
        return None;
    }
    Some((w as usize, h as usize))
}

#[derive(Clone, Copy, Default)]
struct Row {
    solid: u32,
    light: u32,
}

impl Row {
    // At a shared row boundary, join matching edges halfway between
    // texel centers. Keep one-pixel stems, counters and junctions sharp
    // when there's no unique continuation in the adjacent row.
    fn edge(self, other: Self, x: usize, width: usize) -> f32 {
        let bit = 1u32 << x;
        let (a, b) = if (self.light ^ (self.light << 1)) & bit != 0 {
            (self.light, other.light)
        } else {
            (self.solid, other.solid)
        };
        let matching = if a & bit != 0 {
            b & !(b << 1)
        } else {
            (b << 1) & !b
        };
        if matching & bit != 0 {
            return x as f32;
        }
        let left = matching & (bit >> 1) != 0;
        let right = matching & (bit << 1) != 0;
        (x as f32 + 0.5 * (right as i32 - left as i32) as f32).clamp(0.0, width as f32)
    }
}

impl Detector {
    pub(super) fn clear(&mut self) {
        self.glyphs.clear();
    }

    pub(super) fn observe(&mut self, op: usize, p: &HwPrim, vram: &[u16]) {
        if self.glyphs.len() >= MAX_CANDIDATES {
            return;
        }
        let Some((w, h)) = dimensions(p) else { return };
        let a = p.verts[0];
        let mut rows = [Row::default(); MAX_SIDE];
        let mut ink = 0;
        let mut palette = [0; 8];
        let mut colors = 0;
        for (y, row) in rows[..h].iter_mut().enumerate() {
            for x in 0..w {
                let Some((texel, _)) = texel_at(
                    vram,
                    p.texwin,
                    a.u as i32 + x as i32,
                    a.v as i32 + y as i32,
                    p.tpage as u32,
                    p.clut as u32,
                ) else {
                    continue;
                };
                // Antialiased fonts can use a whole grayscale ramp. Count
                // only distinct chromatic colors against the sprite limit.
                let rgb = [texel & 31, (texel >> 5) & 31, texel >> 10];
                if (rgb[0] != rgb[1] || rgb[1] != rgb[2]) && !palette[..colors].contains(&texel) {
                    if colors == palette.len() {
                        return;
                    }
                    palette[colors] = texel;
                    colors += 1;
                }
                row.solid |= 1 << x;
                // Keep bright strokes separate from an attached dark shadow.
                let peak = rgb[0].max(rgb[1]).max(rgb[2]);
                if peak >= 16 {
                    row.light |= 1 << x;
                }
                ink += 1;
            }
        }
        // A space or punctuation may belong to a line, but cannot prove it.
        if ink * 4 <= w * h * 3 {
            self.glyphs.push(Glyph {
                op,
                rows,
                ink,
                enhance: false,
            });
        }
    }

    pub(super) fn enhance(&mut self, ops: &mut Vec<HwOp>) {
        let mut rest = self.glyphs.as_mut_slice();
        let mut found = false;
        while rest.len() >= 3 {
            let mut n = 1;
            let mut direction = 0;
            while n < rest.len() && rest[n].op == rest[n - 1].op + 1 {
                let a = rest[n - 1].prim(ops);
                let b = rest[n].prim(ops);
                let dx = b.verts[0].x - a.verts[0].x;
                let height = a.verts[2].y - a.verts[0].y;
                if a.tpage != b.tpage
                    || a.clut != b.clut
                    || a.clip != b.clip
                    || a.verts[0].y != b.verts[0].y
                    || a.verts[2].y != b.verts[2].y
                    || !(2..=2 * height).contains(&dx.abs())
                    || (direction != 0 && dx.signum() != direction)
                {
                    break;
                }
                direction = dx.signum();
                n += 1;
            }
            let (line, tail) = rest.split_at_mut(n);
            if n >= 3 && is_text(line, ops) {
                for glyph in line {
                    glyph.enhance = glyph.ink != 0;
                }
                found = true;
            }
            rest = tail;
        }
        if !found {
            return;
        }
        let mut letters = self.glyphs.iter().filter(|g| g.enhance).peekable();
        let original = std::mem::take(ops);
        ops.reserve(original.len());
        let mut budget = MAX_EXTRA_OPS;
        for (i, op) in original.into_iter().enumerate() {
            if let HwOp::Prim(p) = &op
                && let Some(g) = letters.next_if(|g| g.op == i)
            {
                let start = ops.len();
                if budget > 0 && g.emit(p, ops) && ops.len() - start <= budget {
                    budget -= ops.len() - start;
                    continue;
                }
                ops.truncate(start);
            }
            ops.push(op);
        }
    }
}

impl Glyph {
    fn prim<'a>(&self, ops: &'a [HwOp]) -> &'a HwPrim {
        let HwOp::Prim(p) = &ops[self.op] else {
            unreachable!()
        };
        p
    }

    /// Replay one strip per continuous stroke. Use the original texture,
    /// CLUT, modulation, mask and blend mode, clamping taps to this strip.
    fn emit(&self, p: &HwPrim, ops: &mut Vec<HwOp>) -> bool {
        let a = p.verts[0];
        let w = (p.verts[1].x - a.x) as usize;
        let h = (p.verts[2].y - a.y) as usize;
        let mut changed = false;
        for y in 0..h {
            let row = self.rows[y];
            let above = self.rows[y.saturating_sub(1)];
            let below = self.rows[(y + 1).min(h - 1)];
            let mut edges = (row.solid ^ (row.solid << 1)) | (row.light ^ (row.light << 1));
            while edges != 0 {
                let start = edges.trailing_zeros() as usize;
                edges &= edges - 1;
                if row.solid & (1 << start) == 0 {
                    continue;
                }
                let end = edges.trailing_zeros() as usize;
                let mut strip = *p;
                strip.flags |= f::RECT;
                let u = a.u + start as i16;
                let v = a.v + y as i16;
                strip.uv_bounds = [u, v, a.u + end as i16 - 1, v];
                for (i, vertex) in strip.verts.iter_mut().enumerate() {
                    let x = if i & 1 == 0 { start } else { end };
                    let dy = (i >> 1) as i16;
                    let edge = row.edge(if dy == 0 { above } else { below }, x, w);
                    changed |= edge != x as f32;
                    vertex.x = a.x + x as i16;
                    vertex.y = a.y + y as i16 + dy;
                    vertex.xf = a.xf + edge;
                    vertex.yf = vertex.y as f32;
                    vertex.u = a.u + x as i16;
                    vertex.v = v + dy;
                }
                ops.push(HwOp::Prim(strip));
            }
        }
        changed
    }
}

fn is_text(line: &[Glyph], ops: &[HwOp]) -> bool {
    // Tile maps and banners often consist of sequential atlas slices.
    // Require three different non-trivial glyphs and independent placement.
    let mut distinct = [(0, 0); 3];
    let mut count = 0;
    let mut independent = false;
    for (i, g) in line.iter().enumerate() {
        let p = g.prim(ops);
        let a = p.verts[0];
        if i > 0 {
            let prev = line[i - 1].prim(ops).verts[0];
            independent |= a.v != prev.v || a.u - prev.u != a.x - prev.x;
        }
        if g.ink >= 5 && count < 3 && !distinct[..count].contains(&(a.u, a.v)) {
            distinct[count] = (a.u, a.v);
            count += 1;
        }
    }
    independent && count == 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;

    fn atlas(scale: u8, depth: u32) -> Gpu {
        let mut g = Gpu::new();
        g.set_hw_render(true);
        assert!(g.set_internal_scale(scale));
        g.gp0(0xe300_0000);
        g.gp0(0xe400_0000 | (511 << 10) | 1023);
        g.gp0(0xe100_0000 | 8 | (depth << 7)); // texture page x=512
        g.gp0(0xe200_0000);
        g.vram[1] = 0x7fff;
        g.vram[2] = 0x8000;
        // A diagonal stroke with dark shadow, a second diagonal and a stem.
        for y in 0..8 {
            for (u, index) in [(y, 1), (8 + 7 - y, 1), (18, 1), (y + 1, 2)] {
                if u == 8 && index == 2 {
                    continue;
                }
                let per_word = 4 >> depth;
                g.vram[y * 1024 + 512 + u / per_word] |=
                    index << ((u % per_word) * (16 / per_word));
            }
        }
        g
    }

    fn sprite(g: &mut Gpu, x: u32, u: u32) {
        g.gp0(0x7580_8080); // raw 8x8, palette at (0,0)
        g.gp0((64 << 16) | x);
        g.gp0(u);
    }

    fn line(g: &mut Gpu) {
        for (x, u) in [(54, 0), (47, 16), (40, 8)] {
            sprite(g, x, u);
        }
    }

    #[test]
    fn proportional_reverse_text_is_smoothed_only_in_host_output() {
        for depth in [0, 1] {
            for scale in [2, 4, 6, 8] {
                let mut native = atlas(scale, depth);
                assert!(!native.smart_hd_text());
                line(&mut native);
                assert_eq!(native.take_hw_ops().len(), 3);
                let mut g = atlas(scale, depth);
                g.set_smart_hd_text(true);
                line(&mut g);
                assert_eq!(g.pending_native().len(), 3);
                let ops = g.take_hw_ops();
                assert!(ops.len() > 3);
                let HwOp::Prim(p) = &ops[0] else { panic!() };
                assert_eq!(p.uv_bounds, [0, 0, 0, 0]);
                assert_eq!(p.verts.map(|v| v.xf), [54.0, 55.0, 54.5, 55.5]);
                assert_eq!(p.verts.map(|v| v.yf), [64.0, 64.0, 65.0, 65.0]);
                assert_eq!(p.flags, f::TEXTURED | f::RECT | f::RAW);
                native.sync_native_vram();
                g.sync_native_vram();
                assert!(native.vram == g.vram);
                assert_eq!(g.vram[64 * 1024 + 54], 0x7fff);
                assert_eq!(g.vram[64 * 1024 + 55], 0x8000);
            }
        }
    }

    #[test]
    fn grayscale_ramps_are_allowed_but_colorful_sprite_sequences_are_not() {
        for gray in [true, false] {
            let mut g = atlas(4, 0);
            g.set_smart_hd_text(true);
            for i in 1..=15 {
                g.vram[i] = if gray { i as u16 * 0x421 } else { i as u16 };
            }
            // Give the first diagonal and shadow fifteen distinct ink colors.
            for y in 0..8 {
                let row = y * 1024 + 512;
                g.vram[row..row + 2].fill(0);
                for x in y..=(y + 1).min(7) {
                    g.vram[row + x / 4] |= ((y + x + 1) as u16) << ((x % 4) * 4);
                }
            }
            line(&mut g);
            assert_eq!(g.take_hw_ops().len() > 3, gray);
        }
    }

    #[test]
    fn isolated_icons_sequential_tiles_and_opaque_sprites_pass_through() {
        let mut g = atlas(4, 0);
        g.set_smart_hd_text(true);
        for u in [[0, 0, 0], [0, 8, 16], [8, 0, 8]] {
            for (i, u) in u.into_iter().enumerate() {
                sprite(&mut g, 40 + 8 * i as u32, u);
            }
            assert_eq!(g.take_hw_ops().len(), 3);
        }
        g.vram[0] = 0x1234;
        line(&mut g);
        assert_eq!(g.take_hw_ops().len(), 3);
    }

    #[test]
    fn native_scale_movie_and_disabled_paths_pass_through() {
        let mut g = atlas(1, 0);
        g.set_smart_hd_text(true);
        line(&mut g);
        assert_eq!(g.take_hw_ops().len(), 3);
        g.set_internal_scale(4);
        g.gp1(0x0800_0010);
        line(&mut g);
        assert_eq!(g.take_hw_ops().len(), 3);
        g.gp1(0x0800_0000);
        line(&mut g);
        g.set_smart_hd_text(false);
        assert_eq!(g.take_hw_ops().len(), 3);
    }

    #[test]
    fn palette_updates_and_state_restore_do_not_reuse_stale_coverage() {
        let mut emu = crate::Emulator::new(vec![0; 512 * 1024]);
        emu.bus.gpu = atlas(4, 0);
        emu.set_smart_hd_text(true);
        let state = emu.save_state();
        let g = &mut emu.bus.gpu;
        line(g);
        g.gp0(0xa000_0000);
        g.gp0(1);
        g.gp0(0x0001_0002);
        g.gp0(0);
        line(g);
        let ops = g.take_hw_ops();
        let pos = ops
            .iter()
            .position(|o| matches!(o, HwOp::Resolve { .. }))
            .unwrap();
        assert!(pos > 3);
        assert_eq!(ops.len() - pos - 1, 3);
        line(g);
        emu.load_state(&state).unwrap();
        assert!(emu.smart_hd_text());
        assert!(emu.take_gpu_hw_ops().is_empty());
        line(&mut emu.bus.gpu);
        assert!(emu.take_gpu_hw_ops().len() > 3);
    }
}
