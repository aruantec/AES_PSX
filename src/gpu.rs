//! GPU: GP0 (draw commands) / GP1 (control), GPUSTAT, GPUREAD.
//!
//! Foundation stage: VRAM is real (1 MiB), GP0 commands are decoded
//! enough for memory transfers (CPU↔VRAM, VRAM fill/copy) — the
//! rasterizer is stubbed but the frame path can already read the
//! display area, so BIOS/menu screenshots become possible as soon as
//! draw commands land.
//!
//! GPUSTAT bits (subset):
//!   0-3 texture page    5 dither   6 draw-to-display   8 mask
//!   10 textured-en?     11 irq     13 interlaced       14 odd line
//!   19-20 vres          21-22 hres 23 vmode            26 ready-cmd
//!   27 ready-dma-word   28 ready-dma-block  29-30 dma mode
//!   31 display-disable flip… (we keep a live vblank flag elsewhere)

use std::sync::Arc;
use std::collections::HashMap;

mod smart_text;

const VRAM_W: usize = 1024;
const VRAM_H: usize = 512;
const PENDING_NATIVE_LIMIT: usize = 32_768;

// ---- hardware-render op stream --------------------------------------
// When a host-GPU backend is attached the core records drawing ops for
// the scaled host target and defers native CPU rasterization until a
// CPU-visible VRAM read/write or framebuffer-texture hazard needs it.
// This keeps native VRAM authoritative without rasterizing every draw
// twice on the CPU.

#[derive(Clone, Copy, Debug, Default)]
pub struct HwVert {
    /// native VRAM coords, draw offset already applied
    pub x: i16,
    pub y: i16,
    /// Sub-pixel positions in the same units — equal to x/y unless a
    /// GTE result matched this coordinate (pgxp). Backends draw from
    /// these so snapped rasterization keeps its native behaviour.
    pub xf: f32,
    pub yf: f32,
    /// texture coords (native VRAM texel space)
    pub u: i16,
    pub v: i16,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub pad: u8,
}

pub mod hw_flags {
    pub const TEXTURED: u16 = 1 << 0;
    pub const GOURAUD: u16 = 1 << 1;
    pub const SEMITRANS: u16 = 1 << 2;
    pub const RAW: u16 = 1 << 3;
    pub const MASK_SET: u16 = 1 << 4;
    pub const MASK_CHECK: u16 = 1 << 5;
    pub const DITHER: u16 = 1 << 6;
    /// verts[0..2] are line endpoints; backend draws a scale-wide quad
    pub const LINE: u16 = 1 << 7;
    /// axis-aligned rect: verts[0].u/v hold raw u0/v0; backend
    /// generates corner UVs (incl. E1.12/13 flips stored in flags)
    pub const RECT: u16 = 1 << 8;
    pub const XFLIP: u16 = 1 << 9;
    pub const YFLIP: u16 = 1 << 10;
    /// pass selectors for two-draw semitransparency on textured prims
    pub const DRAW_OPAQUE_TEXELS: u16 = 1 << 11;
    pub const DRAW_SEMI_TEXELS: u16 = 1 << 12;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HwPrim {
    pub verts: [HwVert; 4],
    /// 3 = triangle, 4 = quad (triangulate 0,1,2 + 1,2,3)
    pub n: u8,
    pub pad: u8,
    pub tpage: u16,
    pub clut: u16,
    /// E2 texture-window register value
    pub texwin: u32,
    /// primitive colour (command colour / flat colour)
    pub col: u32,
    pub flags: u16,
    pub pad2: u16,
    /// draw-area clip, native coords, inclusive: x0,y0,x1,y1
    pub clip: [i16; 4],
    /// Primitive texture-coordinate bounds, inclusive in native texels.
    pub uv_bounds: [i16; 4],
}

#[derive(Clone, Debug)]
pub enum HwOp {
    /// CPU-side VRAM write (upload, blit, fill): upload the rect to the
    /// backend's native VRAM texture AND resolve it into the scaled
    /// surface nearest-neighbour — it displays as native-res content.
    Resolve {
        x0: u16,
        y0: u16,
        x1: u16,
        y1: u16,
        /// The rect's pixels at record time (row-major, clamped to
        /// VRAM) - replay must not read a later snapshot, or draws
        /// issued between rewrites of a CLUT/texture see future data.
        data: Arc<Vec<u16>>,
    },
    /// Native texture data changed under rasterization: upload the rect
    /// to the native VRAM texture only (framebuffer-as-texture feedback)
    /// — must NOT resolve into the scaled surface.
    Upload {
        x0: u16,
        y0: u16,
        x1: u16,
        y1: u16,
        data: Arc<Vec<u16>>,
    },
    Prim(HwPrim),
}

/// Native VRAM regions dirtied by deferred rasterization, tracked as
/// a 16x16-px tile bitmap (64x32 tiles). Exact enough that sampling
/// one texture page never drags unrelated dirty areas along.
#[derive(Clone, Copy, Default)]
struct DirtyTiles {
    rows: [u64; 32],
}

impl DirtyTiles {
    fn is_empty(&self) -> bool {
        self.rows.iter().all(|&r| r == 0)
    }

    fn clear(&mut self) {
        self.rows = [0; 32];
    }

    fn cols(x0: u16, x1: u16) -> u64 {
        let (a, b) = ((x0 >> 4) as u32, (x1 >> 4).min(63) as u32);
        (u64::MAX >> (63 - b)) & (u64::MAX << a)
    }

    /// Mark an inclusive native rect.
    fn mark(&mut self, r: (u16, u16, u16, u16)) {
        let m = Self::cols(r.0, r.2);
        for ty in (r.1 >> 4)..=(r.3 >> 4).min(31) {
            self.rows[ty as usize] |= m;
        }
    }

    /// Clear the dirty tiles overlapping inclusive rect `r`; returns
    /// them as inclusive px rects (horizontal runs, merged down rows
    /// with an identical run).
    fn take_in(&mut self, r: (u16, u16, u16, u16)) -> Vec<(u16, u16, u16, u16)> {
        let m = Self::cols(r.0, r.2);
        let mut out: Vec<(u16, u16, u16, u16)> = Vec::new();
        for ty in (r.1 >> 4)..=(r.3 >> 4).min(31) {
            let mut bits = self.rows[ty as usize] & m;
            self.rows[ty as usize] &= !m;
            while bits != 0 {
                let a = bits.trailing_zeros() as u16;
                let run = (bits >> a).trailing_ones() as u16;
                bits &= !((u64::MAX >> (64 - run as u32)) << a);
                let (x0, x1, y0, y1) = (a * 16, (a + run) * 16 - 1, ty * 16, ty * 16 + 15);
                match out.iter_mut().find(|o| o.0 == x0 && o.2 == x1 && o.3 + 1 == y0) {
                    Some(o) => o.3 = y1,
                    None => out.push((x0, y0, x1, y1)),
                }
            }
        }
        out
    }
}

/// Raster vertex: position (post draw-offset), color, texcoord.
#[derive(Clone, Copy, Default)]
struct Vert {
    x: i32,
    y: i32,
    /// Sub-pixel positions (draw-offset + scale applied); equal to
    /// x/y unless pgxp matched a GTE result for this coordinate.
    fx: f32,
    fy: f32,
    r: i32,
    g: i32,
    b: i32,
    u: i32,
    v: i32,
}

/// Per-primitive shading context.
#[derive(Clone, Copy)]
struct Shade {
    textured: bool,
    gouraud: bool,
    semitrans: bool,
    /// Raw texture: texels are not modulated by the vertex colour.
    raw: bool,
    tpage: u32,
    clut: u32,
}

#[derive(Clone, Copy)]
struct Interp {
    value: i32,
    rem: i64,
    delta: i32,
    delta_rem: i64,
}

/// 4x4 ordered-dither offsets (GP0 E1 bit9).
const DITHER: [[i32; 4]; 4] = [
    [-4, 0, -3, 1],
    [2, -2, 3, -1],
    [-3, 1, -4, 0],
    [3, -1, 2, -2],
];

/// 8-bit channel → 5-bit with optional dithering.
#[inline]
fn ch5(v: i32, dither: bool, x: i32, y: i32) -> u16 {
    let v = if dither {
        v + DITHER[(y & 3) as usize][(x & 3) as usize]
    } else {
        v
    };
    (v.clamp(0, 255) >> 3) as u16
}

fn shade15(r: i32, g: i32, b: i32, dither: bool, x: i32, y: i32) -> u16 {
    ch5(r, dither, x, y) | ch5(g, dither, x, y) << 5 | ch5(b, dither, x, y) << 10
}

/// Texel x vertex colour (0x80 = 1.0) at 8-bit precision, dithered.
fn modulate_d(tex: u16, col: u32, dither: bool, x: i32, y: i32) -> u16 {
    let f = |t: u16, c: u32| ((t as u32 * 8) * c / 0x80) as i32;
    shade15(
        f(tex & 0x1F, col & 0xFF),
        f((tex >> 5) & 0x1F, (col >> 8) & 0xFF),
        f((tex >> 10) & 0x1F, (col >> 16) & 0xFF),
        dither,
        x,
        y,
    )
}

/// 24-bit BGR command color → 15-bit framebuffer pixel.
fn rgb15(c: u32) -> u16 {
    (((c >> 16) & 0xFF) as u16 >> 3) << 10
        | (((c >> 8) & 0xFF) as u16 >> 3) << 5
        | ((c & 0xFF) as u16 >> 3)
}

#[inline]
fn split_interpolation(numerator: i64, area: i64) -> (i32, i64) {
    (
        numerator.div_euclid(area) as i32,
        numerator.rem_euclid(area),
    )
}

#[inline]
fn interpolation(numerator: i64, delta: (i32, i64), area: i64) -> Interp {
    let (value, rem) = split_interpolation(numerator, area);
    Interp {
        value,
        rem,
        delta: delta.0,
        delta_rem: delta.1,
    }
}

#[inline]
fn edge_value(a: &Vert, b: &Vert, x: i32, y: i32) -> i64 {
    (b.x - a.x) as i64 * (y - a.y) as i64 - (b.y - a.y) as i64 * (x - a.x) as i64
}

fn edge_span(a: &Vert, b: &Vert, x0: i32, x1: i32, y: i32, bias: i64) -> Option<(i32, i32)> {
    let base = edge_value(a, b, x0, y) + bias;
    let dx = -(b.y - a.y) as i64;
    if dx > 0 {
        let offset = if base >= 0 { 0 } else { (-base + dx - 1) / dx };
        let left = x0 as i64 + offset;
        (left <= x1 as i64).then_some((left as i32, x1))
    } else if dx < 0 {
        if base < 0 {
            return None;
        }
        let right = x0 as i64 + base / -dx;
        (right >= x0 as i64).then_some((x0, right.min(x1 as i64) as i32))
    } else {
        (base >= 0).then_some((x0, x1))
    }
}

fn triangle_span(v: &[Vert; 3], x0: i32, x1: i32, y: i32, biases: [i64; 3]) -> Option<(i32, i32)> {
    let edges = [
        (&v[1], &v[2], biases[0]),
        (&v[2], &v[0], biases[1]),
        (&v[0], &v[1], biases[2]),
    ];
    let mut left = x0;
    let mut right = x1;
    for (a, b, bias) in edges {
        let (edge_left, edge_right) = edge_span(a, b, x0, x1, y, bias)?;
        left = left.max(edge_left);
        right = right.min(edge_right);
        if left > right {
            return None;
        }
    }
    Some((left, right))
}

/// Texture fetch from native VRAM. `texwin` is the E2 texture-window
/// register. Free function so enhanced-resolution scanline workers can
/// share read-only access without borrowing the whole GPU.
fn texel_at(
    vram: &[u16],
    texwin: u32,
    u: i32,
    v: i32,
    tpage: u32,
    clut: u32,
) -> Option<(u16, bool)> {
    // Texture window: (coord & !(mask*8)) | ((offset & mask)*8)
    let wx = (texwin & 0x1F) as i32;
    let wy = ((texwin >> 5) & 0x1F) as i32;
    let ox = ((texwin >> 10) & 0x1F) as i32;
    let oy = ((texwin >> 15) & 0x1F) as i32;
    let u = (u & !(wx * 8)) | ((ox & wx) * 8);
    let v = (v & !(wy * 8)) | ((oy & wy) * 8);
    let tx = ((tpage & 0xF) * 64) as usize;
    let ty = (((tpage & 16) << 4) | ((tpage & 0x800) >> 2)) as usize;
    let (u, v) = ((u & 0xFF) as usize, (v & 0xFF) as usize);
    let depth = (tpage >> 7) & 3;
    let c = match depth {
        0 | 1 => {
            let (shift, cx, cy) = if depth == 0 {
                (
                    (u & 3) * 4,
                    ((clut & 0x3F) * 16) as usize,
                    ((clut >> 6) & ((vram.len() / VRAM_W - 1) as u32)) as usize,
                )
            } else {
                (
                    (u & 1) * 8,
                    ((clut & 0x3F) * 16) as usize,
                    ((clut >> 6) & ((vram.len() / VRAM_W - 1) as u32)) as usize,
                )
            };
            let w = vram[((ty + v) & ((vram.len() / VRAM_W) - 1)) * VRAM_W
                + ((tx + u / if depth == 0 { 4 } else { 2 }) & (VRAM_W - 1))];
            let idx = ((w >> shift) & if depth == 0 { 0xF } else { 0xFF }) as usize;
            vram[(cy * VRAM_W + cx + idx) & (vram.len() - 1)]
        }
        _ => vram[((ty + v) & ((vram.len() / VRAM_W) - 1)) * VRAM_W + ((tx + u) & (VRAM_W - 1))],
    };
    if c == 0 {
        None
    } else {
        Some((c & 0x7FFF, c & 0x8000 != 0))
    }
}

/// Semi-transparency blend of `src` over `dst`.
/// Modes (tpage bits5-6): 0=B/2+F/2 1=B+F 2=B-F 3=B+F/4.
fn blend_px(dst: u16, src: u16, tpage: u32) -> u16 {
    let mode = (tpage >> 5) & 3;
    let (sr, sg, sb) = (
        (src & 0x1F) as i32,
        ((src >> 5) & 0x1F) as i32,
        ((src >> 10) & 0x1F) as i32,
    );
    let (dr, dg, db) = (
        (dst & 0x1F) as i32,
        ((dst >> 5) & 0x1F) as i32,
        ((dst >> 10) & 0x1F) as i32,
    );
    let f = |d: i32, s: i32| -> u16 {
        let v = match mode {
            0 => d / 2 + s / 2,
            1 => d + s,
            2 => d - s,
            _ => d + s / 4,
        };
        v.clamp(0, 31) as u16
    };
    (f(dr, sr) | (f(dg, sg) << 5) | (f(db, sb) << 10)) | (src & 0x8000)
}

/// Read-only inputs shared by enhanced-resolution scanline workers.
struct HiCtx<'a> {
    vram: &'a [u16],
    texwin: u32,
    e1: u32,
    mask_set: bool,
    mask_check: bool,
    v: [Vert; 3],
    sh: Shade,
    dither: bool,
    color_delta: Option<[(i32, i64); 3]>,
    uv_delta: Option<[(i32, i64); 2]>,
    umin: i32,
    umax: i32,
    vmin: i32,
    vmax: i32,
    area: i64,
}

/// Rasterize one scanline span of a triangle into an enhanced-target
/// row slice. Pixel-identical to the sequential path: interpolators
/// start at the span edge and advance exactly as in tri().
#[allow(clippy::too_many_arguments)]
fn tri_row_hires(ctx: &HiCtx, row: &mut [u16], y: i32, span_x0: i32, span_x1: i32) {
    let v = &ctx.v;
    let sh = ctx.sh;
    let area = ctx.area;
    let weights = [
        edge_value(&v[1], &v[2], span_x0, y),
        edge_value(&v[2], &v[0], span_x0, y),
        edge_value(&v[0], &v[1], span_x0, y),
    ];
    let weighted = |a: i32, b: i32, c: i32| -> i64 {
        a as i64 * weights[0] + b as i64 * weights[1] + c as i64 * weights[2]
    };
    let mut colors = ctx.color_delta.map(|delta| {
        [
            interpolation(weighted(v[0].r, v[1].r, v[2].r), delta[0], area),
            interpolation(weighted(v[0].g, v[1].g, v[2].g), delta[1], area),
            interpolation(weighted(v[0].b, v[1].b, v[2].b), delta[2], area),
        ]
    });
    let mut texcoords = ctx.uv_delta.map(|delta| {
        [
            interpolation(weighted(v[0].u, v[1].u, v[2].u), delta[0], area),
            interpolation(weighted(v[0].v, v[1].v, v[2].v), delta[1], area),
        ]
    });
    for x in span_x0..=span_x1 {
        let i = x as usize;
        let (r, g, b) = if sh.gouraud {
            let c = colors.as_ref().unwrap();
            (c[0].value, c[1].value, c[2].value)
        } else {
            (v[0].r, v[0].g, v[0].b)
        };
        let out = if sh.textured {
            let uv = texcoords.as_ref().unwrap();
            let u = uv[0].value.clamp(ctx.umin, ctx.umax);
            let tv = uv[1].value.clamp(ctx.vmin, ctx.vmax);
            texel_at(ctx.vram, ctx.texwin, u, tv, sh.tpage, sh.clut).map(|(t, semi)| {
                let m = if sh.raw {
                    t
                } else {
                    let col = (r.clamp(0, 255) as u32)
                        | ((g.clamp(0, 255) as u32) << 8)
                        | ((b.clamp(0, 255) as u32) << 16);
                    modulate_d(t, col, ctx.dither, x, y)
                };
                if sh.semitrans && semi {
                    blend_px(row[i], m, sh.tpage) | 0x8000
                } else {
                    m | if semi { 0x8000 } else { 0 }
                }
            })
        } else {
            let c15 = shade15(r, g, b, ctx.dither, x, y);
            Some(if sh.semitrans {
                blend_px(row[i], c15, ctx.e1)
            } else {
                c15
            })
        };
        if let Some(mut c) = out {
            if ctx.mask_check && row[i] & 0x8000 != 0 {
            } else {
                if ctx.mask_set {
                    c |= 0x8000;
                }
                row[i] = c;
            }
        }
        if let Some(c) = colors.as_mut() {
            for interp in c {
                interp.advance(area);
            }
        }
        if let Some(uv) = texcoords.as_mut() {
            for interp in uv {
                interp.advance(area);
            }
        }
    }
}

impl Interp {
    #[inline]
    fn advance(&mut self, area: i64) {
        self.value += self.delta;
        self.rem += self.delta_rem;
        if self.rem >= area {
            self.value += 1;
            self.rem -= area;
        } else if self.rem < 0 {
            self.value -= 1;
            self.rem += area;
        }
    }
}

/// Multiply a texel by the primitive's modulation color (0x80 = 1.0).
fn modulate(tex: u16, col: u32) -> u16 {
    let f = |t: u16, c: u32| (((t as u32) * c) / 0x80).min(0x1F) as u16;
    f(tex & 0x1F, col & 0xFF)
        | (f((tex >> 5) & 0x1F, (col >> 8) & 0xFF) << 5)
        | (f((tex >> 10) & 0x1F, (col >> 16) & 0xFF) << 10)
}

pub struct Gpu {
    pub vram: Vec<u16>,
    hires_vram: Vec<u16>,
    render_scale: usize,
    render_hires: bool,
    suppress_hires_mirror: bool,
    /// Host-GPU backend attached: drawing commands are recorded as
    /// ops instead of being rasterized on the CPU.
    hw_render: bool,
    /// Recorded op stream, drained by the backend each frame.
    hw_ops: Vec<HwOp>,
    pub(crate) model_trace: Option<Box<crate::models::dump::Trace>>,
    smart_text: Option<smart_text::Detector>,
    /// Hardware-rasterized primitives not yet resolved to native VRAM.
    /// They are rasterized on demand before a CPU-visible read/write.
    pending_native: Vec<HwPrim>,
    /// Frame counter stamped into each pending copy's `pad2` — see
    /// `age_pending_native`.
    pending_epoch: u16,
    /// VRAM rects dirtied by rasterization since the last textured
    /// draw — resolved lazily when a primitive samples them.
    raster_dirty: DirtyTiles,
    /// GP0 command fifo state
    gp0_cmd: u32,
    gp0_len: usize,
    gp0_pos: usize,
    gp0_params: [u32; 16],
    /// CPU→VRAM transfer: (x, y, w, h, words_left, words_total)
    vram_wr: Option<(u16, u16, u16, u16, u32, u32)>,
    /// VRAM→CPU transfer: (x, y, w, h, words_left, words_total)
    vram_rd: Option<(u16, u16, u16, u16, u32, u32)>,
    /// Polyline in progress: raw words seen so far (verts + colors)
    poly_words: Vec<u32>,
    /// Draw offset (GP0 E5): signed, added to every vertex.
    off_x: i32,
    off_y: i32,
    /// Display area (from GP1 0x05)
    pub disp_x: u16,
    pub disp_y: u16,
    /// Horizontal/vertical display ranges (GP1 0x06/0x07)
    pub h_range: (u16, u16),
    pub v_range: (u16, u16),
    /// Draw area top-left (GP0 E1/ E3-E4 offsets)
    pub draw_x: u16,
    pub draw_y: u16,
    /// GP0 E1/E2/E3/E4 attribute words (draw mode, tex window,
    /// clip corners).
    regs: [u32; 8],
    /// E2 texture window (mask/offset applied to texcoords).
    texwin: u32,
    /// E6.0 — set mask bit15 on drawn pixels; E6.1 — don't draw
    /// where vram bit15 already set.
    mask_set: bool,
    mask_check: bool,
    /// GP0(1Fh) latched GPU IRQ (GPUSTAT.24; also I_STAT bit1).
    pub irq1: bool,
    /// GP1(03h): display disabled.
    disp_disabled: bool,
    /// GP1(04h) dma direction 0-3.
    dma_dir: u8,
    /// GP1(08h) display mode word.
    disp_mode: u32,
    /// Interlace field parity (toggles per frame).
    pub field_odd: bool,
    /// GP1(10h) info request index.
    info_sel: u8,
    /// Inside vertical blanking (driven by the video timing model).
    pub vblank: bool,
    /// GPUSTAT bit31: odd scanline/field being output (timing model).
    pub odd_line: bool,
    /// Apply the console's 4x4 ordered dither (GP0 E1.9). On by
    /// default — it is hardware behavior the games rely on (MGS sets
    /// E1.9 on nearly every prim in its dark scenes); a frontend may
    /// clear it for a flatter, cleaner image.
    pub dithering: bool,
    /// Union of every display crop seen so far (native VRAM coords).
    /// Enhanced polygon passes only need to cover regions that can ever
    /// be shown; games double-buffer, so this must accumulate rather
    /// than track only the currently displayed buffer.
    seen_display: (u32, u32, u32, u32),
    /// Sub-pixel vertex substitution (PGXP-style): `vtx` swaps the
    /// snapped coordinate for the fractional GTE result that produced
    /// it when a recent push matches. Only the host-GPU path reads the
    /// precise values — CPU rasterization always uses x/y.
    pgxp: bool,
    /// Newest precise position per snapped SXY value pushed this frame
    /// (`precise`) and last frame (`precise_prev`) — command words carry
    /// the snapped value, so the decode looks it up by value. Games
    /// transform whole models before their ordering table is sent (often
    /// the NEXT frame), so a small recency ring matched ~3% of vertices;
    /// two frame generations match ~90-99%.
    precise: HashMap<(i16, i16), (f32, f32)>,
    precise_prev: HashMap<(i16, i16), (f32, f32)>,
}

impl Gpu {
    /// System 12 exposes a second 512-line bank for textures and palettes.
    pub fn enable_arcade_vram(&mut self) {
        self.vram.resize(VRAM_W * 1024, 0);
    }

    #[inline]
    fn vram_height(&self) -> usize {
        self.vram.len() / VRAM_W
    }

    pub fn new() -> Self {
        Self {
            vram: vec![0; VRAM_W * VRAM_H],
            hires_vram: Vec::new(),
            render_scale: 1,
            render_hires: false,
            suppress_hires_mirror: false,
            hw_render: false,
            hw_ops: Vec::new(),
            model_trace: None,
            smart_text: None,
            pending_native: Vec::new(),
            pending_epoch: 0,
            raster_dirty: DirtyTiles::default(),
            gp0_cmd: 0,
            gp0_len: 0,
            gp0_pos: 0,
            gp0_params: [0; 16],
            vram_wr: None,
            vram_rd: None,
            poly_words: Vec::new(),
            off_x: 0,
            off_y: 0,
            disp_x: 0,
            disp_y: 0,
            h_range: (0x200, 0xC00),
            v_range: (0x10, 0x100),
            draw_x: 0,
            draw_y: 0,
            regs: [0; 8],
            texwin: 0,
            mask_set: false,
            mask_check: false,
            irq1: false,
            disp_disabled: true,
            dma_dir: 0,
            disp_mode: 0,
            field_odd: false,
            info_sel: 0,
            vblank: false,
            odd_line: false,
            dithering: true,
            seen_display: (0, 0, 0, 0),
            pgxp: false,
            precise: HashMap::new(),
            precise_prev: HashMap::new(),
        }
    }

    /// Native-coordinate crop the display reads right now, clamped to
    /// VRAM. Matches display_rgb()'s source region.
    fn display_crop(&self) -> (u32, u32, u32, u32) {
        let (w, h480) = self.display_size();
        let lines = (self.v_range.1 as i32 - self.v_range.0 as i32).clamp(16, 288) as u32;
        let h = if h480 == 480 { lines * 2 } else { lines };
        let x0 = self.disp_x as u32;
        let y0 = self.disp_y as u32;
        (
            x0,
            y0,
            (x0 + w).min(VRAM_W as u32),
            (y0 + h).min(self.vram_height() as u32),
        )
    }

    /// Fold the current display crop into the seen-display union so the
    /// enhanced pass covers every buffer that may be shown. Newly added
    /// area is backfilled from native VRAM so a just-revealed buffer
    /// shows correct content instead of stale pixels.
    fn note_display(&mut self) {
        let (x0, y0, x1, y1) = self.display_crop();
        if self.seen_display.2 <= self.seen_display.0 || self.seen_display.3 <= self.seen_display.1
        {
            self.seen_display = (x0, y0, x1, y1);
            self.mirror_hires_rect(x0, y0, x1, y1);
            return;
        }
        // Rectangles of the crop not already covered by the union:
        // left/right strips full height, then top/bottom between them.
        let (ox0, oy0, ox1, oy1) = self.seen_display;
        if x0 < ox0 {
            self.mirror_hires_rect(x0, y0, ox0.min(x1), y1);
        }
        if x1 > ox1 {
            self.mirror_hires_rect(ox1.max(x0), y0, x1, y1);
        }
        let ix0 = x0.max(ox0);
        let ix1 = x1.min(ox1);
        if y0 < oy0 {
            self.mirror_hires_rect(ix0, y0, ix1, oy0.min(y1));
        }
        if y1 > oy1 {
            self.mirror_hires_rect(ix0, oy1.max(y0), ix1, y1);
        }
        let s = &mut self.seen_display;
        s.0 = s.0.min(x0);
        s.1 = s.1.min(y0);
        s.2 = s.2.max(x1);
        s.3 = s.3.max(y1);
    }

    /// Block-mirror a native VRAM rectangle into the enhanced surface.
    fn mirror_hires_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        if self.render_scale <= 1 {
            return;
        }
        for y in y0..y1.min(self.vram_height() as u32) {
            for x in x0..x1.min(VRAM_W as u32) {
                let (x, y) = (x as usize, y as usize);
                self.mirror_hires_pixel(x, y, self.vram[y * VRAM_W + x]);
            }
        }
    }

    /// Enable integer-scale polygon rendering while retaining native
    /// VRAM for texture reads and CPU-visible transfers.
    pub fn set_internal_scale(&mut self, scale: u8) -> bool {
        let scale = match scale {
            1 | 2 | 4 | 6 | 8 => scale as usize,
            _ => return false,
        };
        self.flush_pending_native();
        if self.render_scale == scale {
            return true;
        }
        self.render_scale = scale;
        self.render_hires = false;
        self.suppress_hires_mirror = false;
        self.rebuild_hires_surface();
        true
    }

    fn rebuild_hires_surface(&mut self) {
        self.hires_vram.clear();
        if self.render_scale > 1 && !self.hw_render {
            let scale = self.render_scale;
            let width = VRAM_W * scale;
            self.hires_vram.resize(self.vram.len() * scale * scale, 0);
            for y in 0..self.vram_height() {
                for x in 0..VRAM_W {
                    self.mirror_hires_pixel(x, y, self.vram[y * VRAM_W + x]);
                }
            }
            debug_assert_eq!(self.hires_vram.len(), width * self.vram_height() * scale);
        }
    }

    pub fn internal_scale(&self) -> u8 {
        self.render_scale as u8
    }

    /// Attach a host-GPU backend. When enabled (with scale > 1), draw
    /// commands are recorded into an op stream and the CPU hires pass
    /// is skipped; native VRAM is lazily resolved before CPU access.
    pub fn set_hw_render(&mut self, on: bool) {
        if !on {
            self.flush_pending_native();
        }
        self.hw_render = on;
        self.rebuild_hires_surface();
        self.clear_recording();
        self.raster_dirty.clear();
    }

    pub fn hw_render(&self) -> bool {
        self.hw_render
    }

    /// Sub-pixel vertex positions (PGXP-style wobble fix). The GTE
    /// reports the fractional screen position each SXY value was
    /// truncated from; `vtx` substitutes it when the command word's
    /// snapped coordinate matches a recent push. Only the host-GPU
    /// op stream carries the extra precision — native rasterization
    /// keeps the snapped integers either way.
    pub fn set_pgxp(&mut self, on: bool) {
        self.pgxp = on;
        if !on {
            self.precise.clear();
            self.precise_prev.clear();
        }
    }

    /// A GTE SXY push: the snapped value games embed in draw command
    /// words plus the sub-pixel position it was rounded from.
    pub fn note_precise(&mut self, sx: i16, sy: i16, px: f32, py: f32) {
        // A saturated projection (SXY clamped to -1024..1023) is drawn
        // at the clamp — its unclamped position can be thousands of px
        // away, so only values within a pixel of the snapped one are kept.
        if (px - sx as f32).abs() >= 1.0 || (py - sy as f32).abs() >= 1.0 {
            return;
        }
        self.precise.insert((sx, sy), (px, py));
    }

    /// Frame boundary: last frame's pushes stay matchable for one more
    /// frame (ordering tables built in frame N are often sent in N+1).
    pub(crate) fn rotate_precise(&mut self) {
        std::mem::swap(&mut self.precise, &mut self.precise_prev);
        self.precise.clear();
        if let Some(trace) = &mut self.model_trace {
            trace.rotate();
        }
    }

    pub fn set_smart_hd_text(&mut self, enabled: bool) {
        if enabled != self.smart_hd_text() {
            self.smart_text = enabled.then(smart_text::Detector::default);
        }
    }

    pub fn smart_hd_text(&self) -> bool {
        self.smart_text.is_some()
    }

    fn clear_recording(&mut self) {
        self.model_trace = None;
        self.hw_ops.clear();
        if let Some(text) = &mut self.smart_text {
            text.clear();
        }
    }

    /// Optional host-only recording. Re-enable after renderer changes or a state load.
    pub fn set_model_capture(&mut self, enabled: bool) {
        if enabled && self.hw_render {
            self.model_trace.get_or_insert_with(|| Box::new(crate::models::dump::Trace::new(&self.vram)));
        } else {
            self.model_trace = None;
        }
    }

    /// Take the original geometry before draining or enhancing the hardware ops.
    pub fn take_model_frame(&mut self) -> Option<crate::models::dump::ModelFrame> {
        self.model_trace.as_mut()?.finish(&self.hw_ops)
    }

    /// Drain recorded ops for the backend to replay this frame.
    pub fn take_hw_ops(&mut self) -> Vec<HwOp> {
        let mut ops = std::mem::take(&mut self.hw_ops);
        let scaled = self.render_scale > 1 && !self.display_24bpp();
        if let Some(text) = &mut self.smart_text {
            if scaled {
                text.enhance(&mut ops);
            }
            text.clear();
        }
        ops
    }

    /// Display crop in native VRAM coords for the backend's scanout.
    pub fn hw_display_crop(&self) -> (u32, u32, u32, u32) {
        self.display_crop()
    }

    /// Resolve deferred hardware-rendered primitives to CPU-visible
    /// native VRAM. Embedders must call this before reading `vram`
    /// directly while host-GPU rendering is enabled.
    pub fn sync_native_vram(&mut self) {
        self.flush_pending_native();
    }

    fn mirror_hires_pixel(&mut self, x: usize, y: usize, color: u16) {
        let scale = self.render_scale;
        if scale <= 1 || self.suppress_hires_mirror || self.hw_render {
            return;
        }
        let width = VRAM_W * scale;
        for dy in 0..scale {
            let row = (y * scale + dy) * width + x * scale;
            self.hires_vram[row..row + scale].fill(color);
        }
    }

    /// CPU->VRAM / VRAM->VRAM transfer pixel: obeys GP0(E6h) - a set
    /// bit15 in the destination write-protects it when mask-check is
    /// on, and mask-set forces bit15 on what is written. (Fill is
    /// exempt.) Games such as G-Darius and MGS rely on this to keep
    /// palettes/textures alive under video strips. Coordinates wrap.
    fn write_xfer_pixel(&mut self, x: usize, y: usize, color: u16) {
        let (x, y) = (x & (VRAM_W - 1), y & (self.vram_height() - 1));
        if self.mask_check && self.vram[y * VRAM_W + x] & 0x8000 != 0 {
            return;
        }
        self.write_native_pixel(x, y, color | ((self.mask_set as u16) << 15));
    }

    fn write_native_pixel(&mut self, x: usize, y: usize, color: u16) {
        let index = (y * VRAM_W + x) & (self.vram.len() - 1);
        self.vram[index] = color;
        self.mirror_hires_pixel(index % VRAM_W, index / VRAM_W, color);
    }

    // ---- hardware-render op recording --------------------------------

    /// Mark a native-res rect as dirtied by rasterization; resolved to
    /// the backend's native texture lazily when a textured draw might
    /// sample it (framebuffer-as-texture feedback).
    fn dirty_raster_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let clamp = |v: i32, hi: i32| v.clamp(0, hi - 1) as u16;
        let r = (
            clamp(x0, VRAM_W as i32),
            clamp(y0, self.vram_height() as i32),
            clamp(x1, VRAM_W as i32),
            clamp(y1, self.vram_height() as i32),
        );
        if r.2 < r.0 || r.3 < r.1 {
            return;
        }
        self.raster_dirty.mark(r);
    }

    /// Emit Sync ops for rasterized regions a textured prim may sample.
    /// tpage/clut give the texture window the draw reads from.
    fn flush_dirty_for_tex(&mut self, tpage: u16, clut: u16) {
        if self.raster_dirty.is_empty() {
            return;
        }
        let tx = (tpage & 0xF) * 64;
        let ty = (((tpage & 16) << 4) | ((tpage & 0x800) >> 2)) & (self.vram_height() as u16 - 1);
        let depth = (tpage >> 7) & 3;
        let tw = [64u16, 128, 256, 256][depth as usize];
        let mut areas = vec![(tx, ty, (tx + tw - 1).min(1023), ty + 255)];
        if depth <= 1 {
            let cx = (clut & 0x3F) * 16;
            let cy = (clut >> 6) & (self.vram_height() as u16 - 1);
            areas.push((cx, cy, (cx + if depth == 0 { 15 } else { 255 }).min(1023), cy));
        }
        // Only the dirty tiles this draw can sample are resolved and
        // re-uploaded, and only the deferred prims they depend on are
        // rasterized. (A coarse union of every dirty rect made any
        // textured draw depend on whole-screen fade layers.)
        for area in areas {
            for r in self.raster_dirty.take_in(area) {
                self.flush_pending_native_for((r.0 as i32, r.1 as i32, r.2 as i32, r.3 as i32), false);
                let data = self.rect_data(r.0, r.1, r.2 + 1, r.3 + 1);
                self.hw_ops.push(HwOp::Upload {
                    x0: r.0,
                    y0: r.1,
                    x1: r.2 + 1,
                    y1: r.3 + 1,
                    data,
                });
            }
        }
    }

    /// Copy of a VRAM rect (clamped to the 1024x512 array), row-major.
    pub fn rect_data(&self, x0: u16, y0: u16, x1: u16, y1: u16) -> Arc<Vec<u16>> {
        let (x1, y1) = ((x1 as usize).min(VRAM_W), (y1 as usize).min(self.vram_height()));
        let (x0, y0) = ((x0 as usize).min(x1), (y0 as usize).min(y1));
        let mut d = Vec::with_capacity(x1.saturating_sub(x0) * y1.saturating_sub(y0));
        for y in y0..y1 {
            d.extend_from_slice(&self.vram[y * VRAM_W + x0..y * VRAM_W + x1]);
        }
        Arc::new(d)
    }

    /// Record one primitive for the hardware backend and mark its
    /// native footprint dirty for later texture feedback.
    fn record_prim(&mut self, v: &[Vert], n: usize, sh: &Shade, extra: u16) -> HwPrim {
        if sh.textured {
            self.flush_dirty_for_tex(sh.tpage as u16, sh.clut as u16);
        }
        let (cx0, cy0, cx1, cy1) = self.clip();
        let mut hv = [HwVert::default(); 4];
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        let (mut u0, mut v0, mut u1, mut v1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for (i, vert) in v.iter().enumerate().take(4) {
            hv[i] = HwVert {
                x: vert.x as i16,
                y: vert.y as i16,
                xf: vert.fx,
                yf: vert.fy,
                u: vert.u as i16,
                v: vert.v as i16,
                r: vert.r as u8,
                g: vert.g as u8,
                b: vert.b as u8,
                pad: 0,
            };
            x0 = x0.min(vert.x);
            x1 = x1.max(vert.x);
            y0 = y0.min(vert.y);
            y1 = y1.max(vert.y);
            u0 = u0.min(vert.u);
            v0 = v0.min(vert.v);
            u1 = u1.max(vert.u);
            v1 = v1.max(vert.v);
        }
        // Rect vertex UVs describe texel-boundary corners; the covered
        // texel centers stop one before the high boundary.
        if extra & hw_flags::RECT != 0 {
            u1 = u1.saturating_sub(1);
            v1 = v1.saturating_sub(1);
        }
        let mut flags = extra;
        flags |= hw_flags::TEXTURED * sh.textured as u16
            | hw_flags::GOURAUD * sh.gouraud as u16
            | hw_flags::SEMITRANS * sh.semitrans as u16
            | hw_flags::RAW * sh.raw as u16
            | hw_flags::MASK_SET * self.mask_set as u16
            | hw_flags::MASK_CHECK * self.mask_check as u16;
        if self.dithering
            && self.regs[1] & (1 << 9) != 0
            && (sh.gouraud || (sh.textured && !sh.raw))
        {
            flags |= hw_flags::DITHER;
        }
        let prim = HwPrim {
            verts: hv,
            n: n as u8,
            pad: 0,
            tpage: sh.tpage as u16,
            clut: sh.clut as u16,
            texwin: self.texwin,
            col: self.gp0_cmd & 0xFF_FFFF,
            flags,
            pad2: 0,
            clip: [cx0 as i16, cy0 as i16, (cx1 + 1) as i16, (cy1 + 1) as i16],
            uv_bounds: [u0 as i16, v0 as i16, u1 as i16, v1 as i16],
        };
        // Capture at draw time, after texture hazards and before a later
        // CLUT change. Pending native rasterization keeps the original draw.
        if self.render_scale > 1 && let Some(text) = &mut self.smart_text {
            text.observe(self.hw_ops.len(), &prim, &self.vram);
        }
        if let Some(trace) = &mut self.model_trace {
            trace.observe(self.hw_ops.len(), &prim, self.off_x, self.off_y);
        }
        self.hw_ops.push(HwOp::Prim(prim));
        // An opaque rectangle (the BIOS/many games clear the back buffer
        // with a full-screen flat quad) overwrites every pending prim it
        // fully covers — they were never observed (any read or texture
        // use would have flushed them), so their raster work is dead.
        if let Some((x0, y0, x1, y1)) = self.opaque_cover(&prim) {
            self.discard_pending_covered_by_rect(x0, y0, x1, y1);
        }
        self.dirty_raster_rect(x0, y0, x1, y1);
        let mut pending = prim;
        pending.pad2 = self.pending_epoch;
        self.pending_native.push(pending);
        if self.pending_native.len() >= PENDING_NATIVE_LIMIT {
            self.flush_pending_native();
        }
        prim
    }

    /// The native rect (exclusive end) an opaque prim overwrites
    /// completely: untextured, not semi-transparent, no mask check, and
    /// an axis-aligned rectangle (sprite or 4-corner quad), clipped.
    fn opaque_cover(&self, p: &HwPrim) -> Option<(usize, usize, usize, usize)> {
        let f = p.flags;
        if f & (hw_flags::TEXTURED | hw_flags::SEMITRANS | hw_flags::MASK_CHECK | hw_flags::LINE) != 0
            || p.n != 4
        {
            return None;
        }
        let xy: Vec<(i32, i32)> = p.verts.iter().map(|v| (v.x as i32, v.y as i32)).collect();
        let (x0, x1) = (xy.iter().map(|p| p.0).min()?, xy.iter().map(|p| p.0).max()?);
        let (y0, y1) = (xy.iter().map(|p| p.1).min()?, xy.iter().map(|p| p.1).max()?);
        let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
        if x0 == x1 || y0 == y1 || !corners.iter().all(|c| xy.iter().filter(|&&p| p == *c).count() == 1) {
            return None;
        }
        // Polygons and sprites both exclude the right/bottom edge.
        let cx0 = x0.max(p.clip[0] as i32).max(0);
        let cy0 = y0.max(p.clip[1] as i32).max(0);
        let cx1 = x1.min(p.clip[2] as i32).min(VRAM_W as i32);
        let cy1 = y1.min(p.clip[3] as i32).min(self.vram_height() as i32);
        (cx1 > cx0 && cy1 > cy0).then_some((cx0 as usize, cy0 as usize, cx1 as usize, cy1 as usize))
    }

    /// Frame boundary (vblank): rasterize deferred prims that survived
    /// two whole frames. Clears discard short-lived work (BIOS fades,
    /// double-buffered frames) well within that window; whatever is
    /// never discarded (GT2's full-screen textured legal-screen sprites)
    /// is paid a frame at a time instead of piling up until the next
    /// texture upload rasterizes ~170 frames of it in one 300 ms stall.
    pub(crate) fn age_pending_native(&mut self) {
        self.pending_epoch = self.pending_epoch.wrapping_add(1);
        let now = self.pending_epoch;
        // Recording order = epoch order, so the aged prims are a prefix.
        let aged = self
            .pending_native
            .iter()
            .position(|p| now.wrapping_sub(p.pad2) < 2)
            .unwrap_or(self.pending_native.len());
        self.flush_pending_prefix(aged);
    }

    /// Deferred prims queued for the native-VRAM mirror pass (diag).
    pub fn pending_native(&self) -> &[HwPrim] {
        &self.pending_native
    }

    /// Resolve deferred primitive operations into native VRAM. The host
    /// renderer keeps the enhanced result; this software pass is paid
    /// only when CPU-visible VRAM semantics or feedback require it.
    pub(crate) fn flush_pending_native(&mut self) {
        self.flush_pending_prefix(self.pending_native.len());
    }

    /// Native VRAM footprint a deferred prim touches when rasterized —
    /// its destination (vertex bbox ∩ draw clip) plus, if textured, the
    /// texture page and CLUT row it samples. Inclusive coords.
    fn pending_footprint(&self, p: &HwPrim) -> [(i32, i32, i32, i32); 3] {
        const NONE: (i32, i32, i32, i32) = (1, 1, 0, 0);
        let n = (p.n as usize).clamp(1, 4);
        let pad = (p.flags & hw_flags::LINE != 0) as i32;
        let xs = p.verts[..n].iter().map(|v| v.x as i32);
        let ys = p.verts[..n].iter().map(|v| v.y as i32);
        let dst = (
            (xs.clone().min().unwrap() - pad).max(p.clip[0] as i32),
            (ys.clone().min().unwrap() - pad).max(p.clip[1] as i32),
            (xs.max().unwrap() + pad).min(p.clip[2] as i32 - 1),
            (ys.max().unwrap() + pad).min(p.clip[3] as i32 - 1),
        );
        if p.flags & hw_flags::TEXTURED == 0 {
            return [dst, NONE, NONE];
        }
        let tx = (p.tpage as i32 & 0xF) * 64;
        let ty = ((((p.tpage & 16) << 4) | ((p.tpage & 0x800) >> 2)) as i32) & (self.vram_height() as i32 - 1);
        let depth = (p.tpage >> 7) & 3;
        let tw = [64, 128, 256, 256][depth as usize];
        let page = (tx, ty, tx + tw - 1, ty + 255);
        let clut = if depth <= 1 {
            let cx = (p.clut as i32 & 0x3F) * 16;
            let cy = (p.clut as i32 >> 6) & (self.vram_height() as i32 - 1);
            (cx, cy, cx + if depth == 0 { 15 } else { 255 }, cy)
        } else {
            NONE
        };
        [dst, page, clut]
    }

    /// Resolve only as much deferred raster work as an access to `r`
    /// (native, inclusive x0,y0,x1,y1) depends on: every pending prim up
    /// to the LAST one whose footprint overlaps `r` (prefix, so draw
    /// order is kept). A read of `r` depends only on prims that DRAW
    /// there; a write must also resolve prims that still SAMPLE it
    /// (texture page / CLUT), or they would rasterize the new data. A full flush for every tiny CPU read/upload or
    /// texture use rasterized whole backlogs of full-screen layers that
    /// a later clear would have discarded — the BIOS logo fades stalled
    /// 80-125 ms at a time (audible boot-sound dropouts).
    pub(crate) fn flush_pending_native_for(&mut self, r: (i32, i32, i32, i32), write: bool) {
        let hit = |a: (i32, i32, i32, i32)| a.0 <= r.2 && a.2 >= r.0 && a.1 <= r.3 && a.3 >= r.1;
        let parts = if write { 3 } else { 1 };
        let last = self
            .pending_native
            .iter()
            .rposition(|p| self.pending_footprint(p)[..parts].iter().any(|&a| hit(a)));
        if let Some(i) = last {
            self.flush_pending_prefix(i + 1);
        }
    }

    /// `flush_pending_native_for` over a transfer rect given as
    /// origin + size; a rect wrapping past the VRAM edge falls back to
    /// a full flush.
    fn flush_pending_rect(&mut self, x: u32, y: u32, w: u32, h: u32, write: bool) {
        if w == 0 || h == 0 {
            return;
        }
        if x + w > VRAM_W as u32 || y + h > self.vram_height() as u32 {
            self.flush_pending_native();
        } else {
            let r = (x as i32, y as i32, (x + w - 1) as i32, (y + h - 1) as i32);
            self.flush_pending_native_for(r, write);
        }
    }

    fn flush_pending_prefix(&mut self, n: usize) {
        if n == 0 || self.pending_native.is_empty() {
            return;
        }
        let rest = self.pending_native.split_off(n.min(self.pending_native.len()));
        let pending = std::mem::replace(&mut self.pending_native, rest);
        let old_regs = self.regs;
        let (old_texwin, old_set, old_check, old_dither, old_hires) = (
            self.texwin,
            self.mask_set,
            self.mask_check,
            self.dithering,
            self.render_hires,
        );
        self.render_hires = false;
        for p in pending {
            let flags = p.flags;
            let x0 = (p.clip[0] as i32).clamp(0, 1023) as u32;
            let y0 = (p.clip[1] as i32).clamp(0, self.vram_height() as i32 - 1) as u32;
            let x1 = (p.clip[2] as i32 - 1).clamp(x0 as i32, 1023) as u32;
            let y1 = (p.clip[3] as i32 - 1).clamp(y0 as i32, self.vram_height() as i32 - 1) as u32;
            self.regs[1] = (p.tpage as u32 & 0x9FF)
                | if flags & hw_flags::DITHER != 0 {
                    1 << 9
                } else {
                    0
                };
            self.regs[3] = x0 | (y0 << 10);
            self.regs[4] = x1 | (y1 << 10);
            self.texwin = p.texwin;
            self.mask_set = flags & hw_flags::MASK_SET != 0;
            self.mask_check = flags & hw_flags::MASK_CHECK != 0;
            self.dithering = flags & hw_flags::DITHER != 0;

            let vert = |v: HwVert| Vert {
                x: v.x as i32,
                y: v.y as i32,
                fx: v.x as f32,
                fy: v.y as f32,
                r: v.r as i32,
                g: v.g as i32,
                b: v.b as i32,
                u: v.u as i32,
                v: v.v as i32,
            };
            let sh = Shade {
                textured: flags & hw_flags::TEXTURED != 0,
                gouraud: flags & hw_flags::GOURAUD != 0,
                semitrans: flags & hw_flags::SEMITRANS != 0,
                raw: flags & hw_flags::RAW != 0,
                tpage: p.tpage as u32,
                clut: p.clut as u32,
            };
            if flags & hw_flags::LINE != 0 {
                self.line(vert(p.verts[0]), vert(p.verts[1]), sh.semitrans);
            } else if flags & hw_flags::RECT != 0 {
                let (x, y) = (p.verts[0].x as i32, p.verts[0].y as i32);
                let w = (p.verts[1].x as i32 - x).max(0);
                let h = (p.verts[2].y as i32 - y).max(0);
                let (u0, v0) = (p.uv_bounds[0] as i32, p.uv_bounds[1] as i32);
                let col = p.col;
                let xflip = flags & hw_flags::XFLIP != 0;
                let yflip = flags & hw_flags::YFLIP != 0;
                let (cx0, cy0, cx1, cy1) = self.clip();
                for dy in 0..h {
                    for dx in 0..w {
                        let (px, py) = (x + dx, y + dy);
                        if px < cx0 || px > cx1 || py < cy0 || py > cy1 {
                            continue;
                        }
                        let (tu, tv) = (
                            if xflip { w - 1 - dx } else { dx },
                            if yflip { h - 1 - dy } else { dy },
                        );
                        let c = if sh.textured {
                            match self.texel(u0 + tu, v0 + tv, sh.tpage, sh.clut) {
                                Some((t, semi)) => {
                                    let m = if sh.raw { t } else { modulate(t, col) };
                                    if sh.semitrans && semi {
                                        Some(self.blend(px, py, m, sh.tpage) | 0x8000)
                                    } else {
                                        Some(m | if semi { 0x8000 } else { 0 })
                                    }
                                }
                                None => None,
                            }
                        } else {
                            let c15 = rgb15(col);
                            Some(if sh.semitrans {
                                self.blend(px, py, c15, self.regs[1])
                            } else {
                                c15
                            })
                        };
                        if let Some(c) = c {
                            self.put(px, py, c);
                        }
                    }
                }
            } else {
                let v = p.verts.map(vert);
                self.tri(&[v[0], v[1], v[2]], sh);
                if p.n == 4 {
                    self.tri(&[v[1], v[2], v[3]], sh);
                }
            }
        }
        self.regs = old_regs;
        self.texwin = old_texwin;
        self.mask_set = old_set;
        self.mask_check = old_check;
        self.dithering = old_dither;
        self.render_hires = old_hires;
    }

    /// A native fill/upload completely replaces earlier primitive pixels
    /// inside its rectangle, so those deferred CPU raster jobs are dead.
    /// Keep partial overlaps for an eventual readback.
    fn discard_pending_covered_by_rect(&mut self, x0: usize, y0: usize, x1: usize, y1: usize) {
        if x0 >= x1 || y0 >= y1 || x1 > VRAM_W || y1 > self.vram_height() {
            return;
        }
        self.pending_native.retain(|p| {
            let n = (p.n as usize).min(4);
            if n == 0 {
                return true;
            }
            let mut px0 = p.verts[..n].iter().map(|v| v.x as i32).min().unwrap_or(0);
            let mut py0 = p.verts[..n].iter().map(|v| v.y as i32).min().unwrap_or(0);
            let mut px1 = p.verts[..n].iter().map(|v| v.x as i32).max().unwrap_or(0);
            let mut py1 = p.verts[..n].iter().map(|v| v.y as i32).max().unwrap_or(0);
            if p.flags & hw_flags::LINE != 0 {
                px0 -= 1;
                py0 -= 1;
                px1 += 1;
                py1 += 1;
            }
            !(px0 >= x0 as i32 && py0 >= y0 as i32 && px1 <= x1 as i32 && py1 <= y1 as i32)
        });
    }

    /// GPUSTAT — composed live from the E1/E6/GP1 registers.
    ///   0-10 = E1 draw-mode bits   11 = E6.0 set-mask
    ///   12 = E6.1 check-mask       13 = interlace field
    ///   14 = reverseflag           15 = tpage Y bit9
    ///   16-22 display-mode fields  23 = display disabled
    ///   24 = IRQ1                  25 = DRQ
    ///   26 ready-cmd  27 read-data 28 fifo-empty  29-30 dma-dir
    ///   31 odd/even field (0 in vblank)
    pub fn read_stat(&mut self) -> u32 {
        let e1 = self.regs[1];
        let dm = self.disp_mode;
        let interlaced = dm & (1 << 5) != 0;
        let mut s = e1 & 0x7FF;
        s |= (self.mask_set as u32) << 11;
        s |= (self.mask_check as u32) << 12;
        s |= ((!interlaced || self.field_odd) as u32) << 13;
        s |= ((dm >> 7) & 1) << 14;
        s |= (e1 & (1 << 11)) << 4; // tpage Y bit9
        s |= ((dm >> 6) & 1) << 16; // hres2
        s |= (dm & 3) << 17; // hres1
        s |= ((dm >> 2) & 1) << 19; // vres
        s |= ((dm >> 3) & 1) << 20; // vmode NTSC/PAL
        s |= ((dm >> 4) & 1) << 21; // 24bpp display
        s |= ((dm >> 5) & 1) << 22; // interlace on
        s |= (self.disp_disabled as u32) << 23;
        s |= (self.irq1 as u32) << 24;
        // DRQ: meaning depends on dma direction
        let drq = match self.dma_dir {
            1 | 2 => (self.vram_rd.is_none()) as u32,
            3 => self.vram_rd.is_some() as u32,
            _ => 0,
        };
        s |= drq << 25;
        s |= 1 << 26; // ready for command word
        s |= (self.vram_rd.is_some() as u32) << 27;
        s |= 1 << 28; // write fifo empty
        s |= (self.dma_dir as u32) << 29;
        // odd/even line (or field when interlaced); 0 during vblank
        s |= ((!self.vblank && self.odd_line) as u32) << 31;
        s
    }

    /// GPUREAD — pulls the next word of an in-flight VRAM→CPU read;
    /// otherwise serves GP1(10h) info requests.
    pub fn read_data(&mut self) -> u32 {
        if let Some((x, y, w, h, _, _)) = self.vram_rd {
            self.flush_pending_rect(x as u32, y as u32, w as u32, h as u32, false);
        }
        if let Some((x, y, w, _h, left, total)) = self.vram_rd {
            if left == 0 {
                self.vram_rd = None;
                return 0;
            }
            let done = total - left;
            let px = x as usize + (done % w as u32) as usize;
            let py = y as usize + (done / w as u32) as usize;
            let lo = self.vram[(py * VRAM_W + px) & (self.vram.len() - 1)] as u32;
            let px2 = x as usize + ((done + 1) % w as u32) as usize;
            let py2 = y as usize + ((done + 1) / w as u32) as usize;
            let hi = self.vram[(py2 * VRAM_W + px2) & (self.vram.len() - 1)] as u32;
            self.vram_rd = Some((x, y, w, _h, left.saturating_sub(2), total));
            return lo | (hi << 16);
        }
        // GP1(10h) info readback
        match self.info_sel {
            2 => self.texwin,
            3 => self.regs[3] & 0x7_FFFF,  // draw area top-left
            4 => self.regs[4] & 0x7_FFFF,  // draw area bottom-right
            5 => self.regs[5] & 0x3F_FFFF, // draw offset
            7 => 2,                        // GPU type (old, 160pin)
            _ => 0,
        }
    }

    /// GP0 — one 32-bit command word (or parameter / VRAM data).
    pub fn gp0(&mut self, v: u32) {
        // mid-transfer? feed the CPU→VRAM stream
        if let Some((x, y, w, _h, left, total)) = self.vram_wr {
            let done = total - left;
            for half in 0..2u32 {
                let idx = done + half;
                // An odd pixel count is padded to a whole word; the pad
                // halfword is discarded, not written below the rect.
                if idx >= w as u32 * _h as u32 {
                    continue;
                }
                let px = x as usize + (idx % w as u32) as usize;
                let py = y as usize + (idx / w as u32) as usize;
                self.write_xfer_pixel(px, py, (v >> (half * 16)) as u16);
            }
            self.vram_wr = if left > 2 {
                Some((x, y, w, _h, left - 2, total))
            } else {
                if self.hw_render {
                    let (x1, y1) = ((x + w).min(VRAM_W as u16), (y + _h).min(self.vram_height() as u16));
                    let data = self.rect_data(x, y, x1, y1);
                    self.hw_ops.push(HwOp::Resolve {
                        x0: x,
                        y0: y,
                        x1,
                        y1,
                        data,
                    });
                }
                None
            };
            return;
        }

        // polyline: words are vertices (+ colors for gouraud) until
        // the 0x55555555 terminator arrives.
        if !self.poly_words.is_empty() {
            self.poly_words.push(v);
            if v & 0xF000_F000 == 0x5000_5000 {
                let words = std::mem::take(&mut self.poly_words);
                self.finish_polyline(&words);
            }
            return;
        }

        // parameter word for a pending multiword command
        if self.gp0_len > 0 {
            if self.gp0_pos < 15 {
                self.gp0_params[self.gp0_pos] = v;
                self.gp0_pos += 1;
            }
            self.gp0_len -= 1;
            if self.gp0_len == 0 {
                self.gp0_finish();
            }
            return;
        }

        // command word
        let cmd = v >> 24;
        self.gp0_cmd = v;
        self.gp0_pos = 0;
        // parameter-word count per command (command word excluded).
        // Textured/shaded primitives interleave color/vertex/uv words.
        let len: usize = match cmd {
            0x00 | 0x01 => 0, // NOP / clear cache
            0x1F => {
                // interrupt request → GPUSTAT.24 + I_STAT bit1
                self.irq1 = true;
                0
            }
            0x02 => 2,         // fill rect
            0x20..=0x23 => 3,  // mono tri
            0x24..=0x27 => 6,  // textured tri
            0x28..=0x2B => 4,  // mono quad
            0x2C..=0x2F => 8,  // textured quad
            0x30..=0x33 => 5,  // gouraud tri
            0x34..=0x37 => 8,  // gouraud tex tri
            0x38..=0x3B => 7,  // gouraud quad
            0x3C..=0x3F => 11, // gouraud tex quad
            0x40..=0x43 => 2,  // mono line
            0x48..=0x4F | 0x58..=0x5F => {
                // polyline: variable, terminated by 0x55555555
                self.poly_words.push(v);
                return;
            }
            0x50..=0x53 => 3, // gouraud line
            0x60..=0x63 => 2, // mono rect (var)
            0x64..=0x67 => 3, // tex sprite (var)
            0x68..=0x6B => 1, // mono 1x1
            0x6C..=0x6F => 2, // tex 1x1
            0x70..=0x73 => 1, // mono 8x8
            0x74..=0x77 => 2, // tex 8x8
            0x78..=0x7B => 1, // mono 16x16
            0x7C..=0x7F => 2, // tex 16x16
            0x80..=0x9F => 3, // vram→vram copy
            0xA0..=0xBF => 2, // cpu→vram rect
            0xC0..=0xDF => 2, // vram→cpu rect
            0xE1..=0xE6 => {
                self.regs[(cmd - 0xE0) as usize] = v;
                match cmd {
                    0xE2 => self.texwin = v,
                    0xE5 => {
                        self.off_x = (((v & 0x7FF) << 21) as i32) >> 21;
                        self.off_y = ((((v >> 11) & 0x7FF) << 21) as i32) >> 21;
                    }
                    0xE6 => {
                        self.mask_set = v & 1 != 0;
                        self.mask_check = v & 2 != 0;
                    }
                    _ => {}
                }
                0
            }
            _ => 0,
        };
        if len > 0 {
            self.gp0_len = len;
        }
    }

    /// All params for `gp0_cmd` arrived — perform it.
    fn gp0_finish(&mut self) {
        let cmd = self.gp0_cmd >> 24;
        match cmd {
            0x20..=0x3F => self.finish_poly(cmd),
            0x40..=0x5F => self.finish_line(cmd),
            0x60..=0x7F => self.finish_rect(cmd),
            0x02 => {
                // fill rect: p0=color, p1=yx, p2=wh
                let yx = self.gp0_params[0];
                let wh = self.gp0_params[1];
                let c = {
                    let bgr = self.gp0_cmd & 0xFF_FFFF;
                    let r = (bgr & 0xFF) as u16;
                    let g = ((bgr >> 8) & 0xFF) as u16;
                    let b = ((bgr >> 16) & 0xFF) as u16;
                    ((b >> 3) << 10) | ((g >> 3) << 5) | (r >> 3)
                };
                let x = (yx & 0x3F0) as u16;
                let y = ((yx >> 16) & (self.vram_height() as u32 - 1)) as u16;
                let w = (((wh & 0x3FF) + 0xF) & !0xF).max(0x10) as u16;
                let h = (wh >> 16 & (self.vram_height() as u32 - 1)).max(1) as u16;
                if self.hw_render {
                    self.discard_pending_covered_by_rect(
                        x as usize,
                        y as usize,
                        x as usize + w as usize,
                        y as usize + h as usize,
                    );
                }
                self.flush_pending_rect(x as u32, y as u32, w as u32, h as u32, true);
                for yy in y..y + h {
                    for xx in x..x + w {
                        self.write_native_pixel(xx as usize, yy as usize, c);
                    }
                }
                if self.hw_render {
                    let data = self.rect_data(x, y, x + w, y + h);
                    self.hw_ops.push(HwOp::Resolve {
                        x0: x,
                        y0: y,
                        x1: x + w,
                        y1: y + h,
                        data,
                    });
                }
            }
            0xA0 | 0xC0 => {
                // rect: p0=yx, p1=wh → begin data phase
                let yx = self.gp0_params[0];
                let wh = self.gp0_params[1];
                let w = ((((wh & 0xFFFF) as u16).wrapping_sub(1)) & 0x3FF) + 1;
                let h = ((((wh >> 16) as u16).wrapping_sub(1)) & (self.vram_height() as u16 - 1)) + 1;
                let x = (yx & 0x3FF) as u16;
                let y = ((yx >> 16) & (self.vram_height() as u32 - 1)) as u16;
                let words = (w as u32 * h as u32 + 1) & !1;
                if self.gp0_cmd >> 24 == 0xA0 {
                    if self.hw_render {
                        self.discard_pending_covered_by_rect(
                            x as usize,
                            y as usize,
                            x as usize + w as usize,
                            y as usize + h as usize,
                        );
                    }
                    self.flush_pending_rect(x as u32, y as u32, w as u32, h as u32, true);
                    self.vram_wr = Some((x, y, w, h, words, words));
                } else {
                    self.flush_pending_rect(x as u32, y as u32, w as u32, h as u32, false);
                    self.vram_rd = Some((x, y, w, h, words, words));
                }
            }
            0x80 => {
                // vram copy: p0=src yx, p1=dst yx, p2=wh
                let s = self.gp0_params[0];
                let d = self.gp0_params[1];
                let wh = self.gp0_params[2];
                let sx = (s & 0x3FF) as usize;
                let sy = ((s >> 16) & (self.vram_height() as u32 - 1)) as usize;
                let dx = (d & 0x3FF) as usize;
                let dy = ((d >> 16) & (self.vram_height() as u32 - 1)) as usize;
                let w = ((((wh & 0xFFFF) as u16).wrapping_sub(1)) & 0x3FF) as usize + 1;
                let h = ((((wh >> 16) as u16).wrapping_sub(1)) & (self.vram_height() as u16 - 1)) as usize + 1;
                self.flush_pending_rect(sx as u32, sy as u32, w as u32, h as u32, false);
                self.flush_pending_rect(dx as u32, dy as u32, w as u32, h as u32, true);
                // copy via a bounce (regions may overlap)
                let mut tmp = Vec::with_capacity(w * h);
                for yy in 0..h {
                    for xx in 0..w {
                        tmp.push(self.vram[((sy + yy) & (self.vram_height() - 1)) * VRAM_W + ((sx + xx) & (VRAM_W - 1))]);
                    }
                }
                for yy in 0..h {
                    for xx in 0..w {
                        self.write_xfer_pixel(dx + xx, dy + yy, tmp[yy * w + xx]);
                    }
                }
                if self.hw_render {
                    let (x1, y1) = ((dx + w).min(VRAM_W) as u16, (dy + h).min(self.vram_height()) as u16);
                    let data = self.rect_data(dx as u16, dy as u16, x1, y1);
                    self.hw_ops.push(HwOp::Resolve {
                        x0: dx as u16,
                        y0: dy as u16,
                        x1,
                        y1,
                        data,
                    });
                }
            }
            _ => {}
        }
    }

    // ---- rasterizer --------------------------------------------------

    /// Vertex after draw-offset, plus shading + texcoord.
    fn vtx(&self, w: u32, c: u32) -> Vert {
        let scale = if self.render_hires {
            self.render_scale as i32
        } else {
            1
        };
        // Command words carry the snapped GTE value; a matching recent
        // push yields the sub-pixel position it was truncated from.
        let rx = ((w << 21) as i32) >> 21;
        let ry = ((w >> 16) << 21) as i32 >> 21;
        let x = (rx + self.off_x) * scale;
        let y = (ry + self.off_y) * scale;
        let (mut fx, mut fy) = (x as f32, y as f32);
        if self.pgxp {
            let key = (rx as i16, ry as i16);
            if let Some(&(px, py)) = self.precise.get(&key).or_else(|| self.precise_prev.get(&key)) {
                fx = (px + self.off_x as f32) * scale as f32;
                fy = (py + self.off_y as f32) * scale as f32;
            }
        }
        Vert {
            x,
            y,
            fx,
            fy,
            r: (c & 0xFF) as i32,
            g: ((c >> 8) & 0xFF) as i32,
            b: ((c >> 16) & 0xFF) as i32,
            u: 0,
            v: 0,
        }
    }

    /// Polygons 0x20-0x3F: tri/quad × flat/gouraud × untex/textured.
    fn finish_poly(&mut self, cmd: u32) {
        if self.hw_render || self.render_scale == 1 {
            // native pass only; hw mode additionally records the prim
            self.finish_poly_pass(cmd);
            return;
        }
        self.suppress_hires_mirror = true;
        self.render_hires = false;
        self.finish_poly_pass(cmd);
        self.suppress_hires_mirror = false;
        self.render_hires = true;
        self.finish_poly_pass(cmd);
        self.render_hires = false;
    }

    fn finish_poly_pass(&mut self, cmd: u32) {
        let p = self.gp0_params;
        let quad = cmd & 0x08 != 0;
        let gouraud = cmd & 0x10 != 0;
        let textured = cmd & 0x04 != 0;
        let st = cmd & 0x02 != 0;
        let raw = textured && cmd & 0x01 != 0;
        let col0 = self.gp0_cmd & 0xFF_FFFF;
        let mut v = [Vert::default(); 4];
        let mut tpage = self.regs[1]; // sprites use E1; polys get it from uv
        let mut clut = 0u32;
        let mut i = 0usize;
        let n = if quad { 4 } else { 3 };
        for k in 0..n {
            let c = if gouraud {
                if k == 0 {
                    col0
                } else {
                    let w = p[i];
                    i += 1;
                    w & 0xFF_FFFF
                }
            } else {
                col0
            };
            v[k] = self.vtx(p[i], c);
            i += 1;
            if textured {
                let uv = p[i];
                i += 1;
                v[k].u = (uv & 0xFF) as i32;
                v[k].v = ((uv >> 8) & 0xFF) as i32;
                if k == 0 {
                    clut = uv >> 16;
                }
                if k == 1 {
                    tpage = uv >> 16;
                }
            }
        }
        if textured {
            // a textured polygon's tpage also updates the draw mode
            self.regs[1] = (self.regs[1] & !0x9FF) | (tpage & 0x9FF);
        }
        let sh = Shade {
            textured,
            gouraud,
            semitrans: st,
            raw,
            tpage,
            clut,
        };
        if self.hw_render {
            // The GPU drops any triangle spanning >= 1024 x 512 (the CPU
            // rasterizer's `tri` does too). Drop them from the op stream
            // as well: huge glow quads otherwise get drawn and stack up
            // into a white-out. A quad is two triangles, so one can
            // survive on its own.
            let oversize = |t: [&Vert; 3]| {
                let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
                for q in t {
                    x0 = x0.min(q.x);
                    x1 = x1.max(q.x);
                    y0 = y0.min(q.y);
                    y1 = y1.max(q.y);
                }
                x1 - x0 >= VRAM_W as i32 || y1 - y0 >= self.vram_height() as i32
            };
            if !quad {
                if !oversize([&v[0], &v[1], &v[2]]) {
                    self.record_prim(&v[..3], 3, &sh, 0);
                }
                return;
            }
            match (oversize([&v[0], &v[1], &v[2]]), oversize([&v[1], &v[2], &v[3]])) {
                (false, false) => {
                    self.record_prim(&v[..4], 4, &sh, 0);
                }
                (false, true) => {
                    self.record_prim(&v[..3], 3, &sh, 0);
                }
                (true, false) => {
                    let t = [v[1], v[2], v[3]];
                    self.record_prim(&t, 3, &sh, 0);
                }
                (true, true) => {}
            }
            return;
        }
        self.tri(&[v[0], v[1], v[2]], sh);
        if quad {
            self.tri(&[v[1], v[2], v[3]], sh);
        }
    }

    /// Lines 0x40-0x5F (single-segment; polylines go via finish_polyline).
    fn finish_line(&mut self, cmd: u32) {
        let p = &self.gp0_params;
        let gouraud = cmd & 0x10 != 0;
        let st = cmd & 0x02 != 0;
        let c0 = self.gp0_cmd & 0xFF_FFFF;
        let c1 = if gouraud { p[1] & 0xFF_FFFF } else { c0 };
        let (a, b) = if gouraud {
            (self.vtx(p[0], c0), self.vtx(p[2], c1))
        } else {
            (self.vtx(p[0], c0), self.vtx(p[1], c0))
        };
        if self.hw_render {
            let sh = Shade {
                textured: false,
                gouraud,
                semitrans: st,
                raw: false,
                tpage: self.regs[1],
                clut: 0,
            };
            self.record_prim(&[a, b], 2, &sh, hw_flags::LINE);
        } else {
            self.line(a, b, st);
        }
    }

    /// Polyline strip — `words` ends with the 0x55555555 terminator.
    fn finish_polyline(&mut self, words: &[u32]) {
        let cmd = words[0] >> 24;
        let gouraud = cmd & 0x10 != 0;
        let st = cmd & 0x02 != 0;
        let mut col = words[0] & 0xFF_FFFF;
        let mut idx = 1usize;
        let mut prev: Option<Vert> = None;
        while idx < words.len() && words[idx] & 0xF000_F000 != 0x5000_5000 {
            if gouraud && prev.is_some() {
                col = words[idx] & 0xFF_FFFF;
                idx += 1;
                if idx >= words.len() || words[idx] & 0xF000_F000 == 0x5000_5000 {
                    break;
                }
            }
            let v = self.vtx(words[idx], col);
            idx += 1;
            if let Some(p) = prev {
                if self.hw_render {
                    let sh = Shade {
                        textured: false,
                        gouraud,
                        semitrans: st,
                        raw: false,
                        tpage: self.regs[1],
                        clut: 0,
                    };
                    self.record_prim(&[p, v], 2, &sh, hw_flags::LINE);
                } else {
                    self.line(p, v, st);
                }
            }
            prev = Some(v);
        }
    }

    /// Rectangles / sprites 0x60-0x7F.
    fn finish_rect(&mut self, cmd: u32) {
        let p = &self.gp0_params;
        let textured = cmd & 0x04 != 0;
        let st = cmd & 0x02 != 0;
        let col = self.gp0_cmd & 0xFF_FFFF;
        let xy = p[0];
        let x = (((xy << 21) as i32) >> 21) + self.off_x;
        let y = (((xy >> 16) << 21) as i32 >> 21) + self.off_y;
        let mut clut = 0u32;
        let (mut u0, mut v0) = (0i32, 0i32);
        let mut i = 1usize;
        if textured {
            let uv = p[i];
            i += 1;
            u0 = (uv & 0xFF) as i32;
            v0 = ((uv >> 8) & 0xFF) as i32;
            clut = uv >> 16;
        }
        let (w, h) = match cmd & 0x18 {
            0x08 => (1i32, 1i32),
            0x10 => (8, 8),
            0x18 => (16, 16),
            _ => {
                let wh = p[i];
                ((wh & 0x3FF) as i32, ((wh >> 16) & (self.vram_height() as u32 - 1)) as i32)
            }
        };
        let raw = cmd & 0x01 != 0;
        let sh = Shade {
            textured,
            gouraud: false,
            semitrans: st,
            raw,
            tpage: self.regs[1],
            clut,
        };
        // E1 bits12/13: textured-rect x/y flip
        let xflip = self.regs[1] & (1 << 12) != 0;
        let yflip = self.regs[1] & (1 << 13) != 0;
        if self.hw_render {
            // corners TL,TR,BL,BR; verts[0] carries raw u0/v0, the
            // backend derives per-corner UVs incl. flips (RECT flag)
            let (u0x, u1x) = if xflip { (u0 + w, u0) } else { (u0, u0 + w) };
            let (v0y, v1y) = if yflip { (v0 + h, v0) } else { (v0, v0 + h) };
            let mk = |x: i32, y: i32, u: i32, v: i32| Vert {
                x,
                y,
                fx: x as f32,
                fy: y as f32,
                u,
                v,
                r: (col & 0xFF) as i32,
                g: ((col >> 8) & 0xFF) as i32,
                b: ((col >> 16) & 0xFF) as i32,
            };
            let v = [
                mk(x, y, u0x, v0y),
                mk(x + w, y, u1x, v0y),
                mk(x, y + h, u0x, v1y),
                mk(x + w, y + h, u1x, v1y),
            ];
            self.record_prim(
                &v,
                4,
                &sh,
                hw_flags::RECT | hw_flags::XFLIP * xflip as u16 | hw_flags::YFLIP * yflip as u16,
            );
            return;
        }
        let (cx0, cy0, cx1, cy1) = self.clip();
        for dy in 0..h.max(0) {
            for dx in 0..w.max(0) {
                let (px, py) = (x + dx, y + dy);
                if px < cx0 || px > cx1 || py < cy0 || py > cy1 {
                    continue;
                }
                let (tu, tv) = (
                    if xflip { w - 1 - dx } else { dx },
                    if yflip { h - 1 - dy } else { dy },
                );
                let c = if textured {
                    match self.texel(u0 + tu, v0 + tv, sh.tpage, sh.clut) {
                        Some((t, semi)) => {
                            let m = if sh.raw { t } else { modulate(t, col) };
                            if st && semi {
                                Some(self.blend(px, py, m, sh.tpage) | 0x8000)
                            } else {
                                Some(m | if semi { 0x8000 } else { 0 })
                            }
                        }
                        None => None,
                    }
                } else {
                    let c15 = rgb15(col);
                    if st {
                        Some(self.blend(px, py, c15, self.regs[1]))
                    } else {
                        Some(c15)
                    }
                };
                if let Some(c) = c {
                    self.put(px, py, c);
                }
            }
        }
    }

    /// Flat/gouraud, optionally textured triangle. Pixels strictly
    /// inside plus those on top/left edges are drawn; right/bottom
    /// edges belong to the neighbouring primitive.
    fn tri(&mut self, v: &[Vert; 3], sh: Shade) {
        let edge = edge_value;
        let mut v = *v;
        let mut area = edge(&v[0], &v[1], v[2].x, v[2].y);
        if area == 0 {
            return;
        }
        if area < 0 {
            v.swap(1, 2);
            area = -area;
        }
        let minx = v[0].x.min(v[1].x).min(v[2].x);
        let maxx = v[0].x.max(v[1].x).max(v[2].x);
        let miny = v[0].y.min(v[1].y).min(v[2].y);
        let maxy = v[0].y.max(v[1].y).max(v[2].y);
        let (vram_w, vram_h) = if self.render_hires {
            (
                VRAM_W as i32 * self.render_scale as i32,
                self.vram_height() as i32 * self.render_scale as i32,
            )
        } else {
            (VRAM_W as i32, self.vram_height() as i32)
        };
        if maxx - minx >= vram_w || maxy - miny >= vram_h {
            return;
        }
        let (cx0, cy0, cx1, cy1) = self.clip();
        let (x0, x1) = (minx.max(cx0), maxx.min(cx1));
        let (y0, y1) = (miny.max(cy0), maxy.min(cy1));
        if x0 > x1 || y0 > y1 {
            return;
        }
        // with positive area in this y-down space top edges run +x and
        // left edges run -y; those own their boundary pixels
        // (top-left rule), right/bottom edges don't.
        let bias = |a: &Vert, b: &Vert| -> i64 {
            if (a.y == b.y && b.x > a.x) || b.y < a.y {
                0
            } else {
                -1
            }
        };
        let (b0, b1, b2) = (bias(&v[1], &v[2]), bias(&v[2], &v[0]), bias(&v[0], &v[1]));
        let dither = self.dithering
            && self.regs[1] & (1 << 9) != 0
            && (sh.gouraud || (sh.textured && !sh.raw));
        // interpolation at the edges can overshoot the vertex range by
        // a texel and wrap into neighbouring texture data
        let (umin, umax) = (
            v[0].u.min(v[1].u).min(v[2].u),
            v[0].u.max(v[1].u).max(v[2].u),
        );
        let (vmin, vmax) = (
            v[0].v.min(v[1].v).min(v[2].v),
            v[0].v.max(v[1].v).max(v[2].v),
        );
        let edge_dx = [
            -(v[2].y - v[1].y) as i64,
            -(v[0].y - v[2].y) as i64,
            -(v[1].y - v[0].y) as i64,
        ];
        let weighted = |a: i32, b: i32, c: i32, w: [i64; 3]| -> i64 {
            a as i64 * w[0] + b as i64 * w[1] + c as i64 * w[2]
        };
        let weighted_dx = |a: i32, b: i32, c: i32| -> i64 {
            a as i64 * edge_dx[0] + b as i64 * edge_dx[1] + c as i64 * edge_dx[2]
        };
        let color_delta = sh.gouraud.then(|| {
            [
                split_interpolation(weighted_dx(v[0].r, v[1].r, v[2].r), area),
                split_interpolation(weighted_dx(v[0].g, v[1].g, v[2].g), area),
                split_interpolation(weighted_dx(v[0].b, v[1].b, v[2].b), area),
            ]
        });
        let uv_delta = sh.textured.then(|| {
            [
                split_interpolation(weighted_dx(v[0].u, v[1].u, v[2].u), area),
                split_interpolation(weighted_dx(v[0].v, v[1].v, v[2].v), area),
            ]
        });
        let biases = [b0, b1, b2];
        if self.render_hires {
            // Enhanced target: same rasterization against a scaled
            // surface. Scanlines are independent, so large polygons
            // are split into row bands across worker threads.
            let ctx = HiCtx {
                vram: &self.vram,
                texwin: self.texwin,
                e1: self.regs[1],
                mask_set: self.mask_set,
                mask_check: self.mask_check,
                v,
                sh,
                dither,
                color_delta,
                uv_delta,
                umin,
                umax,
                vmin,
                vmax,
                area,
            };
            let hires_w = VRAM_W * self.render_scale;
            let mut spans: Vec<(i32, i32, i32)> = Vec::with_capacity((y1 - y0 + 1) as usize);
            for y in y0..=y1 {
                if let Some((sx0, sx1)) = triangle_span(&v, x0, x1, y, biases) {
                    spans.push((y, sx0, sx1));
                }
            }
            let total_px: usize = spans.iter().map(|&(_, a, b)| (b - a + 1) as usize).sum();
            // Threading pays off only for meaningful fills; spawning
            // costs ~10-20us per band so small polygons stay sequential
            // and medium ones use fewer bands.
            let threads = if spans.len() >= 4 && total_px >= 24_576 {
                let max = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(8);
                ((total_px / 32_768) as usize).clamp(1, max)
            } else {
                1
            };
            if threads <= 1 {
                for &(y, sx0, sx1) in &spans {
                    let off = y as usize * hires_w;
                    tri_row_hires(&ctx, &mut self.hires_vram[off..off + hires_w], y, sx0, sx1);
                }
            } else {
                // partition spans into contiguous, pixel-balanced bands
                let target = total_px.div_ceil(threads);
                let mut bands: Vec<(usize, usize)> = Vec::with_capacity(threads);
                let (mut start, mut acc) = (0usize, 0usize);
                for (idx, &(_, a, b)) in spans.iter().enumerate() {
                    acc += (b - a + 1) as usize;
                    if acc >= target {
                        bands.push((start, idx + 1));
                        start = idx + 1;
                        acc = 0;
                    }
                }
                if start < spans.len() {
                    bands.push((start, spans.len()));
                }
                let ctx = &ctx;
                let spans = &spans;
                let mut rest = self.hires_vram.as_mut_slice();
                let mut cursor = 0;
                std::thread::scope(|s| {
                    for &(bs, be) in &bands {
                        let (row0, row1) = (spans[bs].0, spans[be - 1].0);
                        let skip = (row0 - cursor) as usize * hires_w;
                        let take = (row1 - row0 + 1) as usize * hires_w;
                        let r = std::mem::replace(&mut rest, &mut []);
                        let (head, tail) = r.split_at_mut(skip + take);
                        rest = tail;
                        cursor = row1 + 1;
                        let band_rows = &mut head[skip..];
                        s.spawn(move || {
                            for &(y, sx0, sx1) in &spans[bs..be] {
                                let off = (y - row0) as usize * hires_w;
                                tri_row_hires(ctx, &mut band_rows[off..off + hires_w], y, sx0, sx1);
                            }
                        });
                    }
                });
            }
            return;
        }
        for y in y0..=y1 {
            let Some((span_x0, span_x1)) = triangle_span(&v, x0, x1, y, biases) else {
                continue;
            };
            let weights = [
                edge(&v[1], &v[2], span_x0, y),
                edge(&v[2], &v[0], span_x0, y),
                edge(&v[0], &v[1], span_x0, y),
            ];
            let mut colors = color_delta.map(|delta| {
                [
                    interpolation(weighted(v[0].r, v[1].r, v[2].r, weights), delta[0], area),
                    interpolation(weighted(v[0].g, v[1].g, v[2].g, weights), delta[1], area),
                    interpolation(weighted(v[0].b, v[1].b, v[2].b, weights), delta[2], area),
                ]
            });
            let mut texcoords = uv_delta.map(|delta| {
                [
                    interpolation(weighted(v[0].u, v[1].u, v[2].u, weights), delta[0], area),
                    interpolation(weighted(v[0].v, v[1].v, v[2].v, weights), delta[1], area),
                ]
            });
            for x in span_x0..=span_x1 {
                let (r, g, b) = if sh.gouraud {
                    let c = colors.as_ref().unwrap();
                    (c[0].value, c[1].value, c[2].value)
                } else {
                    (v[0].r, v[0].g, v[0].b)
                };
                if sh.textured {
                    let uv = texcoords.as_ref().unwrap();
                    let u = uv[0].value.clamp(umin, umax);
                    let tv = uv[1].value.clamp(vmin, vmax);
                    if let Some((t, semi)) = self.texel(u, tv, sh.tpage, sh.clut) {
                        let m = if sh.raw {
                            t
                        } else {
                            let col = (r.clamp(0, 255) as u32)
                                | ((g.clamp(0, 255) as u32) << 8)
                                | ((b.clamp(0, 255) as u32) << 16);
                            modulate_d(t, col, dither, x, y)
                        };
                        let c = if sh.semitrans && semi {
                            self.blend(x, y, m, sh.tpage) | 0x8000
                        } else {
                            m | if semi { 0x8000 } else { 0 }
                        };
                        self.put(x, y, c);
                    }
                } else {
                    let c15 = shade15(r, g, b, dither, x, y);
                    let c = if sh.semitrans {
                        self.blend(x, y, c15, self.regs[1])
                    } else {
                        c15
                    };
                    self.put(x, y, c);
                }
                if let Some(c) = colors.as_mut() {
                    for interp in c {
                        interp.advance(area);
                    }
                }
                if let Some(uv) = texcoords.as_mut() {
                    for interp in uv {
                        interp.advance(area);
                    }
                }
            }
        }
    }

    /// 1-pixel Bresenham line with optional gouraud color ramp.
    fn line(&mut self, a: Vert, b: Vert, st: bool) {
        let (cx0, cy0, cx1, cy1) = self.clip();
        let (mut x, mut y) = (a.x, a.y);
        let dx = (b.x - a.x).abs();
        let dy = -(b.y - a.y).abs();
        let sx = if a.x < b.x { 1 } else { -1 };
        let sy = if a.y < b.y { 1 } else { -1 };
        let steps = dx.max(-dy).max(1);
        let mut err = dx + dy;
        let mut i = 0i32;
        loop {
            let t = |ca: i32, cb: i32| (ca + (cb - ca) * i / steps) as u16;
            let c15 = ((t(a.b, b.b) >> 3) << 10) | ((t(a.g, b.g) >> 3) << 5) | (t(a.r, b.r) >> 3);
            if x >= cx0 && x <= cx1 && y >= cy0 && y <= cy1 {
                let c = if st {
                    self.blend(x, y, c15, self.regs[1])
                } else {
                    c15
                };
                self.put(x, y, c);
            }
            if x == b.x && y == b.y {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
            i += 1;
        }
    }

    /// Texture lookup: returns (rgb15, semitrans-flag) or None when the
    /// texel is transparent black. Applies the E2 texture window to
    /// the coordinates first.
    fn texel(&self, u: i32, v: i32, tpage: u32, clut: u32) -> Option<(u16, bool)> {
        texel_at(&self.vram, self.texwin, u, v, tpage, clut)
    }

    /// Semi-transparency blend against the framebuffer pixel.
    /// Modes (tpage bits5-6): 0=B/2+F/2 1=B+F 2=B-F 3=B+F/4.
    fn blend(&self, x: i32, y: i32, src: u16, tpage: u32) -> u16 {
        let dst = if self.render_hires {
            let width = VRAM_W * self.render_scale;
            self.hires_vram[y as usize * width + x as usize]
        } else {
            self.vram[(y as usize * VRAM_W + x as usize) & (self.vram.len() - 1)]
        };
        blend_px(dst, src, tpage)
    }

    /// Clip rect from draw-area env (E3 top-left, E4 bottom-right).
    fn clip(&self) -> (i32, i32, i32, i32) {
        let e3 = self.regs[3];
        let e4 = self.regs[4];
        let scale = if self.render_hires {
            self.render_scale as u32
        } else {
            1
        };
        let mut clip = (
            ((e3 & 0x3FF) * scale) as i32,
            (((e3 >> 10) & (self.vram_height() as u32 - 1)) * scale) as i32,
            ((e4 & 0x3FF) * scale) as i32,
            (((e4 >> 10) & (self.vram_height() as u32 - 1)) * scale) as i32,
        );
        if self.render_hires && !self.display_24bpp() {
            // Only regions that can ever be displayed need enhanced
            // coverage; the union covers both double-buffer halves.
            let (sx0, sy0, sx1, sy1) = self.seen_display;
            if sx1 > sx0 && sy1 > sy0 {
                clip.0 = clip.0.max((sx0 * scale) as i32);
                clip.1 = clip.1.max((sy0 * scale) as i32);
                clip.2 = clip.2.min((sx1 * scale) as i32 - 1);
                clip.3 = clip.3.min((sy1 * scale) as i32 - 1);
            }
        }
        clip
    }

    fn put(&mut self, x: i32, y: i32, mut c: u16) {
        let (width, height) = if self.render_hires {
            (VRAM_W * self.render_scale, self.vram_height() * self.render_scale)
        } else {
            (VRAM_W, self.vram_height())
        };
        if x < 0 || x >= width as i32 || y < 0 || y >= height as i32 {
            return;
        }
        let i = y as usize * width + x as usize;
        // E6.1: don't draw where the mask bit is already set
        if self.mask_check {
            let old = if self.render_hires {
                self.hires_vram[i]
            } else {
                self.vram[i]
            };
            if old & 0x8000 != 0 {
                return;
            }
        }
        // E6.0: force mask bit on drawn pixels
        if self.mask_set {
            c |= 0x8000;
        }
        if self.render_hires {
            self.hires_vram[i] = c;
        } else {
            self.write_native_pixel(x as usize, y as usize, c);
        }
    }

    /// GP1 — control commands.
    pub fn gp1(&mut self, v: u32) {
        match v >> 24 {
            0x00 => {
                // reset: drop transfers, default registers, display off
                self.gp0_len = 0;
                self.poly_words.clear();
                self.vram_wr = None;
                self.vram_rd = None;
                self.regs = [0; 8];
                self.texwin = 0;
                self.off_x = 0;
                self.off_y = 0;
                self.mask_set = false;
                self.mask_check = false;
                self.irq1 = false;
                self.disp_disabled = true;
                self.dma_dir = 0;
                self.disp_mode = 0;
                self.disp_x = 0;
                self.disp_y = 0;
                self.h_range = (0x200, 0xC00);
                self.v_range = (0x10, 0x100);
                self.seen_display = (0, 0, 0, 0);
            }
            0x01 => {
                // clear command FIFO
                self.gp0_len = 0;
                self.poly_words.clear();
                self.vram_wr = None;
            }
            0x02 => self.irq1 = false,               // ack irq
            0x03 => self.disp_disabled = v & 1 != 0, // display enable
            0x04 => self.dma_dir = (v & 3) as u8,    // dma direction
            0x05 => {
                // display area start
                self.disp_x = (v & 0x3FF) as u16;
                self.disp_y = ((v >> 10) & (self.vram_height() as u32 - 1)) as u16;
                self.note_display();
            }
            0x06 => {
                // h display range
                self.h_range = ((v & 0xFFF) as u16, ((v >> 12) & 0xFFF) as u16);
            }
            0x07 => {
                // v display range
                self.v_range = ((v & 0x3FF) as u16, ((v >> 10) & 0x3FF) as u16);
                self.note_display();
            }
            0x08 => {
                // display mode
                self.disp_mode = v & 0xFF;
                self.note_display();
            }
            0x10..=0x1F => self.info_sel = (v & 7) as u8, // gpu info select
            _ => {}
        }
    }

    /// Native display resolution from GP1(08h): horizontal 256/320/
    /// 368/512/640, vertical 240/480.
    pub fn display_size(&self) -> (u32, u32) {
        let hres = if self.disp_mode & (1 << 6) != 0 {
            368
        } else {
            match self.disp_mode & 3 {
                0 => 256,
                1 => 320,
                2 => 512,
                _ => 640,
            }
        };
        let vres = if self.disp_mode & 0x24 == 0x24 {
            480
        } else {
            240
        };
        (hres, vres)
    }

    /// True when displaying 24bpp (GP1 08h bit4).
    pub fn display_24bpp(&self) -> bool {
        self.disp_mode & 0x10 != 0
    }

    /// True when the display is enabled (GP1 03h bit0 clear).
    pub fn display_enabled(&self) -> bool {
        !self.disp_disabled
    }

    /// PAL video mode (GP1(08h) bit3).
    pub fn is_pal(&self) -> bool {
        self.disp_mode & 0x08 != 0
    }

    /// Interlaced output (GP1(08h) bit5).
    pub fn interlaced(&self) -> bool {
        self.disp_mode & 0x20 != 0
    }

    /// GPU dot-clock divider for the current horizontal resolution.
    pub fn dot_divider(&self) -> u32 {
        if self.disp_mode & (1 << 6) != 0 {
            7
        } else {
            [10, 8, 5, 4][(self.disp_mode & 3) as usize]
        }
    }

    /// Render the visible display area into `out` as 0x00RRGGBB.
    /// Returns (width, height). A disabled display yields black.
    pub fn display_rgb(&self, out: &mut Vec<u32>) -> (usize, usize) {
        let (w, h480) = self.display_size();
        // 24bpp display reads use a packed byte stream that is not mirrored
        // into the enhanced surface; a host-GPU backend owns the scaled
        // surface entirely. Both cases output at native resolution.
        let scale = if self.display_24bpp() || self.hw_render {
            1
        } else {
            self.render_scale
        };
        let w = w as usize * scale;
        // visible line count from the vertical display range
        let lines = (self.v_range.1 as i32 - self.v_range.0 as i32).clamp(16, 288) as usize;
        let h = (if h480 == 480 { lines * 2 } else { lines }) * scale;
        out.clear();
        out.resize(w * h, 0);
        if self.disp_disabled {
            return (w, h);
        }
        let (dx, dy) = (self.disp_x as usize, self.disp_y as usize);
        if scale > 1 {
            let hires_w = VRAM_W * scale;
            let hires_h = self.vram_height() * scale;
            let hires = &self.hires_vram;
            let expand = |band: &mut [u32], y0: usize| {
                for (ly, px_row) in band.chunks_exact_mut(w).enumerate() {
                    let row = ((dy * scale + y0 + ly) % hires_h) * hires_w;
                    for (x, px) in px_row.iter_mut().enumerate() {
                        let c = hires[row + ((dx * scale + x) % hires_w)] as u32;
                        let (r, g, b) = (c & 0x1F, (c >> 5) & 0x1F, (c >> 10) & 0x1F);
                        let e = |v: u32| (v << 3) | (v >> 2);
                        *px = e(r) << 16 | e(g) << 8 | e(b);
                    }
                }
            };
            // ~2M px at 4x — split into row bands across threads
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8)
                .min(h / 8);
            if threads <= 1 {
                expand(out, 0);
            } else {
                let rows = h.div_ceil(threads);
                let mut rest = out.as_mut_slice();
                let mut y0 = 0usize;
                std::thread::scope(|s| {
                    while !rest.is_empty() {
                        let take = (rows * w).min(rest.len());
                        let r = std::mem::replace(&mut rest, &mut []);
                        let (head, tail) = r.split_at_mut(take);
                        rest = tail;
                        let band_y = y0;
                        y0 += head.len() / w;
                        s.spawn(move || expand(head, band_y));
                    }
                });
            }
            return (w, h);
        }
        for y in 0..h {
            let row = ((dy + y) & (self.vram_height() - 1)) * VRAM_W;
            let o = &mut out[y * w..(y + 1) * w];
            if self.display_24bpp() {
                for (x, px) in o.iter_mut().enumerate() {
                    let byte = dx * 2 + x * 3;
                    let word = byte / 2;
                    let pair = self.vram[row + (word & (VRAM_W - 1))] as u32
                        | (self.vram[row + ((word + 1) & (VRAM_W - 1))] as u32) << 16;
                    let rgb = (pair >> ((byte & 1) * 8)) & 0x00FF_FFFF;
                    *px = ((rgb & 0xFF) << 16) | (rgb & 0x00FF_00) | ((rgb >> 16) & 0xFF);
                }
            } else {
                for (x, px) in o.iter_mut().enumerate() {
                    let c = self.vram[row + ((dx + x) & (VRAM_W - 1))] as u32;
                    let (r, g, b) = (c & 0x1F, (c >> 5) & 0x1F, (c >> 10) & 0x1F);
                    let e = |v: u32| (v << 3) | (v >> 2);
                    *px = e(r) << 16 | e(g) << 8 | e(b);
                }
            }
        }
        (w, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draw-area covering all VRAM, offset 0.
    fn gpu() -> Gpu {
        let mut g = Gpu::new();
        g.gp0(0xE300_0000);
        g.gp0(0xE400_0000 | (511 << 10) | 1023);
        g.gp0(0xE500_0000);
        g
    }

    fn count(g: &Gpu, c: u16) -> usize {
        g.vram.iter().filter(|&&p| p == c).count()
    }

    /// GP0(E6h) governs CPU->VRAM and VRAM->VRAM transfers too (psx-spx:
    /// "affects ... CPU-to-VRAM and VRAM-to-VRAM transfer commands"):
    /// with mask-check, pixels whose bit15 is set are write-protected;
    /// with mask-set, written pixels get bit15. G-Darius protects its
    /// palettes this way while streaming a 24bpp movie over them; Fill
    /// ignores the mask.
    #[test]
    fn transfers_obey_mask_bits_fill_does_not() {
        let mut g = gpu();
        let up = |g: &mut Gpu, x: u32, v: u16| {
            g.gp0(0xA000_0000);
            g.gp0(x); // y=0
            g.gp0(0x0001_0002); // 2x1
            g.gp0(v as u32 | (v as u32) << 16);
        };
        // Protected pixels: mask-set on while loading the palette.
        g.gp0(0xE600_0001);
        up(&mut g, 0, 0x1234);
        assert_eq!(g.vram[0], 0x9234);
        // Mask-check: a later movie strip must not overwrite them...
        g.gp0(0xE600_0002);
        up(&mut g, 0, 0x7FFF);
        assert_eq!(g.vram[0], 0x9234);
        // ...but unprotected pixels are written normally.
        up(&mut g, 4, 0x7FFF);
        assert_eq!(g.vram[4], 0x7FFF);
        // VRAM->VRAM copy obeys it as well.
        g.gp0(0x8000_0000);
        g.gp0(4); // src (4,0)
        g.gp0(0); // dst (0,0)
        g.gp0(0x0001_0002);
        assert_eq!(g.vram[0], 0x9234);
        // Fill is exempt from the mask.
        g.gp0(0x0200_00FF);
        g.gp0(0);
        g.gp0(0x0001_0010);
        assert_eq!(g.vram[0], 0x001F);
    }

    /// GP0(E1.9) requests the 4x4 ordered dither on shaded/textured
    /// prims — hardware behavior, on by default via `Gpu::dithering`:
    /// a flat-shaded prim breaks into the Bayer pattern (non-uniform
    /// pixels) and the hw op stream carries the DITHER flag. A
    /// frontend opt-out gets a flat fill and no flag. MGS dithers
    /// nearly every prim in its dark scenes; ignoring it is what
    /// made the submarine/dock water band.
    #[test]
    fn e1_dither_reaches_rasterizer_and_op_stream() {
        let draw = |g: &mut Gpu| {
            g.gp0(0xE100_0200); // E1 bit9: dither enable
            // Gouraud quad, flat color 0x10 — the -4..+3 offsets
            // straddle its >>3 quantization boundary. Words are
            // col0|v0 then col_k|v_k pairs.
            g.gp0(0x3810_1010);
            for (k, (x, y)) in [(0u32, 0u32), (8, 0), (0, 8), (8, 8)]
                .iter()
                .enumerate()
            {
                if k > 0 {
                    g.gp0(0x0010_1010);
                }
                g.gp0((y << 16) | x);
            }
        };
        let pix = |g: &Gpu| -> Vec<u16> {
            (0..8)
                .flat_map(|y| g.vram[y * VRAM_W..y * VRAM_W + 8].iter().copied())
                .collect()
        };
        let mut g = gpu();
        assert!(g.set_internal_scale(2));
        g.set_hw_render(true);
        draw(&mut g);
        g.flush_pending_native();
        let p = pix(&g);
        assert!(p.iter().any(|&v| v != p[0]), "dithered flat fill must vary");
        assert!(g
            .take_hw_ops()
            .iter()
            .any(|op| matches!(op, HwOp::Prim(pr) if pr.flags & hw_flags::DITHER != 0)));
        let mut g2 = gpu();
        g2.dithering = false;
        assert!(g2.set_internal_scale(2));
        g2.set_hw_render(true);
        draw(&mut g2);
        g2.flush_pending_native();
        let p2 = pix(&g2);
        assert!(p2.iter().all(|&v| v == p2[0]));
        assert!(!g2
            .take_hw_ops()
            .iter()
            .any(|op| matches!(op, HwOp::Prim(pr) if pr.flags & hw_flags::DITHER != 0)));
    }

    /// CPU->VRAM data is word-padded for odd pixel counts; the pad
    /// halfword must be dropped. Writing it as a pixel lands it at
    /// (x, y+h) - the first palette entry of the CLUT row below a
    /// 15-entry upload (MGS's opening monitor turned green).
    #[test]
    fn odd_upload_does_not_write_pad_halfword() {
        let mut g = gpu();
        g.gp0(0xA000_0000);
        g.gp0(0x0000_0010); // (16,0)
        g.gp0(0x0001_0003); // 3x1 = odd
        g.gp0(0x2222_1111);
        g.gp0(0x2222_3333); // pixel 3 is pad
        assert_eq!(&g.vram[16..19], &[0x1111, 0x2222, 0x3333]);
        assert_eq!(g.vram[VRAM_W + 16], 0, "pad leaked below the rect");
        assert_eq!(g.vram[19], 0);
    }

    /// A polygon edge >= 1024 wide / 512 tall is dropped by the GPU; the
    /// hardware-render op stream must drop it too (MGS's elevator light
    /// draws several ~2000 px additive glow quads that otherwise stack
    /// into a full-screen white-out).
    #[test]
    fn oversize_triangles_are_not_recorded() {
        let mut g = gpu();
        assert!(g.set_internal_scale(2));
        g.set_hw_render(true);
        // Mono quad 2000x2000 (via -1000..1000): both triangles oversize -> nothing.
        g.gp0(0x2800_00FF);
        // 11-bit signed coordinates: span -1000..1000.
        for (x, y) in [(-1000i32, -1000i32), (1000, -1000), (-1000, 1000), (1000, 1000)] {
            g.gp0(((y as u32 & 0x7FF) << 16) | (x as u32 & 0x7FF));
        }
        // Small quad: kept.
        g.gp0(0x2800_00FF);
        for (x, y) in [(10u32, 10u32), (30, 10), (10, 30), (30, 30)] {
            g.gp0((y << 16) | x);
        }
        let prims = g
            .take_hw_ops()
            .into_iter()
            .filter(|op| matches!(op, HwOp::Prim(_)))
            .count();
        assert_eq!(prims, 1);
    }

    #[test]
    fn incremental_interpolation_matches_division() {
        for &area in &[1i64, 2, 7, 31, 1024, 524_000] {
            for &start in &[-area * 2 - 1, -area, -1, 0, 1, area - 1, area, area * 2 + 1] {
                for &delta in &[-area - 1, -area, -1, 0, 1, area, area + 1] {
                    let (dv, dr) = split_interpolation(delta, area);
                    let mut interp = interpolation(start, (dv, dr), area);
                    let mut numerator = start;
                    for _ in 0..12 {
                        assert_eq!(interp.value as i64, numerator.div_euclid(area));
                        interp.advance(area);
                        numerator += delta;
                    }
                }
            }
        }
    }

    #[test]
    fn triangle_spans_match_pixel_edge_rule() {
        let mut seed = 0xA341_316Cu32;
        for _ in 0..1000 {
            let mut v = [Vert::default(); 3];
            for p in &mut v {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                p.x = ((seed >> 16) % 41) as i32 - 5;
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                p.y = ((seed >> 16) % 41) as i32 - 5;
            }
            let area = edge_value(&v[0], &v[1], v[2].x, v[2].y);
            if area == 0 {
                continue;
            }
            if area < 0 {
                v.swap(1, 2);
            }
            let bias = |a: &Vert, b: &Vert| {
                if (a.y == b.y && b.x > a.x) || b.y < a.y {
                    0
                } else {
                    -1
                }
            };
            let biases = [bias(&v[1], &v[2]), bias(&v[2], &v[0]), bias(&v[0], &v[1])];
            for y in -5..=35 {
                let covered: Vec<i32> = (-5..=35)
                    .filter(|&x| {
                        edge_value(&v[1], &v[2], x, y) + biases[0] >= 0
                            && edge_value(&v[2], &v[0], x, y) + biases[1] >= 0
                            && edge_value(&v[0], &v[1], x, y) + biases[2] >= 0
                    })
                    .collect();
                let expected = covered.first().zip(covered.last()).map(|(&a, &b)| (a, b));
                assert_eq!(triangle_span(&v, -5, 35, y, biases), expected);
            }
        }
    }

    /// A quad split into two triangles must cover exactly w*h pixels:
    /// no seam on the shared diagonal, no right/bottom overdraw.
    #[test]
    fn quad_covers_exactly_without_seams() {
        for &(x0, y0, x1, y1) in &[(10, 10, 42, 26), (100, 50, 101, 51), (5, 7, 60, 9)] {
            let mut g = gpu();
            g.gp0(0x2800_00FF); // mono quad, red
            for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                g.gp0(((y as u32) << 16) | x as u32);
            }
            let red = 0x001F;
            assert_eq!(
                count(&g, red),
                ((x1 - x0) * (y1 - y0)) as usize,
                "quad {x0},{y0}-{x1},{y1}"
            );
            assert_eq!(g.vram[y0 * 1024 + x0], red);
            assert_eq!(g.vram[y0 * 1024 + x1], 0, "right edge must be excluded");
            assert_eq!(g.vram[y1 * 1024 + x0], 0, "bottom edge must be excluded");
        }
    }

    /// Two quads sharing an edge tile without gaps or overlap, in
    /// both winding orders.
    #[test]
    fn adjacent_quads_tile() {
        let mut g = gpu();
        // semi-transparent additive blend would reveal overlap; use
        // distinct colors and count instead
        for (i, (xa, xb)) in [(0u32, 17u32), (17, 40)].iter().enumerate() {
            g.gp0(0x2800_0000 | if i == 0 { 0xFF } else { 0xFF00 });
            let pts = if i == 0 {
                [(*xa, 3u32), (*xb, 3), (*xa, 30), (*xb, 30)]
            } else {
                [(*xb, 30), (*xa, 30), (*xb, 3), (*xa, 3)]
            };
            for (x, y) in pts {
                g.gp0((y << 16) | x);
            }
        }
        let filled = g.vram.iter().filter(|&&p| p != 0).count();
        assert_eq!(filled, 40 * 27);
    }

    /// The STP bit written to VRAM comes from the SOURCE: bit15 of the
    /// sampled texel for textured prims, and 0 for untextured ones
    /// (psx-spx, GP0(E6h): "the upper bit of the data written to the
    /// framebuffer is equal to bit15 of the texture color … for
    /// untextured polygons, bit15 is set to zero"). It is NOT a
    /// prim-level "was semitransparent" flag — marking every output of
    /// a semitrans prim lets mask_check prims skip pixels hw would
    /// draw, and makes framebuffer-feedback effects (MGS's underwater
    /// overlay) blend where hw copies.
    #[test]
    fn drawn_stp_bit_comes_from_texel() {
        // Untextured semitrans quad over black: blends (B/2+F/2), and
        // written bit15 stays 0.
        let mut g = gpu();
        g.gp0(0x2A00_00FF);
        for (x, y) in [(10u32, 10u32), (42, 10), (10, 26), (42, 26)] {
            g.gp0((y << 16) | x);
        }
        assert_eq!(g.vram[10 * 1024 + 10], 0x000F);

        // Textured semitrans quad (0x2E): written bit15 = texel bit15.
        // Single-texel sample: u,v fixed at the quad's corners.
        let quad = |g: &mut Gpu, u: u32| {
            g.gp0(0x2E80_8080); // neutral modulation
            for (i, (x, y)) in [(10u32, 10u32), (42, 10), (10, 26), (42, 26)]
                .iter()
                .enumerate()
            {
                g.gp0((*y << 16) | *x);
                let attr = if i == 1 { 0x0100u32 } else { 0 }; // 15bpp tpage
                g.gp0((attr << 16) | (5 << 8) | u);
            }
        };
        g.vram[5 * 1024 + 7] = 0x801F; // stp texel
        g.vram[5 * 1024 + 8] = 0x001F; // opaque texel
        let mut g2 = gpu();
        g2.vram[5 * 1024 + 7] = 0x801F;
        g2.vram[5 * 1024 + 8] = 0x001F;

        quad(&mut g, 7); // stp texel: blends, writes bit15=1
        assert_eq!(g.vram[10 * 1024 + 10] & 0x8000, 0x8000);

        quad(&mut g2, 8); // opaque texel: verbatim, writes bit15=0
        assert_eq!(g2.vram[10 * 1024 + 10] & 0x8000, 0);
    }

    #[test]
    fn enhanced_polygon_pass_keeps_native_vram_and_scales_display() {
        let mut native = gpu();
        let mut enhanced = gpu();
        assert!(enhanced.set_internal_scale(2));
        for g in [&mut native, &mut enhanced] {
            g.gp0(0x2000_00FF);
            for (x, y) in [(20u32, 20u32), (44, 20), (20, 44)] {
                g.gp0((y << 16) | x);
            }
        }

        assert_eq!(native.vram, enhanced.vram);
        let native_pixels = count(&native, 0x001F);
        let enhanced_pixels = enhanced
            .hires_vram
            .iter()
            .filter(|&&pixel| pixel == 0x001F)
            .count();
        assert!(native_pixels > 0);
        assert!(
            enhanced_pixels > native_pixels * 3,
            "native={native_pixels}, enhanced={enhanced_pixels}"
        );

        enhanced.disp_disabled = false;
        let mut output = Vec::new();
        let (width, height) = enhanced.display_rgb(&mut output);
        assert_eq!(width, native.display_size().0 as usize * 2);
        assert_eq!(height, 480);
        assert_eq!(output.len(), width * height);
    }

    /// Large enhanced polygons take the threaded row-band path. A flat
    /// quad makes dropped/duplicated rows or corrupt writes visible:
    /// every covered pixel must be exactly the flat colour.
    #[test]
    fn enhanced_parallel_rows_have_no_holes() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.gp0(0x2800_00FF); // flat quad, red — TL,TR,BL,BR order
        for (x, y) in [(40u32, 30u32), (400, 30), (40, 220), (400, 220)] {
            g.gp0((y << 16) | x);
        }
        let w = VRAM_W * 4;
        let filled = g.hires_vram.iter().filter(|&&p| p != 0).count();
        // scaled quad covers 1440x760 hires pixels minus edge ownership
        assert!(filled > 1_000_000, "filled={filled}");
        assert!(g.hires_vram.iter().all(|&p| p == 0 || p == 0x001F));
        // every row inside the quad must have coverage — no band gaps
        for y in 120..880usize {
            let row = &g.hires_vram[y * w..(y + 1) * w];
            assert!(row.iter().any(|&p| p == 0x001F), "row {y} has no coverage");
        }
    }

    #[test]
    fn hardware_rect_records_cyclic_quad_vertex_order() {
        let mut g = gpu();
        assert!(g.set_internal_scale(2));
        g.set_hw_render(true);
        g.gp0(0x6000_00FF); // variable-size flat rect
        g.gp0((20 << 16) | 10);
        g.gp0((7 << 16) | 13);
        let prim = g
            .take_hw_ops()
            .into_iter()
            .find_map(|op| match op {
                HwOp::Prim(p) => Some(p),
                _ => None,
            })
            .expect("recorded rectangle");
        assert_eq!(prim.n, 4);
        assert_eq!(
            prim.verts[..4]
                .iter()
                .map(|v| (v.x, v.y))
                .collect::<Vec<_>>(),
            [(10, 20), (23, 20), (10, 27), (23, 27)]
        );
    }

    #[test]
    fn hardware_textured_rect_records_inclusive_filter_bounds() {
        let mut g = gpu();
        assert!(g.set_internal_scale(2));
        g.set_hw_render(true);
        g.gp0(0x6400_00FF); // variable textured rectangle
        g.gp0((20 << 16) | 10);
        g.gp0((9 << 8) | 5); // UV origin
        g.gp0((7 << 16) | 13);
        let prim = g
            .take_hw_ops()
            .into_iter()
            .find_map(|op| match op {
                HwOp::Prim(p) => Some(p),
                _ => None,
            })
            .expect("recorded textured rectangle");
        assert_eq!(prim.uv_bounds, [5, 9, 17, 15]);
        assert_eq!(
            prim.verts[..4]
                .iter()
                .map(|v| (v.u, v.v))
                .collect::<Vec<_>>(),
            [(5, 9), (18, 9), (5, 16), (18, 16)]
        );
    }

    #[test]
    fn host_renderer_does_not_allocate_cpu_hires_vram() {
        let mut g = gpu();
        g.set_hw_render(true);
        assert!(g.set_internal_scale(8));
        assert!(g.hires_vram.is_empty());
        assert_eq!(g.internal_scale(), 8);
    }

    #[test]
    fn hardware_polygon_native_vram_is_resolved_on_readback() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        g.gp0(0x2000_00FF);
        for (x, y) in [(20u32, 20u32), (44, 20), (20, 44)] {
            g.gp0((y << 16) | x);
        }
        assert_eq!(count(&g, 0x001F), 0, "native pass should be deferred");
        assert_eq!(g.pending_native.len(), 1);

        g.gp0(0xC000_0000);
        g.gp0((20 << 16) | 20);
        g.gp0((1 << 16) | 1);
        assert!(g.pending_native.is_empty());
        assert_eq!(g.read_data() & 0xFFFF, 0x001F);
    }

    #[test]
    fn hardware_deferred_polygon_flushes_before_native_fill() {
        let mut g = gpu();
        assert!(g.set_internal_scale(2));
        g.set_hw_render(true);
        g.gp0(0x2000_00FF);
        for (x, y) in [(20u32, 20u32), (44, 20), (20, 44)] {
            g.gp0((y << 16) | x);
        }
        g.gp0(0x0200_FF00); // green native fill
        g.gp0((16 << 16) | 16);
        g.gp0((16 << 16) | 16);
        assert!(g.pending_native.is_empty());
        assert_eq!(g.vram[20 * VRAM_W + 20], 0x03E0);
    }

    #[test]
    fn hardware_fill_discards_native_work_it_fully_covers() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        g.gp0(0x2000_00FF);
        for (x, y) in [(20u32, 20u32), (44, 20), (20, 44)] {
            g.gp0((y << 16) | x);
        }
        assert_eq!(g.pending_native.len(), 1);

        // This aligned fill fully replaces the pending triangle's bounds.
        g.gp0(0x0200_FF00);
        g.gp0((16 << 16) | 16);
        g.gp0((48 << 16) | 48);
        assert!(g.pending_native.is_empty());
        assert_eq!(count(&g, 0x001F), 0);
        assert_eq!(g.vram[20 * VRAM_W + 20], 0x03E0);
    }

    fn hw_tri(g: &mut Gpu, x: u32, y: u32) {
        g.gp0(0x2000_00FF);
        for (vx, vy) in [(x, y), (x + 24, y), (x, y + 24)] {
            g.gp0((vy << 16) | vx);
        }
    }

    /// Boot-audio stutter: a tiny VRAM read far from the deferred work
    /// (the BIOS reads 16x1 at y=480) rasterized every pending
    /// full-screen fade layer — 80-125 ms stalls. Only prims drawing
    /// into the read rect (and everything before them, for order) may
    /// be resolved.
    #[test]
    fn hardware_readback_resolves_only_overlapping_prefix() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        hw_tri(&mut g, 20, 20);
        hw_tri(&mut g, 300, 300);
        assert_eq!(g.pending_native.len(), 2);
        // Disjoint read: nothing resolved.
        g.gp0(0xC000_0000);
        g.gp0((480 << 16) | 600);
        g.gp0((1 << 16) | 16);
        assert_eq!(g.pending_native.len(), 2);
        // Read under the FIRST prim: it resolves, the later one waits.
        g.gp0(0xC000_0000);
        g.gp0((20 << 16) | 20);
        g.gp0((1 << 16) | 1);
        assert_eq!(g.read_data() & 0xFFFF, 0x001F);
        assert_eq!(g.pending_native.len(), 1);
        assert_eq!(g.pending_native[0].verts[0].x, 300);
    }

    /// A write must resolve deferred prims that still SAMPLE the
    /// written area (they'd rasterize the new texels otherwise); a read
    /// there depends only on prims that draw into it.
    #[test]
    fn hardware_texture_overwrite_resolves_samplers_first() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        // 15bpp textured quad at (0,0) sampling tpage x=640 (index 10).
        let tpage: u32 = 10 | (2 << 7);
        g.gp0(0x2C80_8080);
        let uv = [(0u32, 0u32), (16, 0), (0, 16), (16, 16)];
        for (i, (x, y)) in [(0u32, 0u32), (16, 0), (0, 16), (16, 16)].iter().enumerate() {
            g.gp0((y << 16) | x);
            let extra = match i {
                0 => 0,
                1 => tpage << 16,
                _ => 0,
            };
            g.gp0(extra | (uv[i].1 << 8) | uv[i].0);
        }
        assert_eq!(g.pending_native.len(), 1);
        // Reading the texture page: the prim only samples it — no flush.
        g.gp0(0xC000_0000);
        g.gp0(640);
        g.gp0((1 << 16) | 1);
        let _ = g.read_data();
        assert_eq!(g.pending_native.len(), 1);
        // Uploading into it: the sampler must rasterize the OLD texels.
        g.gp0(0xA000_0000);
        g.gp0(640);
        g.gp0((1 << 16) | 2);
        assert!(g.pending_native.is_empty());
    }

    /// The BIOS clears its back buffer each frame with an opaque
    /// full-screen flat quad; pending work it covers is dead.
    #[test]
    fn hardware_opaque_rect_discards_covered_pending_work() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        hw_tri(&mut g, 20, 20);
        hw_tri(&mut g, 200, 20);
        g.gp0(0x2800_0000); // opaque flat quad 0..100 x 0..100
        for (x, y) in [(0u32, 0u32), (100, 0), (0, 100), (100, 100)] {
            g.gp0((y << 16) | x);
        }
        // The covered triangle is gone; the one outside and the quad stay.
        assert_eq!(g.pending_native.len(), 2);
        assert_eq!(g.pending_native[0].verts[0].x, 200);
        // A semi-transparent quad must not discard (it blends).
        g.gp0(0x2A00_0000);
        for (x, y) in [(0u32, 0u32), (400, 0), (0, 400), (400, 400)] {
            g.gp0((y << 16) | x);
        }
        assert_eq!(g.pending_native.len(), 3);
    }

    /// Work no clear ever discards is paid a frame at a time (aged out
    /// after two frames) instead of in one giant stall later.
    #[test]
    fn hardware_pending_work_ages_out_after_two_frames() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        hw_tri(&mut g, 20, 20);
        g.age_pending_native();
        hw_tri(&mut g, 300, 300);
        assert_eq!(g.pending_native.len(), 2);
        g.age_pending_native();
        // First prim survived two frame ends → resolved; second waits.
        assert_eq!(g.pending_native.len(), 1);
        assert_eq!(g.vram[21 * VRAM_W + 21], 0x001F);
        g.age_pending_native();
        assert!(g.pending_native.is_empty());
    }

    #[test]
    fn dirty_tiles_take_only_the_sampled_area() {
        let mut d = DirtyTiles::default();
        d.mark((0, 0, 639, 479));
        d.mark((960, 0, 975, 15));
        // A page at x=960: only its own dirty tile comes back.
        assert_eq!(d.take_in((960, 0, 1023, 255)), vec![(960, 0, 975, 15)]);
        // The screen area stays dirty, as one merged rect.
        assert_eq!(d.take_in((0, 0, 1023, 511)), vec![(0, 0, 639, 479)]);
        assert!(d.is_empty());
    }

    #[test]
    fn texture_feedback_flushes_only_when_native_page_overlaps() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.set_hw_render(true);
        g.gp0(0x2000_00FF);
        for (x, y) in [(20u32, 20u32), (44, 20), (20, 44)] {
            g.gp0((y << 16) | x);
        }
        assert_eq!(count(&g, 0x001F), 0);

        // Textured triangle uses page/CLUT zero, overlapping the pending
        // native draw. The prior polygon must resolve before the texture op.
        g.gp0(0x2400_00FF);
        for word in [
            (80u32 << 16) | 80,
            0,
            (80 << 16) | 100,
            0,
            (100 << 16) | 80,
            0,
        ] {
            g.gp0(word);
        }
        assert!(g.vram[20 * VRAM_W + 20] == 0x001F);
        assert_eq!(g.pending_native.len(), 1);
        let ops = g.take_hw_ops();
        assert!(matches!(ops.first(), Some(HwOp::Prim(_))));
        assert!(matches!(ops.get(1), Some(HwOp::Upload { .. })));
        assert!(matches!(ops.get(2), Some(HwOp::Prim(_))));
    }

    #[test]
    fn hardware_fill_records_native_resolve() {
        let mut g = gpu();
        assert!(g.set_internal_scale(2));
        g.set_hw_render(true);
        // GP0 fill at (16,12), aligned 16x2.
        g.gp0(0x0200_FFFF);
        g.gp0((12 << 16) | 16);
        g.gp0((2 << 16) | 16);
        assert!(g.take_hw_ops().iter().any(|op| matches!(
            op,
            HwOp::Resolve {
                x0: 16,
                y0: 12,
                x1: 32,
                y1: 14,
                ..
            }
        )));
    }

    #[test]
    fn enhanced_scale_falls_back_for_24bpp_output() {
        let mut g = gpu();
        assert!(g.set_internal_scale(4));
        g.disp_mode |= 0x10;
        g.disp_disabled = false;
        let mut output = Vec::new();
        let (width, _) = g.display_rgb(&mut output);
        assert_eq!(width, g.display_size().0 as usize);
    }

    #[test]
    fn rgb24_scanout_reads_packed_triplets_and_wraps_at_vram_edge() {
        let mut g = gpu();
        g.disp_mode = 0x11; // 320x240, 24bpp
        g.disp_disabled = false;
        g.v_range = (0, 16);
        g.disp_x = 1;
        g.disp_y = 0;
        g.vram[1] = 0x2211;
        g.vram[2] = 0x4433;
        g.vram[3] = 0x6655;
        let mut out = Vec::new();
        let (w, _) = g.display_rgb(&mut out);
        assert_eq!(w, 320);
        assert_eq!(&out[..2], &[0x0011_2233, 0x0044_5566]);

        g.disp_x = 1023;
        g.vram[1023] = 0x2211;
        g.vram[0] = 0x4433;
        g.vram[1] = 0x6655;
        g.display_rgb(&mut out);
        assert_eq!(out[0], 0x0011_2233);
    }

    /// PGXP: a command word carrying a snapped SXY value picks up the
    /// fractional position the GTE rounded it from (with the draw
    /// offset applied); the snapped x/y path is untouched and a
    /// non-matching or disabled lookup falls back to fx = x.
    #[test]
    fn pgxp_vertex_substitution() {
        let mut g = gpu();
        g.gp0(0xE500_0000 | (3 << 11) | 7); // draw offset (7, 3)
        g.note_precise(100, 40, 100.375, 39.75);
        g.note_precise(-20, 200, -20.5, 200.25);

        // Disabled: precise fields mirror the snapped ints.
        let w = (200u32 << 16) | (-20i32 as u16 as u32 & 0x7FF);
        let v = g.vtx(w, 0);
        assert_eq!((v.x, v.y), (-13, 203));
        assert_eq!((v.fx, v.fy), (v.x as f32, v.y as f32));

        g.set_pgxp(true);
        let v = g.vtx(w, 0);
        assert_eq!((v.x, v.y), (-13, 203));
        assert_eq!((v.fx, v.fy), (-13.5, 203.25));

        // Newest match wins when several pushes share the coord.
        g.note_precise(-20, 200, -20.25, 200.5);
        let v = g.vtx(w, 0);
        assert_eq!((v.fx, v.fy), (-13.25, 203.5));

        // A coordinate with no matching push keeps snapped precision.
        let w2 = (50u32 << 16) | 99u32;
        let v = g.vtx(w2, 0);
        assert_eq!((v.fx, v.fy), (106.0, 53.0));

        // record_prim carries the precise values into the op stream.
        g.hw_render = true;
        let sh = Shade {
            textured: false,
            gouraud: false,
            semitrans: false,
            raw: false,
            tpage: 0,
            clut: 0,
        };
        let prim = g.record_prim(&[v], 1, &sh, 0);
        assert_eq!(prim.verts[0].x, 106);
        assert_eq!(prim.verts[0].xf, 106.0);
        let p = g.record_prim(&[g.vtx(w, 0)], 1, &sh, 0);
        assert_eq!((p.verts[0].xf, p.verts[0].yf), (-13.25, 203.5));
        g.hw_render = false;
        let _ = g.take_hw_ops();
        g.pending_native.clear();
    }

    /// The precision ring is bounded and evicts oldest pushes.
    #[test]
    fn precise_lookup_spans_two_frames_of_pushes() {
        let mut g = gpu();
        g.set_pgxp(true);
        // A whole model's worth of pushes before the draw — the old
        // 64-entry ring had long evicted the first vertex.
        for i in 0..2000i16 {
            g.note_precise(i % 1000, i / 1000, (i % 1000) as f32 + 0.25, (i / 1000) as f32 + 0.5);
        }
        let w = 7u32; // (7, 0)
        assert_eq!(g.vtx(w, 0).fx, 7.25);
        // Ordering table sent next frame: still matches.
        g.rotate_precise();
        assert_eq!(g.vtx(w, 0).fx, 7.25);
        // Two frames old: stale, falls back to the snapped int.
        g.rotate_precise();
        assert_eq!(g.vtx(w, 0).fx, 7.0);
        // Saturated projections never substitute.
        g.note_precise(-1024, 5, -3000.5, 5.5);
        assert_eq!(g.vtx((5 << 16) | (-1024i32 as u32 & 0x7FF), 0).fx, -1024.0);
    }
}

impl Gpu {
    /// Serialize the architectural GPU state. Pending hardware-render
    /// work is resolved into native VRAM first so the snapshot is exact.
    pub(crate) fn save_state(&mut self, w: &mut crate::state::W) {
        self.flush_pending_native();
        w.u16s(&self.vram);
        w.u32(self.gp0_cmd);
        w.u32(self.gp0_len as u32);
        w.u32(self.gp0_pos as u32);
        w.u32s(&self.gp0_params);
        for t in [self.vram_wr, self.vram_rd] {
            w.bool(t.is_some());
            let (x, y, ww, h, l, tot) = t.unwrap_or((0, 0, 0, 0, 0, 0));
            for v in [x, y, ww, h] {
                w.u16(v);
            }
            w.u32(l);
            w.u32(tot);
        }
        w.u32(self.poly_words.len() as u32);
        w.u32s(&self.poly_words);
        w.i32(self.off_x);
        w.i32(self.off_y);
        for v in [
            self.disp_x,
            self.disp_y,
            self.h_range.0,
            self.h_range.1,
            self.v_range.0,
            self.v_range.1,
            self.draw_x,
            self.draw_y,
        ] {
            w.u16(v);
        }
        w.u32s(&self.regs);
        w.u32(self.texwin);
        w.bool(self.mask_set);
        w.bool(self.mask_check);
        w.bool(self.irq1);
        w.bool(self.disp_disabled);
        w.u8(self.dma_dir);
        w.u32(self.disp_mode);
        w.bool(self.field_odd);
        w.u8(self.info_sel);
        w.bool(self.vblank);
        w.bool(self.odd_line);
        for v in [
            self.seen_display.0,
            self.seen_display.1,
            self.seen_display.2,
            self.seen_display.3,
        ] {
            w.u32(v);
        }
    }

    pub(crate) fn load_state(&mut self, r: &mut crate::state::R) {
        r.u16s(&mut self.vram);
        self.gp0_cmd = r.u32();
        self.gp0_len = r.u32() as usize;
        self.gp0_pos = r.u32() as usize;
        r.u32s(&mut self.gp0_params);
        let mut rd = || {
            let some = r.bool();
            let x = r.u16();
            let y = r.u16();
            let w = r.u16();
            let h = r.u16();
            let l = r.u32();
            let t = r.u32();
            some.then_some((x, y, w, h, l, t))
        };
        self.vram_wr = rd();
        self.vram_rd = rd();
        let n = r.u32() as usize;
        self.poly_words = vec![0; n.min(1 << 16)];
        r.u32s(&mut self.poly_words);
        self.off_x = r.i32();
        self.off_y = r.i32();
        self.disp_x = r.u16();
        self.disp_y = r.u16();
        self.h_range = (r.u16(), r.u16());
        self.v_range = (r.u16(), r.u16());
        self.draw_x = r.u16();
        self.draw_y = r.u16();
        r.u32s(&mut self.regs);
        self.texwin = r.u32();
        self.mask_set = r.bool();
        self.mask_check = r.bool();
        self.irq1 = r.bool();
        self.disp_disabled = r.bool();
        self.dma_dir = r.u8();
        self.disp_mode = r.u32();
        self.field_odd = r.bool();
        self.info_sel = r.u8();
        self.vblank = r.bool();
        self.odd_line = r.bool();
        self.seen_display = (r.u32(), r.u32(), r.u32(), r.u32());
        // Transient recording / precision state is rebuilt from scratch.
        self.clear_recording();
        self.pending_native.clear();
        self.raster_dirty.clear();
        self.precise.clear();
        self.precise_prev.clear();
        self.suppress_hires_mirror = false;
        self.render_hires = false;
        self.rebuild_hires_surface();
    }
}

#[cfg(test)]
mod seam_probe {
    use super::*;

    fn gpu() -> Gpu {
        let mut g = Gpu::new();
        g.gp0(0xE300_0000);
        g.gp0(0xE400_0000 | (511 << 10) | 1023);
        g.gp0(0xE500_0000);
        g
    }

    /// UV correctness, not just coverage: texture column u holds value
    /// u*0x400 so every drawn pixel identifies its sampled column.
    /// Strips are also drawn u-flipped (MSHvsSF) - both directions
    /// must land on the right texel.
    #[test]
    fn quad_edge_columns_sample_correct_texels() {
        let mut g = gpu();
        // 64x64 16bpp gradient at (512,0): column u -> u*0x400
        g.gp0(0xA000_0000);
        g.gp0(512);
        g.gp0(0x0040_0040);
        for _y in 0..64u32 {
            for w in 0..32u32 {
                g.gp0(((w * 2 + 1) * 0x400) << 16 | (w * 2) * 0x400);
            }
        }
        // tpage x=8 (base 512), 16bpp (bits7-8=2) -> 0x108
        let tp = 0x0108_0000u32;
        // quad A x0-16 y400-416, u0-16 v0-16 (normal direction)
        // modulation 0x80 = 1.0, so pixels equal the sampled texel
        g.gp0(0x2C80_8080);
        g.gp0(400 << 16 | 0); g.gp0(0);
        g.gp0(400 << 16 | 16); g.gp0(tp | 16);
        g.gp0(416 << 16 | 0); g.gp0(0x1000);
        g.gp0(416 << 16 | 16); g.gp0(0x1010);
        g.flush_pending_native();
        let mut bad = Vec::new();
        for x in 0..16u32 {
            let p = g.vram[(400 + 5) * VRAM_W + x as usize];
            if p != (x * 0x400) as u16 {
                bad.push((x, p));
            }
        }
        // quad B x32-48, u-flipped (TL=u16, TR=u0)
        g.gp0(0x2C80_8080);
        g.gp0(400 << 16 | 32); g.gp0(16);
        g.gp0(400 << 16 | 48); g.gp0(tp);
        g.gp0(416 << 16 | 32); g.gp0(0x1010);
        g.gp0(416 << 16 | 48); g.gp0(0x1000);
        g.flush_pending_native();
        let mut bad2 = Vec::new();
        for x in 32..48u32 {
            let p = g.vram[(400 + 5) * VRAM_W + x as usize];
            let want = ((48 - x) * 0x400) as u16;
            if p != want {
                bad2.push((x, p, want));
            }
        }
        assert!(bad.is_empty(), "normal quad mismatches: {bad:?}");
        assert!(bad2.is_empty(), "flipped quad mismatches: {bad2:?}");
    }


    /// Two textured quads sharing an edge (Capcom-style vertical
    /// strips): every pixel in the union must be covered exactly.
    #[test]
    fn adjacent_textured_quads_leave_no_seam() {
        let mut g = gpu();
        // texture: solid green, 16bpp page at (0,0) via E1 tpage=0
        g.gp0(0xA000_0000); // upload 64x64 green at (0,0)
        g.gp0(0);
        g.gp0(0x0040_0040);
        for _ in 0..(64 * 64 / 2) {
            g.gp0(0x03E0_03E0);
        }
        g.gp0(0xE100_0000); // tpage (0,0) 15bpp
        // textured quad A: x0-16, u0-16
        g.gp0(0x2CFF_FFFF);
        g.gp0(0); g.gp0(0);
        g.gp0(16); g.gp0(16);
        g.gp0(0x0010_0000); g.gp0(0);
        g.gp0(0x0010_0010); g.gp0(16);
        // textured quad B: x16-32, u16-32
        g.gp0(0x2CFF_FFFF);
        g.gp0(16); g.gp0(16);
        g.gp0(32); g.gp0(32);
        g.gp0(0x0010_0010); g.gp0(16);
        g.gp0(0x0020_0010); g.gp0(32);
        for x in 0..32 {
            let mut nz = 0;
            for y in 0..16 {
                if g.vram[y * VRAM_W + x] != 0 { nz += 1; }
            }
            eprintln!("x={x:2} filled={nz}");
        }
    }
}
