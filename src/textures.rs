//! Content-addressed texture pages for hardware renderers. Replay writes
//! before looking up each draw, never read the end-of-frame VRAM snapshot.
//! No pack state or replacement pixels enter emulated memory or savestates.
use crate::gpu::{HwOp, HwPrim, hw_flags};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, sync::Arc};

pub const SIDE: usize = 256;
mod pack;
pub(crate) use pack::dump;
mod tiles;
pub use pack::{Pack, PngCodec, Replacement, Update};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureId([u8; 16]);

impl std::fmt::Display for TextureId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("psx-")?;
        for b in self.0 { write!(f, "{b:02x}")?; }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Page {
    x: usize, y: usize, bits: usize,
}

impl Page {
    fn width(self) -> usize { SIDE * self.bits / 16 }
    fn overlaps(self, x: usize, y: usize, end_x: usize, end_y: usize) -> bool {
        y < self.y + SIDE && end_y > self.y &&
            ((x < self.x + self.width() && end_x > self.x) || x + 1024 < self.x + self.width())
    }
}

struct PackedPage {
    words: Vec<u16>,
    bits: usize,
    digest: [u8; 32],
}

/// A cheap snapshot, safe to decode on a background thread after a page
/// or palette has been reused by the game. Color zero alone is transparent.
#[derive(Clone)]
pub struct TexturePage {
    pub id: TextureId,
    pixels: Arc<PackedPage>,
    palette: Vec<u16>,
}

impl TexturePage {
    pub fn rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SIDE * SIDE * 4);
        let expand = |v: u16| { let n = (v & 31) as u8; (n << 3) | (n >> 2) };
        let bits = self.pixels.bits;
        for &word in &self.pixels.words {
            for shift in (0..16).step_by(bits) {
                let v = if bits == 16 { word } else {
                    self.palette[((word >> shift) & ((1 << bits) - 1)) as usize]
                };
                out.extend([expand(v), expand(v >> 5), expand(v >> 10), if v == 0 { 0 } else { 255 }]);
            }
        }
        out
    }

    /// The replacement is a whole atlas so adjacent triangles and sprites
    /// retain a common UV space, including flipped and windowed draws.
    pub fn replacement_scale(width: u32, height: u32) -> Option<u32> {
        (width == height && (256..=4096).contains(&width) && width % 256 == 0).then_some(width / 256)
    }
}

/// Per-renderer mirror of the PSX's native texture source, independent of
/// output resolution. Page addresses, CLUT addresses and blend flags do
/// not affect the ID. Re-uploading the same content yields the same file.
pub struct TexturePages {
    words: Vec<u16>,
    packed: HashMap<Page, Arc<PackedPage>>,
    decoded: HashMap<(Page, usize), TexturePage>,
}

impl TexturePages {
    pub fn new(seed: &[u16]) -> Self {
        assert!(matches!(seed.len(), 524288 | 1048576));
        Self { words: seed.to_vec(), packed: HashMap::new(), decoded: HashMap::new() }
    }

    pub fn write(&mut self, op: &HwOp) {
        let (x, y, end_x, end_y, data) = match op {
            HwOp::Resolve { x0,y0,x1,y1,data } | HwOp::Upload { x0,y0,x1,y1,data } =>
                (*x0 as usize,*y0 as usize,*x1 as usize,*y1 as usize,data),
            HwOp::Prim(_) => return,
        };
        if end_x > 1024 || end_y > self.words.len()/1024 || x >= end_x || y >= end_y
            || data.len() != (end_x-x)*(end_y-y) { return; }
        let mut changed = false;
        for (dy, src) in data.chunks_exact(end_x-x).enumerate() {
            let at = (y+dy)*1024+x;
            let row = &mut self.words[at..at+src.len()];
            if row != src {
                row.copy_from_slice(src);
                changed = true;
            }
        }
        if !changed { return; }
        self.packed.retain(|p,_| !p.overlaps(x,y,end_x,end_y));
        self.decoded.retain(|&(p,clut),_| {
            if p.overlaps(x,y,end_x,end_y) { return false; }
            if p.bits == 16 || !(y..end_y).contains(&(clut / 1024)) { return true; }
            let start = clut % 1024;
            let end = start + (1 << p.bits);
            !((x < end && end_x > start) || x + 1024 < end)
        });
    }

    pub fn lookup(&mut self, prim: &HwPrim) -> Option<&TexturePage> {
        if prim.flags & hw_flags::TEXTURED == 0 { return None; }
        let t = prim.tpage as usize;
        let mask = self.words.len()/1024 - 1;
        let p = Page {
            x: (t & 15)*64,
            y: (((t & 16)<<4) | ((t & 2048)>>2)) & mask,
            bits: match (t>>7)&3 { 0 => 4, 1 => 8, _ => 16 },
        };
        let clut = if p.bits == 16 { 0 } else {
            let c = prim.clut as usize;
            ((c >> 6) & mask)*1024 + (c & 63)*16
        };
        if self.decoded.len() >= 2048 { self.decoded.clear(); }
        Some(self.decoded.entry((p,clut)).or_insert_with(|| {
            let pixels = self.packed.entry(p).or_insert_with(|| {
                let mut words = Vec::with_capacity(p.width()*SIDE);
                let mut hash = Sha256::new();
                hash.update([p.bits as u8]);
                let mut row = [0u8; SIDE*2];
                for y in p.y..p.y+SIDE {
                    for x in 0..p.width() {
                        let w = self.words[y*1024+((p.x+x)&1023)];
                        words.push(w);
                        row[x*2..x*2+2].copy_from_slice(&w.to_le_bytes());
                    }
                    hash.update(&row[..2*p.width()]);
                }
                Arc::new(PackedPage { words, bits: p.bits, digest: hash.finalize().into() })
            });
            let mut hash = Sha256::new();
            hash.update(pixels.digest);
            let mut palette = Vec::new();
            if p.bits != 16 {
                for i in 0..(1 << p.bits) {
                    let v = self.words[(clut & !1023) + ((clut+i)&1023)];
                    hash.update(v.to_le_bytes());
                    palette.push(v);
                }
            }
            TexturePage { id: TextureId(hash.finalize()[..16].try_into().unwrap()),
                pixels: pixels.clone(), palette }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn write(x: u16, y: u16, word: u16) -> HwOp {
        HwOp::Upload { x0:x,y0:y,x1:x+1,y1:y+1,data:Arc::new(vec![word]) }
    }

    #[test]
    fn page_palette_and_texels_follow_draw_order() {
        for (mode, word) in [(0, 0x21), (1, 0x0201), (2, 31)] {
            let mut tracker = TexturePages::new(&vec![0; 1024*512]);
            let mut prim = HwPrim { flags: hw_flags::TEXTURED, tpage: mode << 7,
                clut: 300 << 6, ..Default::default() };
            tracker.write(&write(0,0,word));
            tracker.write(&write(1,300,31));
            tracker.write(&write(2,300,0x8000));
            let original = tracker.lookup(&prim).unwrap().clone();
            assert_eq!(&original.rgba()[..4], &[255,0,0,255]);
            if mode != 2 { assert_eq!(&original.rgba()[4..8], &[0,0,0,255]); }
            prim.tpage |= 3 << 5;
            tracker.write(&write(700,300,77));
            assert_eq!(tracker.lookup(&prim).unwrap().id,original.id);
            tracker.write(&if mode == 2 {write(0,0,0)} else {write(1,300,0)});
            let cleared = tracker.lookup(&prim).unwrap();
            assert_ne!(cleared.id, original.id);
            assert_eq!(&cleared.rgba()[..4], &[0;4]);
            assert_eq!(&original.rgba()[..4], &[255,0,0,255]);
        }
    }

    #[test]
    fn wrapped_texture_and_relocated_page_match() {
        let mut tracker = TexturePages::new(&vec![0;1024*512]);
        let mut p = HwPrim { flags: hw_flags::TEXTURED, tpage: 256+15, ..Default::default() };
        let first = tracker.lookup(&p).unwrap().id;
        tracker.write(&write(0,0,1));
        let next = tracker.lookup(&p).unwrap().id;
        assert_ne!(first, next);
        p.tpage = 256+16;
        tracker.write(&write(64,256,1));
        assert_eq!(tracker.lookup(&p).unwrap().id,next);
        assert_eq!(TexturePage::replacement_scale(4096,4096),Some(16));
        assert_eq!(TexturePage::replacement_scale(512,256),None);
    }
}
