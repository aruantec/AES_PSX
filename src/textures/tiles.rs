//! Optional offline tile library. The source key is computed after CLUT
//! expansion, so palette swaps and animation can safely share a page.
//! Layout: magic, little endian record count, ordered 128-bit keys, then
//! 32x32 RGBA blocks. Only the index stays resident on the pack worker.
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};
pub const MAGIC: &[u8; 8] = b"PSXTILE1";
pub const FILE_NAME: &str = "tiles-2x.psxt";
pub const BLOCK: usize = 32 * 32 * 4;
pub type Key = [u8; 16];

pub fn key(pixels: &[u8], stride: usize) -> Key {
    let mut hash = Sha256::new();
    for y in 0..16 {
        hash.update(&pixels[y * stride..y * stride + 64]);
    }
    hash.finalize()[..16].try_into().unwrap()
}

// Sample towards each quadrant. Bias the diagonal toward the closer
// opposite pair on edges and keep the original coverage mask exactly.
pub fn expand(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0; w * h * 16];
    for y in 0..h {
        for x in 0..w {
            let c = (y * w + x) * 4;
            if src[c + 3] == 0 {
                continue;
            }
            let neighbors = [x.saturating_sub(1), (x + 1).min(w - 1)];
            let rows = [y.saturating_sub(1), (y + 1).min(h - 1)];
            for (dy, ny) in rows.into_iter().enumerate() {
                for (dx, nx) in neighbors.into_iter().enumerate() {
                    let dst = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                    let sample = |i: usize| if src[i + 3] == 0 { c } else { i };
                    let a = sample((y * w + nx) * 4);
                    let b = sample((ny * w + x) * 4);
                    let d = sample((ny * w + nx) * 4);
                    let dist = |i: usize, j: usize| {
                        (0..3)
                            .map(|k| src[i + k].abs_diff(src[j + k]) as i32)
                            .sum::<i32>()
                    };
                    let contrast = dist(c, d) - dist(a, b);
                    let weight = (6 + contrast / 36).clamp(2, 10);
                    for k in 0..3 {
                        let v = |p: usize| src[p + k] as i32;
                        out[dst + k] =
                            (((30 - 2 * weight) * v(c) + weight * (v(a) + v(b)) + 2 * v(d) + 16)
                                / 32) as u8;
                    }
                    out[dst + 3] = src[c + 3];
                }
            }
        }
    }
    out
}

pub struct Library {
    file: File,
    start: u64,
    index: HashMap<Key, u32>,
}
impl Library {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut b = [0; 12];
        file.read_exact(&mut b)?;
        let count = u32::from_le_bytes(b[8..].try_into().unwrap());
        if &b[..8] != MAGIC
            || count == 0
            || count > 2_000_000
            || file.metadata()?.len() != 12 + (16 + BLOCK as u64) * count as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid PSX tile library",
            ));
        }
        let mut keys = vec![0; 16 * count as usize];
        file.read_exact(&mut keys)?;
        let index = keys
            .chunks_exact(16)
            .enumerate()
            .map(|(i, k)| (k.try_into().unwrap(), i as u32))
            .collect();
        Ok(Self {
            file,
            start: 12 + keys.len() as u64,
            index,
        })
    }
    pub fn render(&mut self, src: &[u8]) -> io::Result<Option<Vec<u8>>> {
        // Palette fades generate a new page every frame. Leave unmatched
        // pages on the GPU scaler rather than caching a late CPU approximation.
        let mut result = None;
        let mut buf = [0; BLOCK];
        for y in 0..16 {
            for x in 0..16 {
                let at = y * 16 * 1024 + x * 64;
                let Some(&id) = self.index.get(&key(&src[at..], 1024)) else {
                    continue;
                };
                let out = result.get_or_insert_with(|| expand(src, 256, 256));
                self.file
                    .seek(SeekFrom::Start(self.start + id as u64 * BLOCK as u64))?;
                self.file.read_exact(&mut buf)?;
                for row in 0..32 {
                    let dst = (32 * y + row) * 2048 + x * 128;
                    out[dst..dst + 128].copy_from_slice(&buf[row * 128..row * 128 + 128]);
                }
            }
        }
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transient_pages_do_not_create_empty_replacements() {
        let path = std::env::temp_dir().join(format!("psxt-nohit-{}", std::process::id()));
        let mut buf = MAGIC.to_vec();
        buf.extend(1u32.to_le_bytes());
        buf.extend(key(&[7; 1024], 64));
        buf.extend([42; BLOCK]);
        std::fs::write(&path, buf).unwrap();
        let mut bank = Library::open(&path).unwrap();
        let mut pixels = vec![0; 256 * 256 * 4];
        assert!(bank.render(&pixels).unwrap().is_none());
        for y in 0..16 { pixels[y*1024..y*1024+64].fill(7); }
        let hd = bank.render(&pixels).unwrap().unwrap();
        assert_eq!(&hd[..128], &[42; 128]);
        assert_eq!(hd[128], 0);
        drop(bank);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn coverage_and_padding() {
        let mut src = vec![40u8; 16 * 16 * 4];
        src[3] = 0;
        let scaled = expand(&src, 16, 16);
        assert_eq!(&scaled[..8], &[0; 8]);
        assert_eq!(&scaled[8..16], &[40; 8]);
        let mut wider = vec![1u8; 16 * 128];
        for y in 0..16 {
            wider[y * 128..y * 128 + 64].copy_from_slice(&src[y * 64..y * 64 + 64]);
        }
        assert_eq!(key(&wider, 128), key(&src, 64));
        wider[0] = 2;
        assert_ne!(key(&wider, 128), key(&src, 64));
    }
}

