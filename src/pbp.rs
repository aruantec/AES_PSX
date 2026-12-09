//! PS1 `EBOOT.PBP` images — the PSP/PS3 "PS1 classic" package.
//!
//! Layout (all little-endian):
//! - PBP header: `\0PBP`, version, then eight section offsets; the
//!   last one (at 0x24) is DATA.PSAR, which holds the disc.
//! - DATA.PSAR starts with `PSISOIMG0000` (one disc) or
//!   `PSTITLEIMG000000` (several; u32 offsets of each disc's
//!   `PSISOIMG0000` block, relative to the PSAR, at +0x200).
//! - Inside a `PSISOIMG0000` block: the game id at +0x400, the TOC at
//!   +0x800 as 10-byte Q-subchannel entries (control, tno, point,
//!   amsf, zero, pmsf — BCD; points A0/A1/A2 then one per track), the
//!   block index at +0x4000 (32-byte entries: u32 offset, u16 length,
//!   rest unused), and the block data from +0x100000.
//! - Every block holds 16 raw 2352-byte sectors (0x9300 bytes),
//!   stored as is when its length is 0x9300, else raw deflate.
//!
//! PSN purchases encrypt the PSAR; those don't carry a readable
//! `PSISOIMG0000` block and are rejected.

use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::Path;

use crate::disc::{msf_to_lba, SECTOR_RAW};

const BLOCK_SECTORS: u32 = 16;
const BLOCK_BYTES: usize = BLOCK_SECTORS as usize * SECTOR_RAW;
const INDEX_OFF: u64 = 0x4000;
const DATA_OFF: u64 = 0x10_0000;
const ISO_MAGIC: &[u8; 12] = b"PSISOIMG0000";
const TITLE_MAGIC: &[u8; 16] = b"PSTITLEIMG000000";

fn bad(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg.to_string())
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn bcd(v: u8) -> u32 {
    (v >> 4) as u32 * 10 + (v & 0x0F) as u32
}

/// One TOC track: start LBA and whether it is CD audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TocTrack {
    pub lba: u32,
    pub audio: bool,
}

/// Parse the TOC block: the track list plus the lead-out LBA (the
/// disc's real length — the last block is padded to 16 sectors).
pub fn parse_toc(toc: &[u8]) -> (Vec<TocTrack>, Option<u32>) {
    let mut tracks = Vec::new();
    let mut leadout = None;
    for e in toc.chunks_exact(10) {
        if e[0] == 0 && e[2] == 0 {
            break;
        }
        let lba = msf_to_lba(bcd(e[7]), bcd(e[8]), bcd(e[9])).saturating_sub(150);
        match e[2] {
            0xA2 => leadout = Some(lba),
            0xA0 | 0xA1 => {}
            p if (1..=0x99).contains(&p) => tracks.push(TocTrack {
                lba,
                audio: e[0] & 0x40 == 0,
            }),
            _ => {}
        }
    }
    tracks.sort_by_key(|t| t.lba);
    (tracks, leadout)
}

/// An opened PBP disc image.
pub struct Pbp {
    file: File,
    /// Absolute file offset of this disc's `PSISOIMG0000` block.
    base: u64,
    /// (offset from base+DATA_OFF, stored length) per block.
    blocks: Vec<(u32, u16)>,
    pub tracks: Vec<TocTrack>,
    pub sectors: u32,
    /// Game id from the image header, e.g. `SLES_01184`.
    pub game_id: String,
    /// Last decoded block — reads are mostly sequential.
    cache: Option<(u32, Vec<u8>)>,
}

/// Offsets of every disc image in the PBP (one for single-disc sets).
fn disc_offsets(f: &mut File) -> Result<Vec<u64>> {
    let mut hdr = [0u8; 0x28];
    f.seek(SeekFrom::Start(0))?;
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"\0PBP" {
        return Err(bad("not a PBP file"));
    }
    let psar = u32_at(&hdr, 0x24) as u64;
    let mut head = [0u8; 0x200 + 4 * 5];
    f.seek(SeekFrom::Start(psar))?;
    f.read_exact(&mut head)?;
    if &head[0..12] == ISO_MAGIC {
        return Ok(vec![psar]);
    }
    if &head[0..16] == TITLE_MAGIC {
        let mut out = Vec::new();
        for i in 0..5 {
            let o = u32_at(&head, 0x200 + i * 4) as u64;
            if o == 0 {
                break;
            }
            out.push(psar + o);
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    Err(bad(
        "PBP holds no readable PS1 disc image (encrypted PSN package?)",
    ))
}

impl Pbp {
    /// Number of discs packed in the PBP.
    pub fn disc_count(path: &Path) -> Result<usize> {
        Ok(disc_offsets(&mut File::open(path)?)?.len())
    }

    /// Open disc `disc` (0-based) of a PBP.
    pub fn open(path: &Path, disc: usize) -> Result<Self> {
        let mut file = File::open(path)?;
        let base = *disc_offsets(&mut file)?
            .get(disc)
            .ok_or_else(|| bad("PBP has no such disc"))?;
        let mut head = vec![0u8; INDEX_OFF as usize];
        file.seek(SeekFrom::Start(base))?;
        file.read_exact(&mut head)?;
        if &head[0..12] != ISO_MAGIC {
            return Err(bad("PBP disc block is not a PS1 image"));
        }
        let game_id = head[0x400..0x410]
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as char)
            .collect::<String>()
            .trim_start_matches('_')
            .to_string();
        let (tracks, leadout) = parse_toc(&head[0x800..0xC00]);

        let mut index = vec![0u8; (DATA_OFF - INDEX_OFF) as usize];
        file.seek(SeekFrom::Start(base + INDEX_OFF))?;
        file.read_exact(&mut index)?;
        let blocks: Vec<(u32, u16)> = index
            .chunks_exact(32)
            .map(|e| (u32_at(e, 0), u16::from_le_bytes([e[4], e[5]])))
            .take_while(|&(_, len)| len != 0)
            .collect();
        if blocks.is_empty() {
            return Err(bad("PBP disc image has no blocks"));
        }
        let stored = blocks.len() as u32 * BLOCK_SECTORS;
        let sectors = leadout.filter(|&l| l > 0 && l <= stored).unwrap_or(stored);
        let tracks = if tracks.is_empty() {
            vec![TocTrack { lba: 0, audio: false }]
        } else {
            tracks
        };
        Ok(Self {
            file,
            base,
            blocks,
            tracks,
            sectors,
            game_id,
            cache: None,
        })
    }

    fn block(&mut self, n: u32) -> Option<&[u8]> {
        if self.cache.as_ref().map(|c| c.0) != Some(n) {
            let (off, len) = *self.blocks.get(n as usize)?;
            let mut raw = vec![0u8; len as usize];
            self.file
                .seek(SeekFrom::Start(self.base + DATA_OFF + off as u64))
                .ok()?;
            self.file.read_exact(&mut raw).ok()?;
            let data = if len as usize == BLOCK_BYTES {
                raw
            } else {
                let mut d = miniz_oxide::inflate::decompress_to_vec(&raw).ok()?;
                // A short final block still decodes; pad to 16 sectors.
                d.resize(BLOCK_BYTES, 0);
                d
            };
            self.cache = Some((n, data));
        }
        self.cache.as_ref().map(|c| c.1.as_slice())
    }

    /// Raw 2352-byte sector by disc LBA.
    pub fn read_sector(&mut self, lba: u32) -> Option<[u8; SECTOR_RAW]> {
        if lba >= self.sectors {
            return None;
        }
        let blk = self.block(lba / BLOCK_SECTORS)?;
        let o = (lba % BLOCK_SECTORS) as usize * SECTOR_RAW;
        let mut out = [0u8; SECTOR_RAW];
        out.copy_from_slice(&blk[o..o + SECTOR_RAW]);
        Some(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A raw sector whose payload encodes its LBA, so reads can be
    /// checked for landing on the right sector.
    pub(crate) fn sector(lba: u32) -> Vec<u8> {
        let mut s = vec![0u8; SECTOR_RAW];
        s[1..11].fill(0xFF);
        s[24..28].copy_from_slice(&lba.to_le_bytes());
        s[SECTOR_RAW - 1] = (lba * 7) as u8;
        s
    }

    fn toc_entry(ctrl: u8, point: u8, p: [u8; 3]) -> [u8; 10] {
        [ctrl, 0, point, 0, 0, 0, 0, p[0], p[1], p[2]]
    }

    /// Build a PBP holding `sectors` sectors: one data track plus an
    /// audio track at LBA 20; odd blocks deflated, even blocks stored.
    pub(crate) fn build(sectors: u32, title: bool) -> Vec<u8> {
        let mut iso = vec![0u8; DATA_OFF as usize];
        iso[0..12].copy_from_slice(ISO_MAGIC);
        iso[0x400..0x40B].copy_from_slice(b"_SLUS_01234");
        let mut toc = Vec::new();
        toc.extend(toc_entry(0x41, 0xA0, [1, 0x20, 0]));
        toc.extend(toc_entry(0x01, 0xA1, [2, 0, 0]));
        // lead-out at `sectors` + 150 → MSF in BCD.
        let lo = sectors + 150;
        let b = |v: u32| (((v / 10) << 4) | (v % 10)) as u8;
        toc.extend(toc_entry(0x41, 0xA2, [b(lo / 4500), b(lo / 75 % 60), b(lo % 75)]));
        toc.extend(toc_entry(0x41, 0x01, [0, 2, 0]));
        toc.extend(toc_entry(0x01, 0x02, [0, 2, 0x20])); // 150 + 20
        iso[0x800..0x800 + toc.len()].copy_from_slice(&toc);
        let nblocks = sectors.div_ceil(BLOCK_SECTORS);
        let mut data = Vec::new();
        for n in 0..nblocks {
            let mut blk = Vec::with_capacity(BLOCK_BYTES);
            for i in 0..BLOCK_SECTORS {
                blk.extend(sector(n * BLOCK_SECTORS + i));
            }
            let stored = if n % 2 == 1 {
                miniz_oxide::deflate::compress_to_vec(&blk, 6)
            } else {
                blk
            };
            let e = INDEX_OFF as usize + n as usize * 32;
            iso[e..e + 4].copy_from_slice(&(data.len() as u32).to_le_bytes());
            iso[e + 4..e + 6].copy_from_slice(&(stored.len() as u16).to_le_bytes());
            data.extend(stored);
        }
        iso.extend(data);

        let psar = 0x100usize;
        let mut f = vec![0u8; psar];
        f[0..4].copy_from_slice(b"\0PBP");
        f[0x24..0x28].copy_from_slice(&(psar as u32).to_le_bytes());
        if title {
            let mut t = vec![0u8; 0x400];
            t[0..16].copy_from_slice(TITLE_MAGIC);
            t[0x200..0x204].copy_from_slice(&0x400u32.to_le_bytes());
            f.extend(t);
        }
        f.extend(iso);
        f
    }

    fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("aruanpsx_{}_{name}.pbp", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn reads_stored_and_deflated_blocks() {
        for title in [false, true] {
            let p = write_tmp(if title { "multi" } else { "single" }, &build(40, title));
            assert_eq!(Pbp::disc_count(&p).unwrap(), 1);
            let mut img = Pbp::open(&p, 0).unwrap();
            assert_eq!(img.game_id, "SLUS_01234");
            assert_eq!(img.sectors, 40, "lead-out trims the padded last block");
            assert_eq!(
                img.tracks,
                vec![
                    TocTrack { lba: 0, audio: false },
                    TocTrack { lba: 20, audio: true }
                ]
            );
            // Out of order on purpose: stored → deflated → stored.
            for lba in [0, 17, 3, 39, 16, 31] {
                assert_eq!(img.read_sector(lba).unwrap().to_vec(), sector(lba), "lba {lba}");
            }
            assert!(img.read_sector(40).is_none());
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn rejects_non_ps1_packages() {
        let mut f = build(16, false);
        f[0x100..0x10C].copy_from_slice(b"NPUMDIMG0000"); // PSP game
        let p = write_tmp("psp", &f);
        assert!(Pbp::open(&p, 0).is_err());
        let _ = std::fs::remove_file(p);
    }
}
