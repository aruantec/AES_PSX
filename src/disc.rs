//! CD image layer — cue+bin, raw 2352 or 2048-byte data tracks,
//! CloneCD images, and PS1 `EBOOT.PBP` packages (see `pbp`).
//!
//! Keeps file handles open and reads sectors lazily; hashing covers
//! the TOC plus a sampling of data sectors, which is cheap enough to
//! run on every load (part of the instant-boot cache key).
//!
//! Multi-file cues (one .bin per track) give INDEX times relative to
//! their own file. We resolve them into absolute disc LBAs by
//! accumulating each file's sector count: file N's sector 0 sits at
//! disc LBA = total sectors of files 0..N-1.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const SECTOR_RAW: usize = 2352;
pub const SECTOR_DATA: usize = 2048;

/// mm:ss:ff (75 fps) → sector index.
#[inline]
pub fn msf_to_lba(m: u32, s: u32, f: u32) -> u32 {
    m * 60 * 75 + s * 75 + f
}

#[derive(Clone, Debug)]
pub struct Track {
    /// Absolute disc LBA of the INDEX 01 position.
    pub index_lba: u32,
    /// Absolute disc LBA of the track's physical start — its INDEX 00
    /// (pregap) position, or `index_lba` when the cue declares none.
    /// This is the boundary that matters for "which track is the head
    /// in": a seek into the pregap is already inside the track, and
    /// CD-DA autopause must not trip until the NEXT track's start.
    pub index0_lba: u32,
    pub bin_path: PathBuf,
    /// Absolute disc LBA of this file's sector 0. Sector `lba` lives
    /// at file offset `(lba - file_lba_start) * sector_size`.
    pub file_lba_start: u32,
    /// 2352 = raw, 2048 = .iso-style data track.
    pub sector_size: usize,
    pub audio: bool,
}

pub struct Disc {
    pub tracks: Vec<Track>,
    /// One handle per distinct bin file.
    files: Vec<File>,
    /// `file_of[i]` indexes `files` for `tracks[i]`.
    file_of: Vec<usize>,
    /// Diagnostics: sectors read and cumulative time spent in file IO.
    pub sector_reads: u64,
    pub sector_io_ns: u64,
    /// Set for `.pbp` packages: sectors come from its block store
    /// instead of `files`.
    pbp: Option<crate::pbp::Pbp>,
}

impl Disc {
    /// Load a `.cue` (or bare `.bin` treated as one MODE2 track), or a
    /// CloneCD image (`.img`/`.ccd`, see `load_clonecd`).
    pub fn load(cue_path: &Path) -> std::io::Result<Self> {
        let ext = cue_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "img" || ext == "ccd" {
            return Self::load_clonecd(cue_path);
        }
        if ext == "pbp" {
            return Self::load_pbp(cue_path, 0);
        }
        if cue_path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("bin"))
            .unwrap_or(false)
        {
            let f = File::open(cue_path)?;
            return Ok(Self {
                tracks: vec![Track {
                    index_lba: 0,
                    index0_lba: 0,
                    bin_path: cue_path.to_path_buf(),
                    file_lba_start: 0,
                    sector_size: SECTOR_RAW,
                    audio: false,
                }],
                files: vec![f],
                file_of: vec![0],
                sector_reads: 0,
                sector_io_ns: 0,
                pbp: None,
            });
        }

        // Pass 1: collect raw records — INDEX values are file-relative.
        struct Raw {
            file: PathBuf,
            idx0_rel: u32,
            idx1_rel: u32,
            fmt: usize,
            audio: bool,
        }
        let text = std::fs::read_to_string(cue_path)?;
        let dir = cue_path.parent().unwrap_or(Path::new("."));
        let mut raw: Vec<Raw> = Vec::new();
        let mut cur_file: Option<PathBuf> = None;
        // in-progress track: (audio, fmt, index00-rel, index01-rel);
        // u32::MAX = that index hasn't been seen yet.
        let mut pending: Option<(bool, usize, u32, u32)> = None;

        macro_rules! finish {
            () => {
                if let (Some(bp), Some((au, fmt, idx0, idx1))) =
                    (cur_file.clone(), pending.take())
                {
                    if idx1 != u32::MAX {
                        raw.push(Raw {
                            file: bp,
                            idx0_rel: idx0,
                            idx1_rel: idx1,
                            fmt,
                            audio: au,
                        });
                    }
                }
            };
        }

        for line in text.lines() {
            let l = line.trim();
            let up = l.to_ascii_uppercase();
            if up.starts_with("FILE ") {
                finish!(); // a new FILE closes any track still open
                if let (Some(a), Some(b)) = (l.find('"').map(|i| i + 1), l.rfind('"')) {
                    cur_file = Some(dir.join(&l[a..b]));
                }
            } else if up.starts_with("TRACK ") {
                finish!();
                let audio = up.contains("AUDIO");
                let fmt = if up.contains("MODE1/2048") {
                    2048
                } else {
                    SECTOR_RAW
                };
                pending = Some((audio, fmt, u32::MAX, u32::MAX));
            } else if up.starts_with("INDEX 00") || up.starts_with("INDEX 01") {
                let is_01 = up.starts_with("INDEX 01");
                if let (Some(msf), Some((_, _, i0, i1))) = (l.rsplit(' ').next(), pending.as_mut())
                {
                    if let Some(v) = parse_msf(msf) {
                        *(if is_01 { i1 } else { i0 }) = v;
                    }
                }
            }
        }
        finish!();

        if raw.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cue parsed zero tracks",
            ));
        }

        // Pass 2: open each distinct bin, get its sector count, then
        // assign every track an absolute LBA. File i's sector 0 sits
        // at disc LBA = sum of previous files' sector counts.
        let mut files: Vec<PathBuf> = Vec::new();
        let mut file_of = Vec::with_capacity(raw.len());
        for t in &raw {
            let i = match files.iter().position(|p| *p == t.file) {
                Some(i) => i,
                None => {
                    files.push(t.file.clone());
                    files.len() - 1
                }
            };
            file_of.push(i);
        }
        let mut fvec = Vec::with_capacity(files.len());
        let mut cum = Vec::with_capacity(files.len());
        let mut acc = 0u32;
        for p in &files {
            let f = File::open(p)?;
            cum.push(acc);
            acc += (f.metadata()?.len() / SECTOR_RAW as u64) as u32;
            fvec.push(f);
        }
        let mut tracks = Vec::with_capacity(raw.len());
        for (i, t) in raw.iter().enumerate() {
            tracks.push(Track {
                index_lba: cum[file_of[i]] + t.idx1_rel,
                // No INDEX 00 → the track starts at INDEX 01.
                index0_lba: cum[file_of[i]]
                    + if t.idx0_rel == u32::MAX {
                        t.idx1_rel
                    } else {
                        t.idx0_rel
                    },
                bin_path: t.file.clone(),
                file_lba_start: cum[file_of[i]],
                sector_size: t.fmt,
                audio: t.audio,
            });
        }
        Ok(Self {
            tracks,
            files: fvec,
            file_of,
            sector_reads: 0,
            sector_io_ns: 0,
            pbp: None,
        })
    }

    /// CloneCD image: `.img` holds the main channel as raw 2352-byte
    /// sectors from LBA 0, `.ccd` the track table (`[TRACK n]` with
    /// `MODE=` 0 audio / 1-2 data and `INDEX 0/1=` absolute LBAs); the
    /// `.sub` subchannel is not needed. Either file may be passed. An
    /// `.img` with no `.ccd` loads as one data track, its sector size
    /// inferred from the file length (2352 raw, else 2048 ISO-style).
    fn load_clonecd(path: &Path) -> std::io::Result<Self> {
        let img = path.with_extension("img");
        let f = File::open(&img)?;
        let len = f.metadata()?.len();
        let sector_size = if len % SECTOR_RAW as u64 != 0 && len % 2048 == 0 {
            2048
        } else {
            SECTOR_RAW
        };
        let mut tracks: Vec<Track> = std::fs::read_to_string(path.with_extension("ccd"))
            .map(|t| parse_ccd_tracks(&t))
            .unwrap_or_default()
            .into_iter()
            .map(|(audio, idx0, idx1)| Track {
                index_lba: idx1,
                index0_lba: idx0.unwrap_or(idx1),
                bin_path: img.clone(),
                file_lba_start: 0,
                sector_size,
                audio,
            })
            .collect();
        if tracks.is_empty() {
            tracks.push(Track {
                index_lba: 0,
                index0_lba: 0,
                bin_path: img.clone(),
                file_lba_start: 0,
                sector_size,
                audio: false,
            });
        }
        let n = tracks.len();
        Ok(Self {
            tracks,
            files: vec![f],
            file_of: vec![0; n],
            sector_reads: 0,
            sector_io_ns: 0,
            pbp: None,
        })
    }

    /// PS1 `EBOOT.PBP`: disc `disc` (0-based) of the package. Tracks
    /// come from the image's TOC; every sector is raw 2352 bytes.
    pub fn load_pbp(path: &Path, disc: usize) -> std::io::Result<Self> {
        let img = crate::pbp::Pbp::open(path, disc)?;
        let tracks: Vec<Track> = img
            .tracks
            .iter()
            .map(|t| Track {
                index_lba: t.lba,
                index0_lba: t.lba,
                bin_path: path.to_path_buf(),
                file_lba_start: 0,
                sector_size: SECTOR_RAW,
                audio: t.audio,
            })
            .collect();
        let n = tracks.len();
        Ok(Self {
            tracks,
            files: vec![File::open(path)?],
            file_of: vec![0; n],
            sector_reads: 0,
            sector_io_ns: 0,
            pbp: Some(img),
        })
    }

    /// Discs in a `.pbp` package (1 for anything else).
    pub fn pbp_disc_count(path: &Path) -> usize {
        crate::pbp::Pbp::disc_count(path).unwrap_or(1)
    }

    /// Total sectors on the disc (end of the last file).
    pub fn total_sectors(&self) -> u32 {
        if let Some(p) = &self.pbp {
            return p.sectors;
        }
        match (self.tracks.last(), self.file_of.last()) {
            (Some(t), Some(&fi)) => {
                let len = self.files[fi].metadata().map(|m| m.len()).unwrap_or(0);
                t.file_lba_start + (len / t.sector_size as u64) as u32
            }
            _ => 0,
        }
    }

    /// Whether `lba` lies inside an audio track. Track boundaries are
    /// INDEX 00 (physical start) — head positions inside a pregap
    /// belong to the upcoming track, and single-file cues share one
    /// `file_lba_start` so it can't be the discriminator.
    pub fn is_audio(&self, lba: u32) -> bool {
        self.tracks
            .iter()
            .rev()
            .find(|t| lba >= t.index0_lba)
            .map(|t| t.audio)
            .unwrap_or(false)
    }

    /// Read a raw 2352-byte sector by absolute disc LBA. The track is
    /// chosen by file coverage (`file_lba_start`), not INDEX 01, so
    /// pregap sectors read correctly.
    pub fn read_sector_raw(&mut self, lba: u32) -> Option<[u8; SECTOR_RAW]> {
        if let Some(p) = self.pbp.as_mut() {
            self.sector_reads += 1;
            let t = std::time::Instant::now();
            let s = p.read_sector(lba);
            self.sector_io_ns += t.elapsed().as_nanos() as u64;
            return s;
        }
        let (track, fi) = self
            .tracks
            .iter()
            .zip(self.file_of.iter())
            .rev()
            .find(|(t, _)| lba >= t.file_lba_start)
            .map(|(t, i)| (t, *i))?;
        let off = (lba - track.file_lba_start) as u64 * track.sector_size as u64;
        let mut buf = [0u8; SECTOR_RAW];
        let cooked = track.sector_size == SECTOR_DATA;
        let f = &mut self.files[fi];
        self.sector_reads += 1;
        let io_started = std::time::Instant::now();
        f.seek(SeekFrom::Start(off)).ok()?;
        if cooked {
            // 2048-byte image: synthesize a MODE2/form1 frame around
            // the user data so the controller sees a normal sector.
            f.read_exact(&mut buf[24..24 + SECTOR_DATA]).ok()?;
            buf[1..11].fill(0xFF);
            let abs = lba + 150;
            let b = |v: u32| (((v / 10) << 4) | (v % 10)) as u8;
            buf[12] = b(abs / 4500);
            buf[13] = b((abs / 75) % 60);
            buf[14] = b(abs % 75);
            buf[15] = 2;
            buf[18] = 0x08;
            buf[22] = 0x08;
            self.sector_io_ns += io_started.elapsed().as_nanos() as u64;
            return Some(buf);
        }
        f.read_exact(&mut buf).ok()?;
        self.sector_io_ns += io_started.elapsed().as_nanos() as u64;
        Some(buf)
    }

    /// Read the 2048-byte data payload of a MODE2 sector.
    /// MODE2 form1 layout: 12 sync + 4 header + 8 subheader + 2048.
    pub fn read_sector_data(&mut self, lba: u32) -> Option<[u8; SECTOR_DATA]> {
        if self.tracks.first().map(|t| t.sector_size) == Some(2048) {
            let mut buf = [0u8; SECTOR_DATA];
            let off = lba as u64 * SECTOR_DATA as u64;
            let f = &mut self.files[self.file_of[0]];
            f.seek(SeekFrom::Start(off)).ok()?;
            f.read_exact(&mut buf).ok()?;
            return Some(buf);
        }
        let raw = self.read_sector_raw(lba)?;
        let mut out = [0u8; SECTOR_DATA];
        out.copy_from_slice(&raw[24..24 + SECTOR_DATA]);
        Some(out)
    }

    /// Disc identity for snapshot keys: SHA-256 over the TOC and a
    /// sampled set of sectors (start/middle/end + a few stragglers).
    /// Cheap — a handful of 2352-byte reads.
    pub fn identity_hash(&mut self) -> std::io::Result<[u8; 32]> {
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        for t in &self.tracks {
            h.update(t.index_lba.to_le_bytes());
            h.update(t.sector_size.to_le_bytes());
            h.update([t.audio as u8]);
            h.update(
                t.bin_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .as_bytes(),
            );
        }
        // total sectors from last track's file length
        if self.pbp.is_some() {
            let end = self.total_sectors();
            h.update(end.to_le_bytes());
            for off in [0u32, end / 4, end / 2, end * 3 / 4, end.saturating_sub(1)] {
                if let Some(sec) = self.read_sector_raw(off) {
                    h.update(sec);
                }
            }
        } else if let (Some(t), Some(fi)) = (self.tracks.last(), self.file_of.last()) {
            let meta_len = self.files[*fi].metadata()?.len() as u64;
            let last_sectors = (meta_len / t.sector_size as u64) as u32;
            h.update(last_sectors.to_le_bytes());
            let end = t.file_lba_start + last_sectors;
            for off in [0u32, end / 4, end / 2, end * 3 / 4, end - 1] {
                if let Some(sec) = self.read_sector_raw(off.min(end - 1)) {
                    h.update(sec);
                }
            }
        }
        Ok(h.finalize().into())
    }
}

/// Parse "MM:SS:FF" or "M:SS:FF" → LBA. Returns None on junk.
fn parse_msf(s: &str) -> Option<u32> {
    let mut it = s.split(':');
    let m: u32 = it.next()?.parse().ok()?;
    let sec: u32 = it.next()?.parse().ok()?;
    let f: u32 = it.next()?.parse().ok()?;
    Some(msf_to_lba(m, sec, f))
}

/// `[TRACK n]` sections of a CloneCD `.ccd`, in track order, as
/// `(audio, INDEX 0 lba, INDEX 1 lba)`. Sections without INDEX 1 are
/// skipped.
fn parse_ccd_tracks(text: &str) -> Vec<(bool, Option<u32>, u32)> {
    let mut out: Vec<(u32, bool, Option<u32>, Option<u32>)> = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        let up = l.to_ascii_uppercase();
        if let Some(rest) = up.strip_prefix("[TRACK ") {
            let n = rest.trim_end_matches(']').trim().parse().unwrap_or(0);
            out.push((n, false, None, None));
            continue;
        }
        if l.starts_with('[') {
            // Any other section ends the current track's key run.
            out.push((u32::MAX, false, None, None));
            continue;
        }
        let Some(cur) = out.last_mut().filter(|t| t.0 != u32::MAX) else {
            continue;
        };
        let Some((k, v)) = l.split_once('=') else {
            continue;
        };
        let (k, v) = (k.trim().to_ascii_uppercase(), v.trim());
        match k.as_str() {
            "MODE" => cur.1 = v == "0",
            "INDEX 0" => cur.2 = v.parse().ok(),
            "INDEX 1" => cur.3 = v.parse().ok(),
            _ => {}
        }
    }
    let mut tracks: Vec<_> = out
        .into_iter()
        .filter(|t| t.0 != u32::MAX)
        .filter_map(|(n, audio, i0, i1)| Some((n, audio, i0, i1?)))
        .collect();
    tracks.sort_by_key(|t| t.0);
    tracks.into_iter().map(|(_, a, i0, i1)| (a, i0, i1)).collect()
}

#[cfg(test)]
mod tests {
    use super::{parse_ccd_tracks, Disc};

    /// `.pbp` loads through `Disc::load`: TOC tracks, sector reads and
    /// the length all come from the package.
    #[test]
    fn pbp_loads_through_disc() {
        let p = std::env::temp_dir().join(format!("aruanpsx_disc_{}.pbp", std::process::id()));
        std::fs::write(&p, crate::pbp::tests::build(40, false)).unwrap();
        let mut d = Disc::load(&p).unwrap();
        assert_eq!(d.total_sectors(), 40);
        assert_eq!(d.tracks.len(), 2);
        assert!(!d.is_audio(0) && d.is_audio(25));
        assert_eq!(d.read_sector_raw(18).unwrap().to_vec(), crate::pbp::tests::sector(18));
        let data = d.read_sector_data(5).unwrap();
        assert_eq!(&data[0..4], &5u32.to_le_bytes());
        assert!(d.identity_hash().is_ok());
        let _ = std::fs::remove_file(p);
    }

    /// Parasite Eve ships as CloneCD (.ccd/.img/.sub); the track table
    /// comes from `[TRACK n]` sections, other sections are ignored.
    #[test]
    fn ccd_track_table_parses_data_and_audio_tracks() {
        let ccd = "[CloneCD]\nVersion=3\n[Entry 0]\nPoint=0xa0\nPLBA=6750\n\
                   [TRACK 1]\nMODE=2\nINDEX 1=0\n\
                   [TRACK 2]\nMODE=0\nINDEX 0=200000\nINDEX 1=200150\n";
        assert_eq!(
            parse_ccd_tracks(ccd),
            vec![(false, None, 0), (true, Some(200000), 200150)]
        );
        assert!(parse_ccd_tracks("[CloneCD]\nVersion=3\n").is_empty());
    }
}
