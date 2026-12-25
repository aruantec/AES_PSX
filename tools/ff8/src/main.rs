//! Offline pack generator for a user-supplied US FFVIII Disc 1 MODE2/2352 BIN.
//! Sector and field structure notes: https://qhimm.ifcaro.net/qhimm/index.php/FF8/PlaystationMedia/
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, Write},
    path::Path,
};
mod field;
mod filter;
#[allow(dead_code)]
#[path = "../../../src/textures/tiles.rs"]
mod tiles;
mod tim;

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn short(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
fn word(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize
}
fn entry<'a>(disc: &'a [u8], table: &[u8], id: usize) -> io::Result<&'a [u8]> {
    let off = word(table, 8 * id) * 2048;
    disc.get(off..off + word(table, 8 * id + 4))
        .ok_or_else(|| invalid("Invalid archive entry"))
}
fn lzs(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 5 {
        return None;
    }
    let end = (word(bytes, 0) + 4).min(bytes.len());
    let mut dst = Vec::new();
    let mut i = 4;
    while i < end {
        let flags = bytes[i];
        i += 1;
        for bit in 0..8 {
            if i >= end {
                break;
            }
            if flags & (1 << bit) != 0 {
                dst.push(bytes[i]);
                i += 1;
            } else {
                if i + 2 > end {
                    break;
                }
                let pos = bytes[i] as usize + ((bytes[i + 1] & 240) as usize) * 16;
                let len = (bytes[i + 1] & 15) + 3;
                i += 2;
                let dist = ((dst.len() + 4096 - 19 - pos) & 4095) + 1;
                for _ in 0..len {
                    let byte = if dist > dst.len() {
                        0
                    } else {
                        dst[dst.len() - dist]
                    };
                    dst.push(byte);
                }
            }
            if dst.len() > 8 * 1024 * 1024 {
                return None;
            }
        }
    }
    Some(dst)
}
struct Bank {
    seen: HashSet<tiles::Key>,
    keys: Vec<tiles::Key>,
    data: io::BufWriter<File>,
}
impl Bank {
    fn insert(&mut self, src: &[u8], stride: usize, generate: impl FnOnce() -> Vec<u8>) {
        if (0..16).all(|y| {
            src[y * stride..y * stride + 64]
                .chunks_exact(4)
                .all(|p| p == &src[..4])
        }) {
            return;
        }
        let k = tiles::key(src, stride);
        if self.seen.insert(k) {
            let hd = generate();
            assert_eq!(hd.len(), tiles::BLOCK);
            self.data.write_all(&hd).expect("Cannot write staging data");
            self.keys.push(k);
        }
    }
}
fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    let sheets = match args.get(3).and_then(|s| s.to_str()) {
        None => field::Sheets::Off,
        Some("--prepare") => field::Sheets::Prepare,
        Some("--apply") if args.len() == 5 => field::Sheets::Apply(Path::new(&args[4])),
        _ => return Err(invalid("Expected --prepare or --apply <enhanced sheet directory>")),
    };
    if args.len() < 3 {
        return Err(invalid(
            "Usage: ff8-pack <Disc 1.bin> <empty staging folder> [--prepare | --apply <enhanced sheet directory>]",
        ));
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    let root = dir.join("replacements");
    fs::create_dir(&root)?;
    let raw = fs::read(&args[1])?;
    if raw.len() != 732271680
        || !raw[22 * 2352..23 * 2352]
            .windows(12)
            .any(|s| s == b"FF8DISC1.IMG")
    {
        return Err(invalid("Expected a USA Disc 1 raw BIN"));
    }
    let mut disc = Vec::with_capacity(raw.len() / 2352 * 2048);
    for sector in raw.chunks_exact(2352) {
        disc.extend_from_slice(&sector[24..2072]);
    }
    drop(raw);
    let toc = &disc[826 * 2048..827 * 2048];
    let code = lzs(entry(&disc, toc, 2)?).ok_or_else(|| invalid("Invalid field table"))?;
    let fields = code
        .get(165536..173560)
        .ok_or_else(|| invalid("Unexpected USA field table"))?;
    if word(fields, 76 * 8) != 33293 || word(fields, 1002 * 8) != 85389 {
        return Err(invalid("Unsupported field layout"));
    }
    let tmp = dir.join("blocks.tmp");
    let mut bank = Bank {
        seen: HashSet::new(),
        keys: Vec::new(),
        data: io::BufWriter::new(File::create_new(&tmp)?),
    };
    if matches!(sheets, field::Sheets::Prepare) { fs::create_dir(dir.join("sheets"))?; }
    let mut list = File::create_new(dir.join("fields.tsv"))?;
    writeln!(list, "id\tname\tpage\tclut\ttiles\toutput")?;
    for (id, i) in (76..1003).step_by(3).enumerate() {
        let decode = |i| lzs(entry(&disc, fields, i)?).ok_or_else(|| invalid("Bad LZS"));
        let mim = decode(i)?;
        let dat = decode(i + 1)?;
        if dat.len() < 56 && dat.iter().all(|&b| b == 0) {
            println!("Empty {id}");
            continue;
        }
        let report = field::export(id, &mim, &dat, &root, &mut bank, sheets)?;
        list.write_all(report.as_bytes())?;
        if id % 20 == 0 {
            println!("Field {id}/309, {} tiles", bank.keys.len());
        }
    }
    if !matches!(sheets, field::Sheets::Off) {
        drop(bank.data);
        fs::remove_file(tmp)?;
        return Ok(());
    }
    tim::scan(&disc, fields, dir, &mut bank)?;
    bank.data.flush()?;
    drop(bank.data);
    if bank.keys.is_empty() || bank.keys.len() > 2_000_000 {
        return Err(invalid("Unexpected library size"));
    }
    let mut out = io::BufWriter::new(File::create_new(root.join(tiles::FILE_NAME))?);
    out.write_all(tiles::MAGIC)?;
    out.write_all(&(bank.keys.len() as u32).to_le_bytes())?;
    for key in &bank.keys {
        out.write_all(key)?;
    }
    io::copy(&mut File::open(&tmp)?, &mut out)?;
    out.flush()?;
    drop(out);
    fs::remove_file(tmp)?;
    println!("309 field records, {} unique HD tiles", bank.keys.len());
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_overlap() {
        assert_eq!(
            lzs(&[6, 0, 0, 0, 7, 65, 66, 67, 0xee, 0xf3]).unwrap(),
            b"ABCABCABC"
        );
    }
}
