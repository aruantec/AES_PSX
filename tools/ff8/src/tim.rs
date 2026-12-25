use super::*;
use filter::{color, resize};

fn block(src: &[u8]) -> Option<(usize, usize, &[u8], &[u8])> {
    if src.len() < 12 {
        return None;
    }
    let (w, h) = (short(src, 8) as usize, short(src, 10) as usize);
    let len = 12 + 2 * w * h;
    if !(1..=1024).contains(&w) || !(1..=512).contains(&h) || word(src, 0) != len || src.len() < len
    {
        return None;
    }
    Some((w, h, &src[12..len], &src[len..]))
}
fn parse(src: &[u8], bank: &mut Bank) -> Option<(usize, usize, usize, usize, usize)> {
    if src.len() < 20 || word(src, 0) != 16 {
        return None;
    }
    let (bits, pal, data) = match word(src, 4) {
        v @ (8 | 9) => {
            let (_, _, pal, data) = block(&src[8..])?;
            (if v == 8 { 4 } else { 8 }, pal, data)
        }
        2 => (16, &[][..], &src[8..]),
        _ => return None,
    };
    let (words, h, raw, tail) = block(data)?;
    let w = words * 16 / bits;
    let size = if bits == 16 { 0 } else { 2 << bits };
    let count = if size == 0 { 1 } else { pal.len() / size };
    if count == 0 || count > 256 || w * h * count > 16_777_216 {
        return None;
    }
    for p in 0..count {
        let start = p * size;
        let mut pixels = Vec::with_capacity(w * h);
        for i in 0..w * h {
            pixels.push(color(match bits {
                4 => short(pal, start + 2 * ((raw[i / 2] >> (i % 2 * 4)) & 15) as usize),
                8 => short(pal, start + 2 * raw[i] as usize),
                _ => short(raw, i * 2),
            }));
        }
        let get = |x: i32, y: i32| {
            pixels[y.clamp(0, h as i32 - 1) as usize * w + x.clamp(0, w as i32 - 1) as usize]
        };
        for y in (0..h / 16 * 16).step_by(16) {
            for x in (0..w / 16 * 16).step_by(16) {
                bank.insert(pixels[y * w + x..].as_flattened(), w * 4, || {
                    resize::<2>(16, 16, |i, j| get(x as i32 + i, y as i32 + j))
                });
            }
        }
    }
    Some((src.len() - tail.len(), bits, w, h, count))
}
fn search(
    data: &[u8],
    at: usize,
    kind: &str,
    bank: &mut Bank,
    list: &mut File,
) -> io::Result<usize> {
    let mut i = 0;
    let mut total = 0;
    while i + 20 <= data.len() {
        if data[i] == 16
            && let Some((sz, b, w, h, n)) = parse(&data[i..], bank)
        {
            writeln!(list, "{kind}\t{at}\t{i}\t{b}\t{w}\t{h}\t{n}")?;
            total += 1;
            i += sz;
        } else {
            i += 1
        }
    }
    Ok(total)
}
pub fn scan(disc: &[u8], fields: &[u8], dir: &Path, bank: &mut Bank) -> io::Result<()> {
    let mut list = File::create_new(dir.join("images.tsv"))?;
    writeln!(
        list,
        "source\tsector\tbyte_offset\tbpp\twidth\theight\tpalettes"
    )?;
    let raw = search(disc, 0, "raw", bank, &mut list)?;
    println!("{raw} raw TIMs, {} tiles", bank.seen.len());
    let mut compressed = 0;
    let mut streams = 0;
    let mut known = HashSet::new();
    for i in (76..1003).step_by(3) {
        let s = word(fields, i * 8);
        known.insert(s);
        let mim = lzs(entry(disc, fields, i)?).ok_or_else(|| invalid("Invalid field"))?;
        compressed += search(&mim[438284..], s, "field extras", bank, &mut list)?;
    }
    // Scan sector-aligned streams too, including nested LZK models, battle
    // overlays, Triple Triad, menus and other files absent from the root TOC.
    // Accept only structurally valid TIMs, never execute anything on disc.
    for (s, sector) in disc.chunks_exact(2048).enumerate() {
        let n = word(sector, 0);
        if known.contains(&s) || !(32..=1_048_576).contains(&n) {
            continue;
        }
        let at = s * 2048;
        let Some(data) = disc.get(at..at + n + 4) else {
            continue;
        };
        if let Some(buf) = lzs(data) {
            streams += 1;
            compressed += search(&buf, s, "LZS", bank, &mut list)?;
        }
    }
    println!("{compressed} TIM references in compressed data; {streams} candidate streams");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn length_check() {
        let mut raw = [0; 14];
        raw[0] = 14;
        raw[8] = 1;
        raw[10] = 1;
        assert!(block(&raw).is_some());
        assert!(block(&raw[..13]).is_none());
        raw[8] = 2;
        assert!(block(&raw).is_none());
    }
}
