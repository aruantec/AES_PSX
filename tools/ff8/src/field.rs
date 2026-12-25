use super::*;
use filter::{Color, color, resize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Tile {
    x: i32,
    y: i32,
    layer: u16,
    state: usize,
}
#[derive(Clone, Copy)]
struct Source {
    page: usize,
    clut: usize,
    u: usize,
    v: usize,
}
impl Source {
    fn bits(self) -> usize {
        (4usize << (self.page >> 7)).min(16)
    }
    fn offset(self) -> usize {
        (self.page & 15) * 128
    }
    fn palette(self) -> usize {
        12 + (self.clut / 64 - 232) * 512 + self.clut % 64 * 32
    }
    fn pixel(self, mim: &[u8], x: usize, y: usize) -> Color {
        let bits = self.bits();
        let col = self.offset() + x * bits / 8;
        if col >= 1664 {
            return [0; 4];
        }
        let a = 12300 + y * 1664 + col;
        let i = match bits {
            4 => self.palette() + ((mim[a] >> (x % 2 * 4)) & 15) as usize * 2,
            8 => self.palette() + mim[a] as usize * 2,
            _ => a,
        };
        color(short(mim, i))
    }
    fn id(self, mim: &[u8]) -> Option<String> {
        let row = self.bits() * 32;
        if self.offset() + row > 1664 || self.page & 16 == 0 {
            return None;
        }
        let mut h = Sha256::new();
        h.update([self.bits() as u8]);
        for y in 0..256 {
            let a = 12300 + y * 1664 + self.offset();
            h.update(&mim[a..a + row]);
        }
        let mut digest = Sha256::new();
        digest.update(h.finalize());
        if self.bits() != 16 {
            let p = self.palette();
            digest.update(&mim[p..p + (2 << self.bits())]);
        }
        let key = digest.finalize();
        Some(format!(
            "psx-{}.png",
            key[..16]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        ))
    }
}

#[derive(Clone, Copy)]
pub enum Sheets<'a> {
    Off,
    Prepare,
    Apply(&'a Path),
}

// A single model invocation processes a directory of sheets. Each tile
// carries eight pixels of context on all sides, drawn from its map layer.
// Preserve the PSX mask even if the upscaler softens a silhouette.
const SIDE: usize = 32;
const COLS: usize = 32;
const WIDTH: usize = SIDE * COLS;
fn position(i: usize, x: usize, y: usize, scale: usize) -> usize {
    let edge = SIDE * scale;
    ((i / COLS * edge + y) * WIDTH * scale + i % COLS * edge + x) * 3
}

fn read_sheet(path: &Path, height: usize) -> io::Result<Vec<u8>> {
    let decoder = png::Decoder::new(io::BufReader::new(File::open(path)?));
    let mut reader = decoder.read_info()?;
    let info = reader.info();
    if info.width != (WIDTH * 3) as u32 || info.height != (height * 3) as u32
        || info.bit_depth != png::BitDepth::Eight || info.color_type != png::ColorType::Rgb {
        return Err(invalid("Expected an RGB sheet enlarged exactly 3x"));
    }
    let mut data = vec![0; WIDTH * height * 27];
    reader.next_frame(&mut data)?;
    Ok(data)
}

pub fn export(
    id: usize,
    mim: &[u8],
    dat: &[u8],
    out: &Path,
    library: &mut Bank,
    sheets: Sheets<'_>,
) -> io::Result<String> {
    if mim.len() < 438284 || dat.len() < 56 {
        return Err(invalid("Short field"));
    }
    let name = String::from_utf8_lossy(&dat[48..56])
        .trim_end_matches('\0')
        .to_owned();
    let offset = |n| {
        word(dat, n)
            .checked_sub(word(dat, 0))
            .map(|k| k + 48)
            .ok_or_else(|| invalid("Invalid section"))
    };
    let map = dat
        .get(offset(12)?..offset(16)?)
        .ok_or_else(|| invalid("Invalid map"))?;
    let mut grid = HashMap::new();
    let mut pages = BTreeMap::new();
    for r in map.chunks_exact(16) {
        if short(r, 0) == 32767 {
            break;
        }
        let tile = Tile {
            x: short(r, 0) as i16 as i32,
            y: short(r, 2) as i16 as i32,
            layer: short(r, 4),
            state: word(r, 12),
        };
        let src = Source {
            page: (short(r, 6) & 415) as usize,
            clut: short(r, 8) as usize,
            u: r[10] as usize,
            v: r[11] as usize,
        };
        if !(15360..=16320).contains(&src.clut) || src.u > 240 || src.v > 240 {
            continue;
        }
        grid.insert(tile, src);
        pages
            .entry((src.page, src.clut))
            .or_insert_with(Vec::new)
            .push((tile, src));
    }
    let mut report = String::new();
    if pages.is_empty() { return Ok(report); }
    let count: usize = pages.values().map(Vec::len).sum();
    let height = count.div_ceil(COLS) * SIDE;
    let sheet = format!("field-{id:03}.png");
    let mut data = match sheets {
        Sheets::Off => vec![],
        Sheets::Prepare => vec![0; WIDTH * height * 3],
        Sheets::Apply(dir) => read_sheet(&dir.join(&sheet), height)?,
    };
    let mut locations = HashMap::new();
    if matches!(sheets, Sheets::Apply(_)) {
        for (i, &(tile, source)) in pages.values().flatten().enumerate() {
            locations.insert(tile, (i, source));
        }
    }
    let mut index = 0;
    for group in pages.values() {
        let src = group[0].1;
        let filename = src.id(mim);
        let mut rgba = vec![0; 768 * 768 * 4];
        if filename.is_some() && !matches!(sheets, Sheets::Prepare) {
            // Unreferenced UVs retain the original pixels for any scripted draws.
            for y in 0..256 {
                for x in 0..256 {
                    let c = src.pixel(mim, x, y);
                    let idx = (y * 3 * 768 + x * 3) * 4;
                    for j in 0..3 {
                        for k in 0..3 {
                            let a = idx + j * 3072 + k * 4;
                            rgba[a..a + 4].copy_from_slice(&c);
                        }
                    }
                }
            }
        }
        for &(tile, t) in group {
            let i = index;
            index += 1;
            let mut border = [[0u8; 4]; 400];
            let pad: i32 = if matches!(sheets, Sheets::Prepare) { 8 } else { 2 };
            for y in -pad..16+pad {
                for x in -pad..16+pad {
                    let (dx, dy) = (x.div_euclid(16), y.div_euclid(16));
                    let target = Tile {
                        x: tile.x + 16 * dx,
                        y: tile.y + 16 * dy,
                        ..tile
                    };
                    let (s, i, j) = if dx == 0 && dy == 0 {
                        (t, x, y)
                    } else if let Some(&next) = grid.get(&target) {
                        (next, x - 16 * dx, y - 16 * dy)
                    } else {
                        (t, x.clamp(0, 15), y.clamp(0, 15))
                    };
                    let c = s.pixel(mim, s.u + i as usize, s.v + j as usize);
                    if pad == 8 {
                        let at = position(index - 1, (x + 8) as usize, (y + 8) as usize, 1);
                        data[at..at + 3].copy_from_slice(&c[..3]);
                    } else {
                        border[((y + 2) * 20 + x + 2) as usize] = c;
                    }
                }
            }
            if matches!(sheets, Sheets::Prepare) { continue; }
            let get = |x: i32, y: i32| border[((y + 2) * 20 + x + 2) as usize];
            if filename.is_none() {
                library.insert(&border[42..].as_flattened(), 80, || {
                    resize::<2>(16, 16, get)
                });
            } else {
                let mut pixels = resize::<3>(16, 16, get);
                if matches!(sheets, Sheets::Apply(_)) {
                    for (n, p) in pixels.chunks_exact_mut(4).enumerate() {
                        if p[3] == 0 { continue; }
                        let (x,y) = ((n % 48) as i32, (n / 48) as i32);
                        let (u,v) = (x/3, y/3);
                        // A transparent texel in the sheet is black, while in
                        // the game it reveals an entirely different layer.
                        // Keep the original filtered colour at mask boundaries.
                        if (-1..=1).any(|dy| (-1..=1).any(|dx| get(u+dx,v+dy)[3]==0)) {
                            continue;
                        }
                        let mut rgb = [0i32; 3];
                        let mut weight = 0;
                        // Crossfade the predictions from overlapping windows
                        // in map coordinates, never across animation states.
                        let span = |q| if q < 12 {-1..=0} else if q >= 36 {0..=1} else {0..=0};
                        for dy in span(y) {
                            for dx in span(x) {
                                let key = Tile { x:tile.x+dx*16, y:tile.y+dy*16, ..tile };
                                let sheet_id = if dx==0 && dy==0 { i } else {
                                    let Some(&(j,_)) = locations.get(&key) else { continue };
                                    let Some(&(_,center)) = locations.get(&tile) else { continue };
                                    if (t.page,t.clut,t.u,t.v) != (center.page,center.clut,center.u,center.v) {continue;}
                                    j
                                };
                                let (sx,sy) = (x - dx*48, y - dy*48);
                                let axis = |q:i32| (72-(q*2-47).abs()).clamp(0,48);
                                let w = axis(sx)*axis(sy);
                                let a = position(sheet_id, (sx+24) as usize,(sy+24) as usize,3);
                                for k in 0..3 { rgb[k] += w * data[a+k] as i32; }
                                weight += w;
                            }
                        }
                        for k in 0..3 {
                            let original = p[k] as i32;
                            let delta = (rgb[k]+weight/2)/weight - original;
                            let limit = if u==0 || u==15 || v==0 || v==15 { 12 } else { 27 };
                            p[k] = (original + (delta*7/8).clamp(-limit,limit)) as u8;
                        }
                    }
                }
                for y in 0..48 {
                    let start = ((t.v * 3 + y) * 768 + t.u * 3) * 4;
                    rgba[start..start + 192].copy_from_slice(&pixels[y * 192..y * 192 + 192]);
                }
            }
        }
        if matches!(sheets, Sheets::Prepare) { continue; }
        let entry = if let Some(file) = filename {
            let path = out.join(&file);
            if !path.exists() {
                let mut enc = png::Encoder::new(io::BufWriter::new(File::create(&path)?), 768, 768);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Fast);
                let mut png = enc.write_header()?;
                png.write_image_data(&rgba)?;
                png.finish()?;
            }
            file
        } else {
            String::from("tile-library")
        };
        report.push_str(&format!(
            "{id}\t{name}\t{}\t{}\t{}\t{entry}\n",
            src.page,
            src.clut,
            group.len()
        ));
    }
    if matches!(sheets, Sheets::Prepare) {
        let path = out.parent().unwrap().join("sheets").join(sheet);
        let mut enc = png::Encoder::new(io::BufWriter::new(File::create_new(path)?),
            WIDTH as u32, height as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut png = enc.write_header()?;
        png.write_image_data(&data)?;
        png.finish()?;
    }
    Ok(report)
}
