//! Prepare or import 4x sheets from a list of dumped texture pages.
//! Each line contains a page or a row of pages overlapping by 128 texels.
use std::{error::Error, fs::{self, File}, io::{BufReader, BufWriter}, path::Path};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn read(path: &Path, w: usize, h: usize, color: png::ColorType) -> Result<Vec<u8>> {
    let mut dec = png::Decoder::new(BufReader::new(File::open(path)?)).read_info()?;
    let info = dec.info();
    if (info.width, info.height, info.color_type, info.bit_depth)
        != (w as u32, h as u32, color, png::BitDepth::Eight) {
        return Err(format!("Unexpected format for {}", path.display()).into());
    }
    let mut pixels = vec![0; w*h*color.samples()];
    dec.next_frame(&mut pixels)?;
    Ok(pixels)
}
fn write(path: &Path, w: usize, h: usize, color: png::ColorType, data: &[u8]) -> Result<()> {
    let mut enc = png::Encoder::new(BufWriter::new(File::create_new(path)?), w as u32, h as u32);
    enc.set_color(color);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header()?;
    writer.write_image_data(data)?;
    writer.finish()?;
    Ok(())
}
fn offset(pixel: usize, width: usize, x: usize, y: usize) -> usize {
    (pixel / width * 4 + y) * width * 4 + pixel % width * 4 + x
}
#[test]
fn scaled_rows_and_overlaps() {
    assert_eq!(offset(65535, 256, 3, 3), 1024*1024-1);
    assert_eq!(offset(512+128, 512, 0, 0), 4*2048+512);
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    if !(4..=5).contains(&args.len()) {
        return Err("Usage: pages <dump> <list> <new directory> [4x sheets]".into());
    }
    let out = Path::new(&args[3]);
    fs::create_dir(out)?;
    for line in fs::read_to_string(&args[2])?.lines() {
        let pages: Vec<_> = line.split_whitespace().collect();
        if pages.is_empty() {continue;}
        if pages.len()>8 || pages.iter().any(|name| name.len()!=40 || !name.starts_with("psx-")
            || !name.ends_with(".png") || !name.as_bytes()[4..36].iter().all(u8::is_ascii_hexdigit)) {
            return Err("Invalid page list".into());
        }
        let width = (pages.len()+1)*128;
        let mut sheet = vec![0; width*256*3];
        let hd = args.get(4).map(|p| read(&Path::new(p).join(pages[0]), width*4,1024,png::ColorType::Rgb)).transpose()?;
        for (page, name) in pages.iter().enumerate() {
            let rgba = read(&Path::new(&args[1]).join(name), 256,256,png::ColorType::Rgba)?;
            let mut scaled = vec![0; if hd.is_some() {1024*1024*4} else {0}];
            for (i,p) in rgba.chunks_exact(4).enumerate() {
                let x=i%256;
                let dst=i/256*width+page*128+x;
                if page!=0 && x<128 && sheet[dst*3..dst*3+3]!=p[..3] {
                    return Err(format!("Pages do not overlap at {name}").into());
                }
                sheet[dst*3..dst*3+3].copy_from_slice(&p[..3]);
                if let Some(rgb)=&hd {
                    if p[3]==0 {continue;}
                    for y in 0..4 {
                        for dx in 0..4 {
                            let s=offset(dst, width, dx, y)*3;
                            let d=offset(i, 256, dx, y)*4;
                            for k in 0..3 {
                                scaled[d+k]=((rgb[s+k] as u16*7+p[k] as u16+4)/8) as u8;
                            }
                            scaled[d+3]=p[3];
                        }
                    }
                }
            }
            if hd.is_some() {write(&out.join(name),1024,1024,png::ColorType::Rgba,&scaled)?;}
        }
        if hd.is_none() {write(&out.join(pages[0]),width,256,png::ColorType::Rgb,&sheet)?;}
    }
    Ok(())
}
