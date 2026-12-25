//! No game, host renderer or texture pack required.
use aruanpsx::{
    Emulator,
    models::dump::Exporter,
    textures::{PngCodec, Replacement},
};
use std::{fs, path::Path};

struct Untextured;
impl PngCodec for Untextured {
    fn encode(&self, _: &[u8]) -> Result<Vec<u8>, String> {
        unreachable!()
    }
    fn decode(&self, _: &Path) -> Result<Replacement, String> {
        unreachable!()
    }
}

#[test]
fn match_software_viewport_translation_and_preserve_original_draws() {
    let mut bios = vec![0; 512 * 1024];
    for (i, word) in [
        0x4a08_0030u32,
        0x4a08_0030,
        0x4a08_0030,
        0x4a08_0030,
        0x1000_ffff,
        0,
    ]
    .into_iter()
    .enumerate()
    {
        bios[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
    let mut emu = Emulator::new(bios);
    emu.set_hw_render(true);
    assert!(emu.set_internal_resolution_scale(2));
    emu.bus.gpu.set_model_capture(true);
    emu.bus.gpu.gp0(0xe400_0000 | (511 << 10) | 1023);
    for i in [0, 2, 4] {
        emu.cpu.gte.ctrl[i] = 4096;
    }
    emu.cpu.gte.ctrl[26] = 256;
    for x in [2, 17, 39, 68] {
        for (i, xy) in [x, x + 7, x + (9 << 16)].into_iter().enumerate() {
            emu.cpu.gte.data[i * 2] = xy;
            emu.cpu.gte.data[i * 2 + 1] = 256;
        }
        emu.step();
        emu.bus.gpu.gp0(0x20ff_8080);
        for i in 12..15 {
            emu.bus.gpu.gp0(emu.cpu.gte.data[i] + (104 << 16) + 160);
        }
    }
    emu.run_frame();
    let frame = emu.bus.gpu.take_model_frame().unwrap();
    assert_eq!(emu.take_gpu_hw_ops().len(), 4);
    let root = std::env::temp_dir().join(format!(
        "psx-model-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    assert_eq!(
        Exporter::default()
            .save(&root, &Untextured, frame, &Vec::new())
            .unwrap(),
        1
    );
    let obj = fs::read_dir(root.join("dump/models"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().unwrap() == "obj")
        .unwrap();
    let text = fs::read_to_string(&obj).unwrap();
    assert_eq!(text.lines().filter(|l| l.starts_with("f ")).count(), 4);
    assert!(obj.with_extension("mtl").is_file());
    fs::remove_dir_all(root).unwrap();
}
