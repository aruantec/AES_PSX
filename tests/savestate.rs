//! Savestate determinism: restoring a state and running on must give
//! bit-identical machine state to running straight through. Any device
//! field missing from the codec shows up as a divergence here.
//!
//! Skipped (with a message) when the local BIOS/game dumps are absent.

use aruanpsx::{disc::Disc, Emulator};

const BIOS: &[&str] = &[
    "F:/Games/Emulators/Playstation/PSX/Duckstation/Bios/SCPH1001.BIN",
    "/media/aruan/Data/Games/Emulators/Playstation/PSX/Duckstation/Bios/SCPH1001.BIN",
];
const GAME: &[&str] = &[
    "F:/Gaming/Games/Consoles/Playstation/PSX/Crash Bandicoot - Warped (USA)/Crash Bandicoot - Warped (USA).cue",
    "/media/aruan/Data/Gaming/Games/Consoles/Playstation/PSX/Crash Bandicoot - Warped (USA)/Crash Bandicoot - Warped (USA).cue",
];

fn find(env: &str, list: &[&str]) -> Option<String> {
    std::env::var(env)
        .ok()
        .into_iter()
        .chain(list.iter().map(|s| s.to_string()))
        .find(|p| std::path::Path::new(p).exists())
}

fn machine(bios: &str, game: &str) -> Emulator {
    let mut emu = Emulator::new(std::fs::read(bios).unwrap());
    emu.insert_disc(Disc::load(std::path::Path::new(game)).unwrap());
    emu.fast_boot_disc();
    emu
}

/// Digest of everything observable: the full serialized state plus the
/// frame the display would show and the audio produced.
fn digest(emu: &mut Emulator, audio: &[i16]) -> (Vec<u8>, Vec<u32>, Vec<i16>) {
    let mut fb = Vec::new();
    emu.framebuffer(&mut fb);
    (emu.save_state(), fb, audio.to_vec())
}

fn run(emu: &mut Emulator, frames: u32) -> Vec<i16> {
    let mut audio = Vec::new();
    for _ in 0..frames {
        emu.run_frame();
        audio.extend(emu.take_audio());
    }
    audio
}

#[test]
fn restore_then_run_matches_straight_run() {
    let (Some(bios), Some(game)) = (find("PSX_BIOS", BIOS), find("PSX_GAME", GAME)) else {
        eprintln!("skip: BIOS or game image not found");
        return;
    };
    let mut emu = machine(&bios, &game);
    // Deep enough into the game that CD streaming, SPU voices, DMA,
    // timers and GPU transfers are all mid-flight.
    run(&mut emu, 1500);
    let mut shown = Vec::new();
    emu.framebuffer(&mut shown);
    let state = emu.save_state();

    let a_audio = run(&mut emu, 120);
    let a = digest(&mut emu, &a_audio);

    // Same emulator, restored in place.
    emu.load_state(&state).expect("load into the same machine");
    // The state carries the picture on screen when it was saved.
    let mut fb = Vec::new();
    emu.framebuffer(&mut fb);
    assert!(fb == shown, "a load shows the saved frame");
    let b_audio = run(&mut emu, 120);
    let b = digest(&mut emu, &b_audio);
    assert!(a.0 == b.0, "machine state diverged after in-place restore");
    assert!(a.1 == b.1, "framebuffer diverged after in-place restore");
    assert!(a.2 == b_audio && a_audio == b_audio, "audio diverged");

    // A brand-new emulator restored from the same bytes.
    let mut fresh = machine(&bios, &game);
    fresh.load_state(&state).expect("load into a fresh machine");
    let mut fb = Vec::new();
    fresh.framebuffer(&mut fb);
    assert!(fb == shown, "a fresh load shows the saved frame");
    let c_audio = run(&mut fresh, 120);
    let c = digest(&mut fresh, &c_audio);
    assert!(a.0 == c.0, "machine state diverged after fresh restore");
    assert!(a.1 == c.1, "framebuffer diverged after fresh restore");
    assert!(a_audio == c_audio, "audio diverged after fresh restore");
}

#[test]
fn corrupt_or_foreign_states_are_rejected_without_touching_the_machine() {
    let (Some(bios), Some(game)) = (find("PSX_BIOS", BIOS), find("PSX_GAME", GAME)) else {
        eprintln!("skip: BIOS or game image not found");
        return;
    };
    let mut emu = machine(&bios, &game);
    run(&mut emu, 60);
    let state = emu.save_state();
    let before = emu.save_state();

    let mut bad = state.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0xFF;
    assert!(emu.load_state(&bad).is_err(), "bit flip must be caught");
    assert!(emu.load_state(&state[..state.len() - 10]).is_err());
    assert!(emu.load_state(b"not a state at all, definitely not").is_err());
    assert!(emu.load_state(&[]).is_err());
    assert!(emu.save_state() == before, "rejected loads must not alter state");
}
