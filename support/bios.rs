//! Shared by the standalone players and real-BIOS tests only.
use std::path::{Path, PathBuf};

pub const MISSING: &str =
    "Set PSX_BIOS to a raw 512 KiB image or put one in AES_Oxide/Emulators/PSX/AruanPSX/bios";

fn local_data() -> Option<PathBuf> {
    let var = |key| std::env::var_os(key).map(PathBuf::from).filter(|p| p.is_absolute());
    if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|p| p.join("Library/Application Support"))
    } else {
        var("XDG_DATA_HOME").or_else(|| var("HOME").map(|p| p.join(".local/share")))
    }
}

pub fn from_dir(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir).ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.metadata().is_ok_and(|m| m.is_file() && m.len() == 512 * 1024))
        .min_by_key(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
            (!name.contains("scph") && !name.contains("bios"), name, p.clone())
        })
}

pub fn path(explicit: Option<&str>) -> Option<PathBuf> {
    // Let the caller report unreadable overrides rather than booting a different BIOS.
    explicit.map(PathBuf::from)
        .or_else(|| std::env::var_os("PSX_BIOS").filter(|p| !p.is_empty()).map(PathBuf::from))
        .or_else(|| from_dir(&local_data()?.join("AES_Oxide/Emulators/PSX/AruanPSX/bios")))
}
