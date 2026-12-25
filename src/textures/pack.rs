//! Per-game PNG packs. File operations, decoding and encoding happen only
//! on a bounded worker. The frontend provides its existing PNG codec.
use super::{TextureId, TexturePage, tiles};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, SyncSender},
    time::{Duration, Instant, SystemTime},
};

pub struct Replacement {
    pub side: u32,
    pub rgba: Vec<u8>,
}

pub trait PngCodec: Send + 'static {
    fn encode(&self, rgba: &[u8]) -> Result<Vec<u8>, String>;
    fn decode(&self, path: &Path) -> Result<Replacement, String>;
}

pub enum Update {
    Dumped,
    Replace(TextureId, Replacement),
    Remove(TextureId),
    Error(Option<TextureId>, String),
}

type Stamp = (SystemTime, u64);
enum Job {
    Dump(TexturePage),
    Check(TexturePage, Option<Stamp>),
}
enum Reply {
    LibraryError(String),
    Dump(TextureId, Result<bool, String>),
    Check(TextureId, Option<Stamp>, Result<Option<Replacement>, String>),
}

pub(crate) fn dump(codec: &impl PngCodec, path: &Path, page: TexturePage) -> Result<bool, String> {
    if path.exists() { return Ok(false); }
    let image = codec.encode(&page.rgba())?;
    let mut file = match fs::OpenOptions::new().create_new(true).write(true).open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Ok(false),
        Err(e) => return Err(e.to_string()),
    };
    if let Err(e) = file.write_all(&image) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(e.to_string());
    }
    Ok(true)
}

fn check(codec: &impl PngCodec, path: &Path, old: Option<Stamp>) -> Result<Option<(Stamp,Replacement)>, String> {
    let m = fs::metadata(path).map_err(|e| e.to_string())?;
    let stamp = (m.modified().map_err(|e| e.to_string())?,m.len());
    if Some(stamp) == old { return Ok(None); }
    let image = codec.decode(path)?;
    if TexturePage::replacement_scale(image.side, image.side).is_none()
        || image.rgba.len() != image.side as usize * image.side as usize * 4 {
        return Err("Invalid replacement dimensions".into());
    }
    Ok(Some((stamp,image)))
}

/// Keep both directions bounded even when a game streams animated pages.
pub struct Pack {
    jobs: SyncSender<Job>,
    replies: Receiver<Reply>,
    dumps: HashSet<TextureId>,
    checks: HashMap<TextureId, (Instant, Option<Stamp>)>,
    pending: HashSet<TextureId>,
}

impl Pack {
    pub fn new(root: PathBuf, codec: impl PngCodec) -> io::Result<Self> {
        let (jobs, rx) = mpsc::sync_channel(48);
        let (tx, replies) = mpsc::sync_channel(4);
        std::thread::Builder::new().name("PSX texture pack".into()).spawn(move || {
            let dumps = root.join("dump");
            let replacements = root.join("replacements");
            for dir in [&dumps, &replacements] {
                if let Err(err) = fs::create_dir_all(dir) {
                    // Requests below report errors to the overlay.
                    eprintln!("PSX textures: {err}");
                }
            }
            // Opt in per pack at session start. Exact PNGs always win and
            // remain hot reloadable. A zero length is never a valid PNG.
            let tile_stamp = (SystemTime::UNIX_EPOCH, 0);
            let mut atlas = match tiles::Library::open(&replacements.join(tiles::FILE_NAME)) {
                Ok(lib) => Some(lib),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => { let _ = tx.send(Reply::LibraryError(e.to_string())); None }
            };
            while let Ok(job) = rx.recv() {
                let reply = match job {
                    Job::Dump(page) => {
                        let path = dumps.join(format!("{}.png",page.id));
                        Reply::Dump(page.id, dump(&codec,&path,page))
                    }
                    Job::Check(page,old) => {
                        let id = page.id;
                        let path = replacements.join(format!("{id}.png"));
                        match (path.try_exists(), &mut atlas) {
                            (Ok(false), Some(_)) if old == Some(tile_stamp) =>
                                Reply::Check(id,old,Ok(None)),
                            (Ok(false), Some(lib)) => {
                                match lib.render(&page.rgba()) {
                                    Ok(Some(rgba)) => Reply::Check(id, Some(tile_stamp), Ok(Some(Replacement { side:512, rgba }))),
                                    Ok(None) => Reply::Check(id, None, Ok(None)),
                                    Err(e) => Reply::Check(id,None,Err(e.to_string())),
                                }
                            }
                            (Ok(false), None) => Reply::Check(id,None,Ok(None)),
                            (Err(e), _) => Reply::Check(id,None,Err(e.to_string())),
                            (Ok(true), _) => match check(&codec,&path,old) {
                                Ok(Some((stamp,image))) => Reply::Check(id,Some(stamp),Ok(Some(image))),
                                Ok(None) => Reply::Check(id,old,Ok(None)),
                                Err(e) => Reply::Check(id,None,Err(format!("{id}.png: {e}"))),
                            },
                        }
                    }
                };
                if tx.send(reply).is_err() { break; }
            }
        })?;
        Ok(Self { jobs, replies, dumps: HashSet::new(), checks: HashMap::new(), pending: HashSet::new() })
    }

    /// Requests are retried on subsequent draws if the queue fills.
    pub fn observe(&mut self, page: &TexturePage, replace: bool, dump: bool, now: Instant) {
        let id = page.id;
        if replace && !self.pending.contains(&id) {
            let old = self.checks.get(&id);
            if old.is_none_or(|(last,_)| now.saturating_duration_since(*last) >= Duration::from_secs(1))
                && self.jobs.try_send(Job::Check(page.clone(),old.and_then(|v| v.1))).is_ok() {
                self.pending.insert(id);
            }
        }
        if self.dumps.len() >= 16384 { self.dumps.clear(); }
        if dump && !self.dumps.contains(&id) && self.jobs.try_send(Job::Dump(page.clone())).is_ok() {
            self.dumps.insert(id);
        }
    }

    /// Forget the stamp when the renderer evicts a texture from its GPU cache.
    pub fn evict(&mut self, id: TextureId) { self.checks.remove(&id); }

    pub fn poll(&mut self) -> Option<Update> {
        while let Ok(reply) = self.replies.try_recv() {
            match reply {
                Reply::LibraryError(e) => return Some(Update::Error(None, e)),
                Reply::Dump(id, result) => match result {
                    Ok(true) => return Some(Update::Dumped),
                    Ok(false) => {}
                    Err(e) => {
                        self.dumps.remove(&id);
                        return Some(Update::Error(None, e));
                    }
                }
                Reply::Check(id, stamp, result) => {
                    self.pending.remove(&id);
                    if self.checks.len() >= 8192 { self.checks.retain(|_, v| v.1.is_some()); }
                    let prior = self.checks.insert(id,(Instant::now(),stamp)).and_then(|v| v.1);
                    match result {
                        Err(e) => return Some(Update::Error(Some(id), e)),
                        Ok(Some(image)) => return Some(Update::Replace(id,image)),
                        Ok(None) if prior.is_some() && stamp.is_none() => return Some(Update::Remove(id)),
                        Ok(None) => {}
                    }
                }
            }
        }
        None
    }
}
