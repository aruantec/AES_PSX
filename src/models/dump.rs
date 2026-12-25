//! Opt-in original draw capture. No dependency on PGXP, replacements or
//! game IDs. GPU commands have no Z: only accept complete GTE matches.
//! Optional field source data can recover culled faces of validated actors.
use super::{HwOp, HwPrim, Models, PoseHistory, Signature, Vector, hf, import::Skin};
use crate::{
    gte::Gte,
    textures::{self, PngCodec, TextureId, TexturePage, TexturePages},
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{self, Write},
    path::Path,
};

#[derive(Clone, Copy, Default)]
struct Projection {
    local: [i16; 3],
    view: Vector,
}
type Ring = HashMap<(i16, i16), Projection>;
type Corners = [Projection; 4];
pub(crate) struct Trace {
    current: Ring,
    history: [std::sync::Arc<Ring>; 4],
    hits: Vec<(usize, Corners)>,
    pages: TexturePages,
    cooldown: u8,
}

struct Draw {
    prim: HwPrim,
    page: Option<TextureId>,
    corners: Option<Corners>,
}
pub struct ModelFrame {
    draws: Vec<Draw>,
    history: [std::sync::Arc<Ring>; 4],
    images: HashMap<TextureId, TexturePage>,
}

impl Trace {
    pub(crate) fn new(seed: &[u16]) -> Self {
        Self {
            current: Ring::new(),
            history: Default::default(),
            hits: vec![],
            pages: TexturePages::new(seed),
            cooldown: 0,
        }
    }
    pub(crate) fn rotate(&mut self) {
        self.history.rotate_right(1);
        let latest = std::sync::Arc::new(std::mem::take(&mut self.current));
        self.current = std::sync::Arc::try_unwrap(std::mem::replace(&mut self.history[0], latest))
            .unwrap_or_default();
        self.current.clear();
    }
    pub(crate) fn project(&mut self, gte: &Gte) {
        if self.cooldown > 3 || self.current.len() >= 65536 {
            return;
        }
        for (i, &(x, y, px, py)) in gte.sxy_precise.iter().take(3).enumerate() {
            if (px - x as f32).abs() >= 1. || (py - y as f32).abs() >= 1. {
                continue;
            }
            let (local, view) = gte.dump_vertex(i);
            if (1.0..65536.).contains(&view[2]) {
                self.current.insert((x, y), Projection { local, view });
            }
        }
    }
    pub(crate) fn observe(&mut self, index: usize, p: &HwPrim, ox: i32, oy: i32) {
        if self.cooldown != 0 || !polygon(p) || self.hits.len() >= 16384 {
            return;
        }
        let mut points = Corners::default();
        for (i, v) in p.verts[..p.n as usize].iter().enumerate() {
            let key = ((v.x as i32 - ox) as i16, (v.y as i32 - oy) as i16);
            let Some(point) = self.current.get(&key).or_else(|| self.history[0].get(&key)) else {
                return;
            };
            points[i] = *point;
        }
        self.hits.push((index, points));
    }
    pub(crate) fn finish(&mut self, ops: &[HwOp]) -> Option<ModelFrame> {
        let mut frame = ModelFrame {
            draws: vec![],
            history: self.history.clone(),
            images: HashMap::new(),
        };
        let mut hits = self.hits.drain(..).peekable();
        // Keep the original page mirror in draw order even between samples.
        // Screen-space glyphs, lines and sprites are not model geometry.
        for (i, op) in ops.iter().enumerate() {
            let HwOp::Prim(p) = op else {
                self.pages.write(op);
                continue;
            };
            if self.cooldown != 0 || !polygon(p) || frame.draws.len() >= 16384 {
                continue;
            }
            let corners = hits.next_if(|h| h.0 == i).map(|h| h.1);
            // The exporter also tries screen offsets added by the game
            // in software, before the hardware draw offset is applied.
            let page = if p.flags & hf::TEXTURED != 0 {
                let Some(t) = self.pages.lookup(p) else {
                    continue;
                };
                if frame.images.len() >= 64 && !frame.images.contains_key(&t.id) {
                    continue;
                }
                frame.images.entry(t.id).or_insert_with(|| t.clone());
                Some(t.id)
            } else {
                None
            };
            frame.draws.push(Draw {
                prim: *p,
                page,
                corners,
            });
        }
        if frame.draws.is_empty() {
            self.cooldown = self.cooldown.saturating_sub(1);
            None
        } else {
            // Keep the preceding projection frame for delayed ordering tables.
            self.cooldown = 12;
            Some(frame)
        }
    }
}

impl ModelFrame {
    // Some games apply a viewport translation themselves. Infer it only
    // when several distinct faces agree. A candidate must match every
    // corner in one projection batch, never just a nearby screen pixel.
    fn recover_offsets(&mut self, used: &HashSet<usize>) {
        let mut groups = HashMap::new();
        for (i, d) in self.draws.iter().enumerate() {
            if d.corners.is_none() && !used.contains(&i) {
                groups.entry(d.prim.clip).or_insert_with(Vec::new).push(i);
            }
        }
        let mut groups: Vec<_> = groups.into_values().collect();
        groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
        for ids in groups.into_iter().take(4) {
            if ids.len() < 4 {
                continue;
            }
            let mut best = None;
            let mut score = 3;
            for ring in &self.history {
                if ring.len() < 4 {
                    continue;
                }
                let mut candidates = HashSet::new();
                // Bounded voting on widely spaced edges. Score the
                // surviving offsets against the entire draw group.
                for &index in ids.iter().step_by((ids.len() / 24).max(1)).take(24) {
                    let p = &self.draws[index].prim;
                    let a = p.verts[0];
                    let b = p.verts[1];
                    if a.x == b.x && a.y == b.y {
                        continue;
                    }
                    for &(x, y) in ring.keys().take(4096) {
                        let shift = (a.x - x, a.y - y);
                        if ring.contains_key(&(b.x - shift.0, b.y - shift.1))
                            && matched(p, ring, shift).is_some()
                        {
                            candidates.insert(shift);
                            if candidates.len() >= 32 {
                                break;
                            }
                        }
                    }
                    if candidates.len() >= 32 {
                        break;
                    }
                }
                for shift in candidates {
                    let mut distinct = HashSet::new();
                    for &i in &ids {
                        let p = &self.draws[i].prim;
                        if matched(p, ring, shift).is_some() {
                            distinct.insert((
                                p.verts[0].x,
                                p.verts[0].y,
                                p.verts[1].x,
                                p.verts[1].y,
                            ));
                        }
                    }
                    if distinct.len() > score {
                        score = distinct.len();
                        best = Some((ring, shift));
                    }
                }
            }
            if let Some((ring, shift)) = best {
                for i in ids {
                    let draw = &mut self.draws[i];
                    draw.corners = matched(&draw.prim, ring, shift);
                }
            }
        }
    }
}

fn matched(p: &HwPrim, ring: &Ring, (ox, oy): (i16, i16)) -> Option<Corners> {
    let mut points = Corners::default();
    for (i, v) in p.verts[..p.n as usize].iter().enumerate() {
        points[i] = *ring.get(&(v.x - ox, v.y - oy))?;
    }
    Some(points)
}

fn polygon(p: &HwPrim) -> bool {
    matches!(p.n, 3 | 4) && p.flags & (hf::RECT | hf::LINE) == 0
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Material {
    Page(TextureId),
    Color([u8; 3]),
}
impl Material {
    fn name(self) -> String {
        match self {
            Self::Page(id) => id.to_string(),
            Self::Color([r, g, b]) => format!("rgb-{r:02x}{g:02x}{b:02x}"),
        }
    }
}
struct Face {
    xyz: [Vector; 3],
    uv: [[u8; 2]; 3],
    material: Material,
}
fn texcoord(p: &HwPrim, i: usize) -> [u8; 2] {
    let v = p.verts[i];
    std::array::from_fn(|j| {
        let mask = (((p.texwin >> (j * 5)) & 31) * 8) as u8;
        let offset = ((p.texwin >> (10 + j * 5)) * 8) as u8;
        ([v.u, v.v][j] as u8 & !mask) | (offset & mask)
    })
}
fn triangles(n: u8) -> impl Iterator<Item = [usize; 3]> {
    [[0, 1, 2], [2, 1, 3]].into_iter().take((n - 2) as usize)
}

// Index the same 128x128 field page groups as the live replacement matcher.
// Check them against the game's own pose before using *source* indices.
// Enhanced midpoints, custom skins and face replacements never enter an OBJ.
impl Models {
    fn originals(
        &self,
        frame: &ModelFrame,
        poses: &PoseHistory,
        consumed: &mut HashSet<usize>,
    ) -> Vec<(Vec<usize>, Vec<Face>)> {
        let mut groups = HashMap::new();
        for (index, d) in frame.draws.iter().enumerate() {
            let p = &d.prim;
            if d.page.is_none()
                || p.flags & hf::SEMITRANS != 0
                || (p.tpage >> 7) & 3 != 1
                || p.texwin & 1023 != 0
            {
                continue;
            }
            let first = p.verts[0];
            let mut sig: Signature = [0; 9];
            sig[0] = p.n;
            for (i, v) in p.verts[..p.n as usize].iter().enumerate() {
                sig[1 + 2 * i] = (v.u & 127) as u8;
                sig[2 + 2 * i] = (v.v & 127) as u8;
            }
            groups
                .entry((
                    p.tpage,
                    p.clut,
                    first.u & 128,
                    first.v & 128,
                    p.clip,
                    d.page.unwrap(),
                ))
                .or_insert_with(Vec::new)
                .push((index, p, sig));
        }
        let mut actors = BTreeMap::new();
        for ((_, _, u, v, _, page), group) in groups {
            if group.len() < 6 {
                continue;
            }
            let keys: HashSet<_> = group.iter().map(|g| g.2).collect();
            let mut scores = HashMap::new();
            for key in &keys {
                if let Some(parts) = self.by_uv.get(key) {
                    for &id in parts {
                        *scores.entry(id).or_insert(0usize) += 1;
                    }
                }
            }
            let Some(&max) = scores.values().max() else {
                continue;
            };
            if max < 4 || 2 * max < keys.len() {
                continue;
            }
            let mut ids: Vec<_> = scores
                .into_iter()
                .filter(|x| x.1 == max)
                .map(|x| x.0)
                .collect();
            ids.sort_unstable();
            for id in ids.into_iter().take(8) {
                let part = &self.parts[id];
                let Some((actor, _, _)) =
                    Skin::fit_pose(&[false; 64], &[(part, &group, part)], poses)
                else {
                    continue;
                };
                let mut faces = Vec::new();
                for &(sig, indices) in &part.source {
                    for tri in triangles(sig[0]) {
                        let [a, b, c] =
                            tri.map(|k| actor.original_point(&part.vertices[indices[k] as usize]));
                        let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                            continue;
                        };
                        faces.push(Face {
                            xyz: [a, b, c],
                            uv: tri.map(|k| [u as u8 | sig[1 + 2 * k], v as u8 | sig[2 + 2 * k]]),
                            material: Material::Page(page),
                        });
                    }
                }
                if !faces.is_empty() {
                    let entry = actors
                        .entry(std::ptr::from_ref(actor))
                        .or_insert_with(BTreeMap::new);
                    entry.entry(id).or_insert(faces);
                    consumed.extend(group.iter().map(|g| g.0));
                    break;
                }
            }
        }
        actors
            .into_values()
            .map(|parts| {
                (
                    parts.keys().copied().collect(),
                    parts.into_values().flatten().collect(),
                )
            })
            .collect()
    }
}

// The exporter belongs to a background worker, one per game. Capture new
// surface detail, not every frame of a walk cycle or every palette change.
#[derive(Default)]
pub struct Exporter {
    models: Option<Models>,
    seen: HashSet<[u8; 16]>,
    written: usize,
}

impl Exporter {
    pub fn new(root: &Path) -> Self {
        Self {
            models: Models::load(&root.join("replacements/models.psxm")).ok(),
            ..Self::default()
        }
    }

    pub fn save(
        &mut self,
        root: &Path,
        codec: &impl PngCodec,
        mut frame: ModelFrame,
        poses: &PoseHistory,
    ) -> io::Result<usize> {
        let start = self.written;
        let mut used = HashSet::new();
        if let Some(models) = &self.models
            && !poses.is_empty()
        {
            for (ids, faces) in models.originals(&frame, poses, &mut used) {
                let key = ids
                    .iter()
                    .map(|id| format!("{id:04}"))
                    .collect::<Vec<_>>()
                    .join("-");
                let digest = hash(format!("field-{key}").as_bytes());
                if !self.seen.contains(&digest) {
                    self.write(root, codec, &frame, &format!("field-{key}"), &faces, false)?;
                    self.seen.insert(digest);
                }
            }
        }
        frame.recover_offsets(&used);
        let mut faces = Vec::new();
        let mut keys = Vec::new();
        for (index, d) in frame.draws.iter().enumerate() {
            let Some(points) = d.corners else { continue };
            if used.contains(&index) {
                continue;
            }
            let p = &d.prim;
            let flat = p.verts[0];
            let material = d
                .page
                .map(Material::Page)
                .unwrap_or(Material::Color([flat.r, flat.g, flat.b]));
            for tri in triangles(p.n) {
                let xyz = tri.map(|k| points[k].view);
                if xyz[0] == xyz[1] || xyz[1] == xyz[2] || xyz[0] == xyz[2] {
                    continue;
                }
                let uv = tri.map(|k| texcoord(p, k));
                let mut sig = [0u8; 25];
                sig[0] = d.page.is_some() as u8;
                for (i, k) in tri.into_iter().enumerate() {
                    let off = 1 + 8 * i;
                    for (dst, value) in sig[off..off + 6].chunks_exact_mut(2).zip(points[k].local) {
                        dst.copy_from_slice(&value.to_le_bytes());
                    }
                    sig[off + 6..off + 8].copy_from_slice(&uv[i]);
                }
                keys.push(hash(&sig));
                faces.push(Face { xyz, uv, material });
            }
        }
        if !faces.is_empty() {
            keys.sort_unstable();
            keys.dedup();
            let fresh = keys.iter().filter(|k| !self.seen.contains(*k)).count();
            if fresh > 0 && (fresh >= 6 || fresh * 20 >= keys.len()) {
                let id = u128::from_le_bytes(hash(keys.as_flattened()));
                self.write(
                    root,
                    codec,
                    &frame,
                    &format!("scene-{id:032x}"),
                    &faces,
                    true,
                )?;
                if self.seen.len() > 262144 {
                    self.seen.clear()
                }
                self.seen.extend(keys);
            }
        }
        Ok(self.written - start)
    }

    fn write(
        &mut self,
        root: &Path,
        codec: &impl PngCodec,
        frame: &ModelFrame,
        name: &str,
        faces: &[Face],
        split: bool,
    ) -> io::Result<()> {
        let dir = root.join("dump/models");
        let obj = dir.join(format!("{name}.obj"));
        if obj.try_exists()? {
            return Ok(());
        }
        if self.written >= 256 {
            return Err(io::Error::other(
                "Model capture limit reached (256). Reopen the game for more.",
            ));
        }
        fs::create_dir_all(&dir)?;
        let mut materials = HashSet::new();
        let mut mtl = Vec::new();
        for f in faces {
            if !materials.insert(f.material) {
                continue;
            }
            writeln!(mtl, "newmtl {}", f.material.name())?;
            match f.material {
                Material::Page(id) => {
                    let png = format!("{id}.png");
                    textures::dump(
                        codec,
                        &root.join("dump").join(&png),
                        frame.images[&id].clone(),
                    )
                    .map_err(io::Error::other)?;
                    writeln!(mtl, "Kd 1 1 1\nmap_Kd ../{png}")?;
                }
                Material::Color(rgb) => {
                    let [r, g, b] = rgb.map(|c| c as f32 / 255.);
                    writeln!(mtl, "Kd {r:.5} {g:.5} {b:.5}")?;
                }
            }
        }
        let mut data = Vec::new();
        writeln!(
            data,
            "# AruanPSX original geometry, current pose, Y up\nmtllib {name}.mtl"
        )?;
        write_obj(&mut data, faces, split)?;
        let material = dir.join(format!("{name}.mtl"));
        let new_material = create(&material, &mtl)?;
        if !new_material && fs::read(&material)? != mtl {
            return Err(io::Error::other("Existing model material differs"));
        }
        if create(&obj, &data)? {
            self.written += 1;
        }
        Ok(())
    }
}

fn hash(data: &[u8]) -> [u8; 16] {
    Sha256::digest(data)[..16].try_into().unwrap()
}

fn create(path: &Path, data: &[u8]) -> io::Result<bool> {
    let mut file = match fs::File::create_new(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Ok(false),
        Err(e) => return Err(e),
    };
    if let Err(e) = file.write_all(data) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(e);
    }
    Ok(true)
}

fn find(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn write_obj(out: &mut Vec<u8>, faces: &[Face], split: bool) -> io::Result<()> {
    // Weld matching camera-space positions across UVs, keeping disconnected
    // characters and props selectable in a single scene snapshot.
    let mut vertices = HashMap::new();
    let mut parents = Vec::new();
    let mut order = Vec::new();
    let mut coords = HashMap::new();
    let mut center = [0.; 3];
    for f in faces {
        for p in f.xyz {
            for j in 0..3 {
                center[j] += p[j] as f64;
            }
        }
    }
    let center = center.map(|x| (x / (3 * faces.len()) as f64) as f32);
    for f in faces {
        let mut ids = [0; 3];
        let mut tex = [0; 3];
        for i in 0..3 {
            let p = f.xyz[i];
            let key = p.map(|x| (x * 4096.).round() as i64);
            let next = vertices.len();
            ids[i] = *vertices.entry(key).or_insert(next);
            if ids[i] == next {
                parents.push(next);
                writeln!(
                    out,
                    "v {:.5} {:.5} {:.5}",
                    p[0] - center[0],
                    center[1] - p[1],
                    center[2] - p[2]
                )?;
            }
            let next = coords.len() + 1;
            tex[i] = *coords.entry(f.uv[i]).or_insert(next);
            if tex[i] == next {
                let [u, v] = f.uv[i].map(|x| (x as f32 + 0.5) / 256.);
                writeln!(out, "vt {u:.7} {:.7}", 1. - v)?;
            }
        }
        let root = find(&mut parents, ids[0]);
        for id in &ids[1..] {
            let k = find(&mut parents, *id);
            parents[k] = root;
        }
        order.push((ids, tex, f.material));
    }
    let mut objects = BTreeMap::new();
    for (ids, tex, m) in order {
        let key = if split { find(&mut parents, ids[0]) } else { 0 };
        objects
            .entry(key)
            .or_insert_with(Vec::new)
            .push((ids, tex, m));
    }
    for (i, group) in objects.values().enumerate() {
        writeln!(out, "o mesh_{i:04}")?;
        let mut previous = None;
        for &(ids, [u, v, w], m) in group {
            if previous != Some(m) {
                writeln!(out, "usemtl {}", m.name())?;
                previous = Some(m);
            }
            let [a, b, c] = ids.map(|x| x + 1);
            writeln!(out, "f {a}/{u} {b}/{v} {c}/{w}")?;
        }
    }
    Ok(())
}
