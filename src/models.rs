//! Optional curved meshes for hardware replay. The guest still skins, culls,
//! sorts and lights the original faces. Recover each visible rigid part's
//! projection from matching corners, then project its extra object-space
//! vertices. Never feed these vertices back to the PSX or serialize them.
use crate::gpu::{HwOp, HwPrim, hw_flags as hf};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, Read},
    path::Path,
};

mod cast;
pub mod dump;
mod import;
pub use cast::ProjectedMesh;
pub use import::{PoseHistory, Sample, field_poses};
use sha2::{Digest, Sha256};

type Point = [f32; 2];
type Vector = [f32; 3];
type Signature = [u8; 9];
type Edge = [(i16, i16); 2];

/// Midpoint order for PSX triangle strips. The quad diagonal is shared.
pub const EDGES: [(usize, usize); 5] = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 2)];
// Tessellate a quadratic triangular patch on a quarter-step lattice.
// E.g. 0..4 in the first row, 5..8 in the second, and 14 at the tip.
// Evaluate the packed curvature rather than linearly splitting flat faces.
pub const GRID: &[[usize; 3]; 15] = &[
    [4, 0, 0],
    [3, 1, 0],
    [2, 2, 0],
    [1, 3, 0],
    [0, 4, 0],
    [3, 0, 1],
    [2, 1, 1],
    [1, 2, 1],
    [0, 3, 1],
    [2, 0, 2],
    [1, 1, 2],
    [0, 2, 2],
    [1, 0, 3],
    [0, 1, 3],
    [0, 0, 4],
];
pub const TRI: &[u32] = &[
    0, 1, 5, 1, 6, 5, 1, 2, 6, 2, 7, 6, 2, 3, 7, 3, 8, 7, 3, 4, 8, 5, 6, 9, 6, 10, 9, 6, 7, 10, 7,
    11, 10, 7, 8, 11, 9, 10, 12, 10, 13, 12, 10, 11, 13, 12, 13, 14,
];
pub const QUAD: [u32; 96] = {
    let mut idx = [0; 96];
    let mut i = 0;
    while i < 48 {
        idx[i] = TRI[i];
        idx[i + 48] = TRI[i] + 15;
        i += 1;
    }
    idx
};

/// Geometry and texture coordinates are sampled at the same parameters.
/// Positions take a curved path through the model's 3D edge samples.
pub fn surface(corners: [Point; 3], mid: [Point; 3], t: [usize; 3]) -> Point {
    let [a, b, c] = t.map(|x| x as f32 * 0.25);
    std::array::from_fn(|k| {
        let [x, y, z] = corners.map(|p| p[k]);
        let [ab, bc, ca] = mid.map(|p| p[k]);
        a * x
            + b * y
            + c * z
            + 4. * (a * b * (ab - 0.5 * (x + y))
                + b * c * (bc - 0.5 * (y + z))
                + c * a * (ca - 0.5 * (z + x)))
    })
}

#[derive(Default)]
pub struct Frame {
    pub imports: HashMap<usize, (usize, ProjectedMesh)>,
    /// One projected vertex (screen X, Y, material gain) per body grid sample.
    pub body: HashMap<usize, Vec<[f32; 3]>>,
    pub hidden: HashSet<usize>,
    pub attachments: HashMap<usize, ProjectedMesh>,
    pub reshape: HashMap<usize, [Point; 4]>,
    pub patches: HashMap<usize, [Point; 5]>,
}

struct Vertex {
    position: Vector,
    bone: u8,
}

struct Part {
    skin: Option<usize>,
    actor: Option<cast::Binding>,
    source: Vec<(Signature, [u16; 4])>,
    rigid: HashMap<Signature, Option<u8>>,
    vertices: Vec<Vertex>,
    faces: HashMap<Signature, Option<[u16; 9]>>,
}

pub struct Models {
    imports: Vec<import::Skin>,
    digest: [u8; 32],
    started: std::time::Instant,
    parts: Vec<Part>,
    by_uv: HashMap<Signature, Vec<usize>>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Invalid PSX mesh pack")
}

impl Models {
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(32 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 32 * 1024 * 1024 {
            return Err(invalid());
        }
        Self::parse(&bytes)
    }

    fn parse(mut src: &[u8]) -> io::Result<Self> {
        fn take<const N: usize>(src: &mut &[u8]) -> io::Result<[u8; N]> {
            let (head, rest) = src.split_first_chunk::<N>().ok_or_else(invalid)?;
            *src = rest;
            Ok(*head)
        }
        let digest = Sha256::digest(src).into();
        if &take::<8>(&mut src)? != b"APSMESH1" {
            return Err(invalid());
        }
        let count = u32::from_le_bytes(take(&mut src)?) as usize;
        if !(1..=4096).contains(&count) {
            return Err(invalid());
        }
        let mut by_uv = HashMap::<_, Vec<_>>::new();
        let mut parts = Vec::with_capacity(count);
        for id in 0..count {
            let nv = u16::from_le_bytes(take(&mut src)?) as usize;
            let nf = u16::from_le_bytes(take(&mut src)?) as usize;
            if nv < 3 || nf == 0 || src.len() < nv * 13 + nf * 27 {
                return Err(invalid());
            }
            let mut vertices = Vec::with_capacity(nv);
            for _ in 0..nv {
                let mut position = [0.; 3];
                for v in &mut position {
                    *v = f32::from_le_bytes(take(&mut src)?);
                    if !v.is_finite() || v.abs() > 65536. {
                        return Err(invalid());
                    }
                }
                vertices.push(Vertex {
                    position,
                    bone: take::<1>(&mut src)?[0],
                });
            }
            let mut faces = HashMap::with_capacity(nf);
            let mut rigid = HashMap::new();
            let mut source = Vec::with_capacity(nf);
            for _ in 0..nf {
                let key = take::<9>(&mut src)?;
                if !matches!(key[0], 3 | 4) {
                    return Err(invalid());
                }
                let mut indices = [0; 9];
                for (i, index) in indices.iter_mut().enumerate() {
                    *index = u16::from_le_bytes(take(&mut src)?);
                    if *index as usize >= nv && !(i >= 4 && *index == u16::MAX) {
                        return Err(invalid());
                    }
                }
                source.push((key, [indices[0], indices[1], indices[2], indices[3]]));
                let bone = vertices[indices[0] as usize].bone;
                let shared = indices[..key[0] as usize]
                    .iter()
                    .all(|&j| vertices[j as usize].bone == bone)
                    .then_some(bone);
                rigid
                    .entry(key)
                    .and_modify(|b| {
                        if *b != shared {
                            *b = None
                        }
                    })
                    .or_insert(shared);
                // A mirrored/reused UV polygon doesn't identify one location.
                if faces.insert(key, Some(indices)).is_some() {
                    faces.insert(key, None);
                } else {
                    by_uv.entry(key).or_default().push(id);
                }
            }
            parts.push(Part {
                vertices,
                faces,
                rigid,
                skin: None,
                actor: None,
                source,
            });
        }
        if !src.is_empty() {
            return Err(invalid());
        }
        Ok(Self {
            imports: Vec::new(),
            parts,
            by_uv,
            digest,
            started: std::time::Instant::now(),
        })
    }

    pub fn project(&self, ops: &[HwOp]) -> Frame {
        self.project_with_pose(ops, &[])
    }

    pub fn project_with_pose(&self, ops: &[HwOp], poses: &[std::sync::Arc<Vec<Sample>>]) -> Frame {
        let mut actors = HashMap::<_, Vec<_>>::new();
        let mut frame = Frame::default();
        let mut groups = HashMap::<_, Vec<_>>::new();
        for (index, op) in ops.iter().enumerate() {
            let HwOp::Prim(p) = op else { continue };
            if p.flags & (hf::TEXTURED | hf::RECT | hf::LINE | hf::SEMITRANS) != hf::TEXTURED
                || !matches!(p.n, 3 | 4)
                || (p.tpage >> 7) & 3 != 1
                || p.texwin & 1023 != 0
            {
                continue;
            }
            let mut uv = [0; 9];
            uv[0] = p.n;
            for (i, v) in p.verts[..p.n as usize].iter().enumerate() {
                uv[1 + 2 * i] = (v.u & 127) as u8;
                uv[2 + 2 * i] = (v.v & 127) as u8;
            }
            let first = p.verts[0];
            groups
                .entry((p.tpage, p.clut, first.u >> 7, first.v >> 7, p.clip))
                .or_default()
                .push((index, p, uv));
        }
        let time = self.started.elapsed().as_secs_f32();
        for group in groups.values() {
            if group.len() < 4 {
                continue;
            }
            let mut scores = vec![0u32; self.parts.len()];
            let mut unique = HashSet::new();
            for (_, _, uv) in group {
                if unique.insert(*uv)
                    && let Some(ids) = self.by_uv.get(uv)
                {
                    for &id in ids {
                        scores[id] += 1;
                    }
                }
            }
            let Some((id, &score)) = scores.iter().enumerate().max_by_key(|&(_, v)| v) else {
                continue;
            };
            if score < 4 || (score as usize) * 2 < unique.len() {
                continue;
            }
            // Several costumes share one page. Give an imported candidate
            // the opportunity to prove the tie using its pose. Retain the
            // original winner for the fallback path.
            let original = &self.parts[id];
            let part = if !poses.is_empty() && !self.imports.is_empty() {
                scores
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(i, &v)| {
                        (v == score && self.parts[i].skin.is_some()).then_some(&self.parts[i])
                    })
                    .unwrap_or(original)
            } else {
                original
            };
            if !poses.is_empty()
                && let Some(slot) = part.skin
            {
                actors.entry((slot, group[0].1.clip)).or_default().push((
                    part,
                    group.as_slice(),
                    original,
                ));
            } else {
                part.refine(group, &mut frame, time);
            }
        }
        for ((slot, _), groups) in actors {
            if !self.imports[slot].project(&groups, poses, &mut frame) {
                for (_, group, part) in groups {
                    part.refine(group, &mut frame, time);
                }
            }
        }
        frame
    }
}

fn sub3(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
fn midpoint(a: Point, b: Point) -> Point {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}
fn length(a: Point) -> f32 {
    a[0].hypot(a[1])
}
fn screen(p: &HwPrim, i: usize) -> Point {
    [p.verts[i].xf, p.verts[i].yf]
}
fn edge(p: &HwPrim, a: usize, b: usize) -> Edge {
    let mut e = [a, b].map(|i| (p.verts[i].x, p.verts[i].y));
    e.sort_unstable();
    e
}

// Least squares local projection. Retain the anchors for rigid attachments.
struct Fit([[f32; 2]; 3], Vector, Point);
impl Fit {
    fn new(samples: &[(Vector, Point)]) -> Option<Self> {
        let n = samples.len() as f32;
        if n < 4. {
            return None;
        }
        let center: Vector =
            std::array::from_fn(|i| samples.iter().map(|s| s.0[i]).sum::<f32>() / n);
        let origin: Point =
            std::array::from_fn(|i| samples.iter().map(|s| s.1[i]).sum::<f32>() / n);
        let mut m = [[0f32; 5]; 3];
        let mut variance = 0.;
        for &(v, p) in samples {
            let x = sub3(v, center);
            let y = sub(p, origin);
            variance += y[0] * y[0] + y[1] * y[1];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += x[i] * x[j];
                }
                for j in 0..2 {
                    m[i][3 + j] += x[i] * y[j];
                }
            }
        }
        let damping = (m[0][0] + m[1][1] + m[2][2]) * 0.0007 + 0.001;
        for i in 0..3 {
            m[i][i] += damping;
        }
        for i in 0..3 {
            let scale = m[i][i];
            if scale <= 0. {
                return None;
            }
            for v in &mut m[i] {
                *v /= scale;
            }
            let pivot = m[i];
            for (j, row) in m.iter_mut().enumerate() {
                if i == j {
                    continue;
                }
                let c = row[i];
                for k in 0..5 {
                    row[k] -= c * pivot[k];
                }
            }
        }
        let fit = Self(m.map(|r| [r[3], r[4]]), center, origin);
        let error = samples
            .iter()
            .map(|&(v, p)| {
                let d = sub(sub(p, origin), fit.delta(sub3(v, center)));
                d[0] * d[0] + d[1] * d[1]
            })
            .sum::<f32>();
        // Bad correspondence, overlapping instances or extreme foreshortening.
        (error <= 0.45 * n + 0.025 * variance).then_some(fit)
    }
    fn delta(&self, d: Vector) -> Point {
        std::array::from_fn(|i| self.0[0][i] * d[0] + self.0[1][i] * d[1] + self.0[2][i] * d[2])
    }
}
impl Part {
    fn refine(&self, group: &[(usize, &HwPrim, Signature)], frame: &mut Frame, time: f32) {
        let mut points = vec![None; self.vertices.len()];
        let mut matched = Vec::new();
        let mut blocked = HashSet::new();
        let mut limits = HashMap::<Edge, f32>::new();
        for &(at, p, uv) in group {
            let ids = self.faces.get(&uv).copied().flatten();
            let count = if p.n == 3 { 3 } else { 5 };
            for &(a, b) in &EDGES[..count] {
                let key = edge(p, a, b);
                if ids.is_none() {
                    blocked.insert(key);
                    continue;
                }
                let d = sub(screen(p, b), screen(p, a));
                let span = length(d);
                let mut limit = (span * 0.14).min(3.0);
                // Protect thin triangles against inversions at grazing angles.
                for c in 0..p.n as usize {
                    if c == a
                        || c == b
                        || (a == 0 || b == 0) && c == 3
                        || (a == 3 || b == 3) && c == 0
                    {
                        continue;
                    }
                    let r = sub(screen(p, c), screen(p, a));
                    let height = (d[0] * r[1] - d[1] * r[0]).abs() / span.max(0.001);
                    limit = limit.min(height * 0.21);
                }
                limits
                    .entry(key)
                    .and_modify(|l| *l = l.min(limit))
                    .or_insert(limit);
            }
            let Some(ids) = ids else { continue };
            for (i, &id) in ids[..p.n as usize].iter().enumerate() {
                let sample = screen(p, i);
                let entry = &mut points[id as usize];
                if let Some(old) = *entry {
                    if length(sub(old, sample)) > 1.5 {
                        *entry = Some([f32::NAN; 2]);
                    }
                } else {
                    *entry = Some(sample);
                }
            }
            matched.push((at, p, ids, count));
        }
        let mut bones = HashMap::<u8, Vec<_>>::new();
        for (pt, v) in points.into_iter().zip(&self.vertices) {
            if let Some(point) = pt
                && point[0].is_finite()
            {
                bones.entry(v.bone).or_default().push((v.position, point));
            }
        }
        let fits: HashMap<_, _> = bones
            .iter()
            .filter_map(|(&k, v)| Fit::new(v).map(|f| (k, f)))
            .collect();
        if fits.is_empty() {
            return;
        }
        let mut bends = HashMap::<Edge, Point>::new();
        for &(_, p, ids, count) in &matched {
            for (i, &(a, b)) in EDGES[..count].iter().enumerate() {
                let key = edge(p, a, b);
                if blocked.contains(&key) {
                    continue;
                }
                let va = &self.vertices[ids[a] as usize];
                let vb = &self.vertices[ids[b] as usize];
                let Some(mid) = self.vertices.get(ids[4 + i] as usize) else {
                    blocked.insert(key);
                    continue;
                };
                let Some(fit) = fits.get(&mid.bone) else {
                    continue;
                };
                let d = sub3(
                    mid.position,
                    std::array::from_fn(|k| (va.position[k] + vb.position[k]) * 0.5),
                );
                let delta = fit.delta(d);
                // Compensate for angular loss between the four samples of an arc.
                let gain = (limits[&key] / length(delta).max(0.0001)).min(1.12);
                let offset = delta.map(|v| v * gain);
                if let Some(old) = bends.insert(key, offset)
                    && length(sub(old, offset)) > 0.01
                {
                    blocked.insert(key);
                }
            }
        }
        // Both sides use one displacement even across a UV seam. Skip flat
        // polygons when subdivision would produce exactly the same pixels.
        for (at, p, _, count) in matched {
            let mut patch = [[0.; 2]; 5];
            let mut curved = false;
            for (i, &(a, b)) in EDGES[..count].iter().enumerate() {
                let key = edge(p, a, b);
                let mut m = midpoint(screen(p, a), screen(p, b));
                if !blocked.contains(&key)
                    && let Some(d) = bends.get(&key)
                    && length(*d) > 0.005
                {
                    m[0] += d[0];
                    m[1] += d[1];
                    curved = true;
                }
                patch[i] = m;
            }
            if curved {
                frame.patches.insert(at, patch);
            }
        }
        if let Some(actor) = &self.actor {
            actor.apply(self, group, &fits, &bones, frame, time);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_bone_preserves_offset_and_ignores_translation() {
        let points = [
            [0., 0., 0.],
            [8., 0., 0.],
            [0., 8., 0.],
            [0., 0., 8.],
            [2., 4., 5.],
        ];
        let samples = points.map(|[x, y, z]| ([x, y, z], [100. + 2. * x - y, 50. + z]));
        let d = Fit::new(&samples).unwrap().delta([1., 0., -1.]);
        assert!((d[0] - 2.).abs() < 0.02 && (d[1] + 1.).abs() < 0.02);
    }
    #[test]
    fn curved_edge_is_identical_in_reverse() {
        let c = [[0., 0.], [8., 0.], [0., 8.]];
        let m = [[4., -1.], [4., 4.], [0., 4.]];
        assert_eq!(surface(c, m, [3, 1, 0]), [2., -0.75]);
        assert_eq!(
            surface([c[1], c[0], c[2]], [m[0], m[2], m[1]], [1, 3, 0]),
            [2., -0.75]
        );
        assert!(QUAD.iter().all(|i| *i < 30));
    }
    #[test]
    fn malformed_mesh_is_rejected() {
        assert!(Models::parse(b"APSMESH1\x01\x00\x00\x00\x04\x00\x02\x00").is_err());
    }
}
