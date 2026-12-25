//! Retarget the game's own GTE transforms to optional field skins.
//! No idle tracks, hard-coded RAM addresses, or edits to the emulated ordering table.
use super::*;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Sample {
    bones: [Matrix; 64],
    count: usize,
    focal: u16,
}
pub type PoseHistory = Vec<Arc<Vec<Sample>>>;
type Group<'a> = (&'a Part, &'a [(usize, &'a HwPrim, Signature)], &'a Part);
const MAX_PROJECTION: f32 = 131071. / 65536.;
type Matrix = ([i16; 9], [i32; 3]);

/// Field actors retain 64-byte bone records even when the game skips
/// animation evaluation. Identify the shared parent chain by layout, never
/// by an absolute pointer. Only copy validated camera-space transforms.
pub fn field_poses(ram: &[u8], focal: u16) -> Vec<Sample> {
    const CHAIN: [u16; 6] = [0, 1, 1, 2, 2, 2];
    const STRIDE: usize = 64;
    let mut result = Vec::new();
    if ram.len() < 24 * STRIDE {
        return result;
    }
    for (i, word) in ram.chunks_exact(4).enumerate().skip(27) {
        if word[0] != 1 || word[1] != 0 {
            continue;
        }
        let at = i * 4 - 108;
        let data = &ram[at..];
        if data.len() < 24 * STRIDE {
            break;
        }
        if !CHAIN.iter().enumerate().all(|(j, &parent)| {
            let k = j * STRIDE + 44;
            data[k..k + 2] == parent.to_le_bytes()
        }) {
            continue;
        }
        let mut bones = [([0; 9], [0; 3]); 64];
        let mut count = 0;
        for (j, chunk) in data.chunks_exact(STRIDE).take(64).enumerate() {
            let rot: [i16; 9] =
                std::array::from_fn(|i| i16::from_le_bytes([chunk[i * 2], chunk[i * 2 + 1]]));
            let t: [i32; 3] = std::array::from_fn(|i| {
                i32::from_le_bytes(chunk[20 + 4 * i..24 + 4 * i].try_into().unwrap())
            });
            if !rot.chunks_exact(3).all(|row| {
                let sq = row.iter().map(|&x| (x as i64) * (x as i64)).sum::<i64>();
                (14500000..=19000000).contains(&sq)
            }) || t.iter().any(|x| x.unsigned_abs() > 65535)
                || t[2] <= 0
                || (j > 0 && distance(t.map(|x| x as f32), bones[0].1.map(|x| x as f32)) > 400.)
            {
                break;
            }
            bones[j] = (rot, t);
            count += 1;
        }
        if count >= 24 && bones[2].1 == bones[3].1 {
            result.push(Sample {
                bones,
                count,
                focal,
            });
            if result.len() == 32 {
                break;
            }
        }
    }
    result
}

impl Sample {
    pub(super) fn original_point(&self, v: &Vertex) -> Option<Vector> {
        Some(transform(*self.bones[..self.count].get(v.bone as usize)?, v.position))
    }
}

struct Corner {
    uv: Point,
    weights: Vec<(usize, f32, Vector)>,
}
pub(super) struct Skin {
    triangles: Vec<[Corner; 3]>,
    required: [bool; 64],
    atlas: usize,
}

impl Models {
    pub fn load_imports(&mut self, path: &Path) -> io::Result<()> {
        const LIMIT: u64 = 8 * 1024 * 1024;
        let mut bytes = Vec::new();
        File::open(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > LIMIT || !bytes.starts_with(b"APSRIG01") {
            return Err(invalid());
        }
        let mut src = &bytes[8..];
        let mut skins = Vec::new();
        for slot in 0..2 {
            skins.push(Skin::read(&mut src, 0, |page| {
                if page / 2 != slot {
                    return Err(invalid());
                }
                Ok([
                    (0., 0., 1024.),
                    (1024., 0., 512.),
                    (1536., 0., 512.),
                    (1024., 512., 512.),
                ][page])
            })?);
        }
        if !src.is_empty() {
            return Err(invalid());
        }
        for part in &mut self.parts {
            part.skin = part
                .actor
                .as_ref()
                .map(|b| b.slot as usize)
                .filter(|&id| id < skins.len());
        }
        self.imports = skins;
        Ok(())
    }

    /// One independent, atlas-bound replacement. A mismatched part map,
    /// material or duplicate binding leaves all existing skins unchanged.
    pub fn load_actor(&mut self, path: &Path, side: u32, atlas: usize) -> io::Result<()> {
        const LIMIT: u64 = 8 * 1024 * 1024;
        let mut bytes = Vec::new();
        File::open(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
        let mut src = bytes.as_slice();
        if bytes.len() as u64 > LIMIT
            || &take::<8>(&mut src)? != b"APSCHAR1"
            || take::<32>(&mut src)? != self.digest
            || u32::from_le_bytes(take(&mut src)?) != side
            || !(256..=4096).contains(&side)
        {
            return Err(invalid());
        }
        let n = u16::from_le_bytes(take(&mut src)?) as usize;
        if !(1..=128).contains(&n) {
            return Err(invalid());
        }
        let mut parts = HashSet::new();
        for _ in 0..n {
            let id = u16::from_le_bytes(take(&mut src)?) as usize;
            if self.parts.get(id).is_none_or(|p| p.skin.is_some()) || !parts.insert(id) {
                return Err(invalid());
            }
        }
        let skin = Skin::read(&mut src, atlas, |page| {
            if page == 0 {
                Ok((0., 0., side as f32))
            } else {
                Err(invalid())
            }
        })?;
        if !src.is_empty() {
            return Err(invalid());
        }
        for id in parts {
            self.parts[id].skin = Some(self.imports.len());
        }
        self.imports.push(skin);
        Ok(())
    }
}

fn take<const N: usize>(s: &mut &[u8]) -> io::Result<[u8; N]> {
    let (a, b) = s.split_first_chunk().ok_or_else(invalid)?;
    *s = b;
    Ok(*a)
}
fn scalar(s: &mut &[u8]) -> io::Result<f32> {
    let v = f32::from_le_bytes(take(s)?);
    if !v.is_finite() || v.abs() > 512. {
        return Err(invalid());
    }
    Ok(v)
}

impl Skin {
    fn read(
        src: &mut &[u8],
        atlas: usize,
        page_rect: impl Fn(usize) -> io::Result<(f32, f32, f32)>,
    ) -> io::Result<Self> {
        let count = u32::from_le_bytes(take(src)?);
        if !(1..=24000).contains(&count) {
            return Err(invalid());
        }
        let mut required = [false; 64];
        let mut triangles = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let [page] = take(src)?;
            let (x, y, size) = page_rect(page as usize)?;
            let mut corner = || -> io::Result<Corner> {
                let u = scalar(src)?;
                let v = scalar(src)?;
                let [n] = take(src)?;
                if !(1..=4).contains(&n) || !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                    return Err(invalid());
                }
                let uv = [
                    x + (u * size - 0.5).clamp(0., size - 1.),
                    y + (v * size - 0.5).clamp(0., size - 1.),
                ];
                let mut sum = 0.;
                let mut weights = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let [joint] = take(src)?;
                    let j = joint as usize;
                    let w = scalar(src)?;
                    if j >= required.len() || w < 0. {
                        return Err(invalid());
                    }
                    required[j] = true;
                    sum += w;
                    weights.push((j, w, [scalar(src)?, scalar(src)?, scalar(src)?]));
                }
                if (sum - 1.).abs() > 0.001 {
                    return Err(invalid());
                }
                Ok(Corner { uv, weights })
            };
            triangles.push([corner()?, corner()?, corner()?]);
        }
        Ok(Skin {
            triangles,
            required,
            atlas,
        })
    }
}
fn transform((r, t): Matrix, p: Vector) -> Vector {
    std::array::from_fn(|i| {
        t[i] as f32
            + (r[3 * i] as f32 * p[0] + r[3 * i + 1] as f32 * p[1] + r[3 * i + 2] as f32 * p[2])
                / 4096.
    })
}
fn distance(a: Vector, b: Vector) -> f32 {
    sub3(a, b).iter().map(|x| x * x).sum::<f32>().sqrt()
}

impl Skin {
    pub(super) fn project(
        &self,
        groups: &[Group],
        poses: &[Arc<Vec<Sample>>],
        frame: &mut Frame,
    ) -> bool {
        // A shared costume page alone cannot identify the character.
        if !groups
            .iter()
            .any(|(part, _, original)| std::ptr::eq(*part, *original))
        {
            return false;
        }
        let Some(mesh) = self.fit(groups, poses) else {
            return false;
        };
        // A whole skin replaces several hundred interleaved commands.
        // FFVIII emits the bed tiles between the head and the nearer legs.
        // Anchor at the final matched polygon, keeping foreground tiles
        // and dialogue that follow the actor in front of it.
        let indices = groups.iter().flat_map(|(_, g, _)| g.iter().map(|v| v.0));
        let Some(last) = indices.clone().max() else {
            return false;
        };
        frame.imports.insert(last, (self.atlas, mesh));
        frame.hidden.extend(indices);
        true
    }

    pub(super) fn fit_pose<'a>(
        required: &[bool; 64],
        groups: &[Group],
        poses: &'a [Arc<Vec<Sample>>],
    ) -> Option<(&'a Sample, Point, f32)> {
        let mut observations = Vec::new();
        for &(part, group, _) in groups {
            let before = observations.len();
            for &(_, p, key) in group {
                let Some(Some(ids)) = part.faces.get(&key) else {
                    continue;
                };
                for (i, &id) in ids[..p.n as usize].iter().enumerate() {
                    let v = &part.vertices[id as usize];
                    observations.push((v, [p.verts[i].x as f32, p.verts[i].y as f32]));
                }
            }
            if observations.len() - before < 6 {
                return None;
            }
        }
        if observations.len() < 18 {
            return None;
        }
        // Fit one uniform perspective focal length and draw offset to
        // all matched corners. Cached poses can predate the current GTE
        // camera or be one ordering table ahead. Reject unrelated actors.
        let mut best = None;
        let mut error = f32::INFINITY;
        let mut points = Vec::with_capacity(observations.len());
        let mut offsets = Vec::with_capacity(observations.len());
        let mut seen = HashSet::new();
        'actor: for actor in poses.iter().flat_map(|frame| frame.iter()) {
            if required[actor.count..].iter().any(|&v| v)
                || !seen.insert((
                    actor.bones[2],
                    actor.bones[10],
                    actor.bones[12],
                    actor.bones[14],
                    actor.bones[18],
                    actor.bones[19],
                    actor.focal,
                ))
            {
                continue;
            }
            points.clear();
            let mut mean = [0.; 4];
            for &(v, xy) in &observations {
                let Some(&mat) = actor.bones[..actor.count].get(v.bone as usize) else {
                    continue 'actor;
                };
                let [x, y, z] = transform(mat, v.position).map(f32::floor);
                if z < 1. {
                    continue 'actor;
                }
                let p = [x / z, y / z, xy[0], xy[1], z];
                for i in 0..4 {
                    mean[i] += p[i];
                }
                points.push(p);
            }
            let n = points.len() as f32;
            mean = mean.map(|x| x / n);
            let mut cov = 0.;
            let mut var = 0.;
            for p in &points {
                for i in 0..2 {
                    let d = p[i] - mean[i];
                    cov += d * (p[2 + i] - mean[2 + i]);
                    var += d * d;
                }
            }
            // The PSX GTE saturates H/Z at 0x1ffff / 65536. In the
            // infirmary close-up only the far half of the actor follows
            // unconstrained perspective. Try the camera register even if
            // the linear fit failed. A few aliased UVs can skew the mean
            // by hundreds of pixels, so use the median translation.
            let h = actor.focal as f32;
            let fit = cov / var;
            for f in [h, fit] {
                if !(12.0..=8192.).contains(&f) {
                    continue;
                }
                let center: Point = std::array::from_fn(|i| {
                    offsets.clear();
                    offsets.extend(points.iter().map(|p| {
                        let scale = f.min(MAX_PROJECTION * p[4]);
                        p[i + 2] - (p[i] * scale).floor()
                    }));
                    *offsets
                        .select_nth_unstable_by(points.len() / 2, f32::total_cmp)
                        .1
                });
                // Near the camera, one unit of integer bone motion can
                // shift each axis by two pixels between ordering tables.
                // Allow that only for a densely observed, saturated pose.
                let near = points.len() >= 128 && points.iter().any(|p| f >= MAX_PROJECTION * p[4]);
                let mut sum = 0.;
                let mut inliers = 0;
                for p in &points {
                    let scale = f.min(MAX_PROJECTION * p[4]);
                    let dx = (p[0] * scale).floor() + center[0] - p[2];
                    let dy = (p[1] * scale).floor() + center[1] - p[3];
                    let d = dx * dx + dy * dy;
                    if d <= (if near { 9. } else { 2. }) {
                        inliers += 1;
                    }
                    sum += d.min(16.);
                }
                if inliers * 10 >= points.len() * 9
                    && sum / n < error.min(if near { 3. } else { 1.5 })
                {
                    error = sum / n;
                    best = Some((actor, center, f));
                    if error < 0.15 {
                        break 'actor;
                    }
                }
                if (fit - h).abs() < 0.01 {
                    break;
                }
            }
        }
        best
    }

    fn fit(&self, groups: &[Group], poses: &[Arc<Vec<Sample>>]) -> Option<ProjectedMesh> {
        let (actor, center, focal) = Self::fit_pose(&self.required, groups, poses)?;
        let rig = &actor.bones;
        let mut vertices = Vec::with_capacity(self.triangles.len() * 3);
        let mut order = Vec::with_capacity(self.triangles.len());
        for tri in &self.triangles {
            let start = vertices.len() as u32;
            let mut z = 0.;
            for c in tri {
                let mut point = [0.; 3];
                for &(joint, w, p) in &c.weights {
                    let v = transform(rig[joint], p);
                    for i in 0..3 {
                        point[i] += v[i] * w;
                    }
                }
                if point[2] <= 1. {
                    return None;
                }
                let sc = (focal / point[2]).min(MAX_PROJECTION);
                let xy = std::array::from_fn(|i| center[i] + point[i] * sc);
                z += point[2];
                vertices.push((xy, c.uv, [255; 3]));
            }
            order.push((z, start));
        }
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let indices = order
            .into_iter()
            .flat_map(|(_, i)| [i, i + 1, i + 2])
            .collect();
        Some(ProjectedMesh {
            vertices,
            indices,
            expression: [0.; 4],
        })
    }
}
