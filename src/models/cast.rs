//! Optional, pack-bound rigid attachments. A missing or mismatched companion
//! leaves the curved PSX mesh intact, including on frames with no reliable fit.
use super::*;
mod body;
use body::Body;
use std::sync::Arc;

type Group<'a> = [(usize, &'a HwPrim, Signature)];
type Samples = HashMap<u8, Vec<(Vector, Point)>>;

pub struct ProjectedMesh {
    pub expression: [f32; 4],
    pub vertices: Vec<(Point, Point, [u8; 3])>,
    pub indices: Vec<u32>,
}

struct Mesh {
    vertices: Vec<(Vector, Point, [u8; 3])>,
    triangles: Vec<[u16; 3]>,
}

pub(super) struct Binding {
    mesh: Arc<Mesh>,
    head: u8,
    sleeves: bool,
    pub(super) slot: u8,
    body: Option<Body>,
    glance: Option<std::sync::Mutex<Glance>>,
}

fn read<const N: usize>(s: &mut &[u8]) -> io::Result<[u8; N]> {
    let (a, b) = s.split_first_chunk().ok_or_else(invalid)?;
    *s = b;
    Ok(*a)
}

impl Models {
    /// Both revisions are tied to the exact part ordering of the base pack.
    pub fn load_cast(&mut self, path: &Path) -> io::Result<()> {
        let mut bytes = Vec::new();
        const LIMIT: u64 = 16 * 1024 * 1024;
        File::open(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
        let mut s = &bytes[..];
        let skinned = match &read::<8>(&mut s)? {
            b"APSCAST1" => false,
            b"APSCAST2" => true,
            _ => return Err(invalid()),
        };
        if bytes.len() > LIMIT as usize || read::<32>(&mut s)? != self.digest {
            return Err(invalid());
        }
        let count = u16::from_le_bytes(read(&mut s)?) as usize;
        let n = u16::from_le_bytes(read(&mut s)?) as usize;
        if !(1..=128).contains(&count) || n > self.parts.len() {
            return Err(invalid());
        }
        let mut models = Vec::with_capacity(count);
        for _ in 0..count {
            let nv = u16::from_le_bytes(read(&mut s)?) as usize;
            let nt = u16::from_le_bytes(read(&mut s)?) as usize;
            if !(3..=16384).contains(&nv)
                || !(1..=24576).contains(&nt)
                || s.len() < nv * 23 + nt * 6
            {
                return Err(invalid());
            }
            let mut vertices = Vec::with_capacity(nv);
            let mut triangles = Vec::with_capacity(nt);
            for _ in 0..nv {
                let mut v = [0.; 5];
                for a in &mut v {
                    *a = f32::from_le_bytes(read(&mut s)?);
                    if !a.is_finite() || a.abs() > 256. {
                        return Err(invalid());
                    }
                }
                vertices.push(([v[0], v[1], v[2]], [v[3], v[4]], read(&mut s)?));
            }
            for _ in 0..nt {
                let mut tri = [0; 3];
                for k in &mut tri {
                    *k = u16::from_le_bytes(read(&mut s)?);
                    if *k as usize >= nv {
                        return Err(invalid());
                    }
                }
                triangles.push(tri);
            }
            models.push(Arc::new(Mesh {
                vertices,
                triangles,
            }));
        }
        let mut bindings = HashMap::new();
        for _ in 0..n {
            let id = u16::from_le_bytes(read(&mut s)?) as usize;
            let [head, slot, flags] = read(&mut s)?;
            let mesh = models.get(slot as usize).ok_or_else(invalid)?.clone();
            if id >= self.parts.len()
                || bindings
                    .insert(
                        id,
                        Binding {
                            mesh,
                            head,
                            slot: slot % 9,
                            glance: (flags & 2 != 0 && slot == 1).then(Default::default),
                            body: if skinned {
                                Some(Body::read(&mut s, &self.parts[id], &models)?)
                            } else {
                                None
                            },
                            sleeves: !skinned && flags & 1 != 0,
                        },
                    )
                    .is_some()
            {
                return Err(invalid());
            }
        }
        if !s.is_empty() {
            return Err(invalid());
        }
        for (i, p) in self.parts.iter_mut().enumerate() {
            p.actor = bindings.remove(&i)
        }
        Ok(())
    }
}

fn dot(a: Vector, b: Vector) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Mesh {
    fn project(&self, fit: &Fit, expression: [f32; 4]) -> Option<ProjectedMesh> {
        let x = fit.0.map(|row| row[0]);
        let y = fit.0.map(|row| row[1]);
        let w = dot(x, x).sqrt();
        let h = dot(y, y).sqrt();
        if !(0.12..=16.).contains(&w)
            || !(0.62..1.55).contains(&(h / w))
            || dot(x, y).abs() > 0.4 * w * h
        {
            return None;
        }
        let z = [
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        ];
        let mut depth = Vec::with_capacity(self.vertices.len());
        let vertices = self
            .vertices
            .iter()
            .map(|&(v, uv, c)| {
                let mut pos = v;
                // Move chin, lower lip and jaw together around the hinge.
                if uv[0] >= 0. && v[2] > 1.0 {
                    let opening = expression[3] * ((v[2] - 1.) / 4.).clamp(0., 1.);
                    pos[2] += opening * (v[0] - 2.).max(0.) * 0.042;
                    pos[0] -= opening * 0.28;
                }
                depth.push(dot(z, pos));
                (fit.point(pos), uv, c)
            })
            .collect();
        // Sort within the attachment only. Preserve PSX ordering relative to
        // the scene, hands, foreground masks and dialogue.
        let mut faces: Vec<_> = self
            .triangles
            .iter()
            .map(|&t| {
                let [a, b, c] = t.map(|i| depth[i as usize]);
                (a + b + c, t)
            })
            .collect();
        faces.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let indices = faces
            .into_iter()
            .flat_map(|(_, t)| t.map(u32::from))
            .collect();
        Some(ProjectedMesh {
            vertices,
            indices,
            expression,
        })
    }
}

impl Fit {
    fn point(&self, pos: Vector) -> Point {
        let d = self.delta(sub3(pos, self.1));
        [self.2[0] + d[0], self.2[1] + d[1]]
    }
}

// Keep scripted turns during stationary dialogue. In the uniform walk model
// ease a prolonged side glance back toward the shoulders as the feet move.
#[derive(Default)]
struct Glance {
    last: f32,
    stride: Option<Point>,
    moving_until: f32,
    walking: f32,
    correction: f32,
}

impl Glance {
    fn update(&mut self, time: f32, head: &Fit, fits: &HashMap<u8, Fit>, samples: &Samples) -> f32 {
        if time - self.last > 0.4 {
            *self = Self {
                last: time,
                ..Self::default()
            };
        }
        let dt = (time - self.last).clamp(0., 0.08);
        self.last = time;
        let scale = dot(head.0.map(|r| r[0]), head.0.map(|r| r[0]))
            .sqrt()
            .max(0.01);
        // Distances between the boots remove camera translation. The gait
        // signal should cease as soon as both feet come to rest.
        let foot = |joint| -> Option<Point> {
            let group = samples.get(&joint)?;
            if group.len() < 3 {
                return None;
            }
            Some(std::array::from_fn(|k| {
                group.iter().map(|(_, p)| p[k]).sum::<f32>() / group.len() as f32
            }))
        };
        if let (Some(a), Some(b)) = (foot(24), foot(25)) {
            let stride = sub(a, b).map(|d| d / scale);
            if let Some(old) = self.stride.replace(stride) {
                let step = length(sub(old, stride));
                if (1.45..48.).contains(&step) {
                    self.moving_until = time + 0.32;
                }
            }
        }
        let moving = self.moving_until > time;
        self.walking = if moving { self.walking + dt } else { 0. };
        let mut target = 0.;
        if moving && let Some(chest) = fits.get(&2) {
            let front = chest.axis(0);
            let forward = dot(front, head.axis(0));
            let lateral = dot(front, head.axis(1));
            // Local Z is the neck axis. Correct yaw only, preserving nods.
            let yaw = lateral.atan2(forward);
            let ramp = ((self.walking - 0.42) / 0.42).clamp(0., 1.);
            if yaw.abs() < 1.95 {
                target = yaw.signum() * (yaw.abs() - 0.115).max(0.).min(1.3) * ramp;
            }
        }
        self.correction += (target - self.correction) * (1. - (-dt * 7.).exp());
        self.correction
    }
}

impl Fit {
    fn axis(&self, i: usize) -> Vector {
        let [a, b] = self.0[i];
        let [c, d] = self.0[(i + 1) % 3];
        let [e, f] = self.0[(i + 2) % 3];
        let scale = dot(self.0.map(|r| r[0]), self.0.map(|r| r[0]))
            .sqrt()
            .max(0.001);
        let v = [a, b, (c * f - d * e) / scale];
        v.map(|x| x / dot(v, v).sqrt().max(0.001))
    }
    fn yaw(&self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        let [x, y, z] = self.0;
        let a = std::array::from_fn(|i| c * x[i] + s * y[i]);
        let b = std::array::from_fn(|i| c * y[i] - s * x[i]);
        Self([a, b, z], [0.; 3], self.point([0.; 3]))
    }
}

impl Binding {
    // Separate blink, fixation, brow and jaw envelopes for each character.
    // These are idle poses. The field renderer has no speech timing data.
    fn expression(&self, time: f32) -> [f32; 4] {
        let seed = self.slot as f32;
        let t = time + seed * 3.47;
        let cycle = 5.1 + 0.65 * (seed * 3.1 + 1.4).sin();
        let phase = (t + 0.56 * (t * 0.69).sin()).rem_euclid(cycle);
        let b = if phase < 0.085 {
            phase / 0.085
        } else {
            (0.23 - phase) / 0.145
        };
        let b = b.clamp(0., 1.);
        let blink = b * b * (3. - 2. * b);
        let gaze = (2.7 * (1.16 * t).sin() + 0.8 * (3.25 * t).cos()).tanh();
        let brow = (t * 1.13).sin() * 0.48 + (t * 0.73).sin() * 0.52;
        let jaw = ((t * 1.42).sin() * 0.5 + 0.5).powi(3) * (0.69 + 0.31 * (t * 2.35).cos());
        [blink, gaze, brow, jaw]
    }
    pub(super) fn apply(
        &self,
        part: &Part,
        group: &Group,
        fits: &HashMap<u8, Fit>,
        samples: &Samples,
        frame: &mut Frame,
        time: f32,
    ) {
        if let Some(body) = &self.body {
            body.apply(part, group, fits, samples, frame);
        }
        if self.sleeves {
            self.taper(group, fits, samples, frame)
        }
        let Some(fit) = fits.get(&self.head) else {
            return;
        };
        if samples[&self.head].len() < 9 {
            return;
        }
        let mut replace = Vec::new();
        let mut corners = HashSet::new();
        for &(i, p, key) in group {
            if part.rigid.get(&key) == Some(&Some(self.head)) {
                replace.push(i);
                corners.extend(p.verts[..p.n as usize].iter().map(|v| (v.x, v.y)));
            }
        }
        if replace.len() < 6 {
            return;
        }
        let adjusted = self.glance.as_ref().map(|state| {
            let angle = state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .update(time, fit, fits, samples);
            fit.yaw(angle)
        });
        let Some(head) = self
            .mesh
            .project(adjusted.as_ref().unwrap_or(fit), self.expression(time))
        else {
            return;
        };
        frame.attachments.insert(replace[replace.len() / 2], head);
        frame.hidden.extend(replace);
        // Reused UVs and animated eyes may not have a unique face index.
        for &(i, p, key) in group {
            if part.rigid.get(&key).copied().flatten().is_none()
                && p.verts[..p.n as usize]
                    .iter()
                    .all(|v| corners.contains(&(v.x, v.y)))
            {
                frame.hidden.insert(i);
            }
        }
    }

    fn taper(&self, group: &Group, fits: &HashMap<u8, Fit>, samples: &Samples, frame: &mut Frame) {
        let mut shifts = HashMap::new();
        for bone in [14, 15, 18, 19] {
            let Some(fit) = fits.get(&bone) else { continue };
            for &([x, y, z], pt) in &samples[&bone] {
                let t = (-z / 48.).clamp(0., 1.);
                let reduction = if bone < 18 {
                    0.14 + 0.15 * t
                } else {
                    0.30 - 0.18 * t * t
                };
                let d = fit.delta([-x * reduction, -y * reduction, 0.]);
                if length(d) < 10. {
                    shifts.insert(pt.map(f32::to_bits), d);
                }
            }
        }
        if shifts.is_empty() {
            return;
        }
        for &(i, p, _) in group {
            let mut changed = false;
            let mut offsets = [[0.; 2]; 4];
            for (j, delta) in offsets.iter_mut().enumerate().take(p.n as usize) {
                if let Some(&d) = shifts.get(&screen(p, j).map(f32::to_bits)) {
                    *delta = d;
                    changed = true;
                }
            }
            if !changed {
                continue;
            }
            // Apply the same translation at every shared edge, including
            // the fitted midpoint, to keep UV seams joined under rotation.
            if let Some(patch) = frame.patches.get_mut(&i) {
                for (m, &(a, b)) in patch.iter_mut().zip(&EDGES) {
                    let d = midpoint(offsets[a], offsets[b]);
                    m[0] += d[0];
                    m[1] += d[1];
                }
            }
            frame.reshape.insert(i, offsets);
        }
    }
}
