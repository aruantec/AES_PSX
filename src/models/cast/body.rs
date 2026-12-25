//! Offline skinned body surfaces. The source triangles specify visibility,
//! draw order, material coordinates and motion anchors, not the final surface.
use super::*;

struct Link {
    joint: u8,
    weighted_delta: Vector,
}
struct Node {
    links: [Link; 3],
    gain: f32,
}
struct Span {
    corners: [u16; 4],
    nodes: Vec<u16>,
}
pub(super) struct Body {
    hands: [(u8, Arc<Mesh>); 2],
    nodes: Vec<Node>,
    spans: HashMap<Signature, Vec<Span>>,
}

impl Body {
    pub(super) fn read(s: &mut &[u8], part: &Part, models: &[Arc<Mesh>]) -> io::Result<Self> {
        let [a, b, x, y] = read(s)?;
        let hands = [
            (a, models.get(x as usize).ok_or_else(invalid)?.clone()),
            (b, models.get(y as usize).ok_or_else(invalid)?.clone()),
        ];
        let nv = u16::from_le_bytes(read(s)?) as usize;
        let nf = u16::from_le_bytes(read(s)?) as usize;
        if nf > part.source.len() || s.len() < nv * 11 + nf * 32 {
            return Err(invalid());
        }
        let mut nodes = Vec::with_capacity(nv);
        for _ in 0..nv {
            let [count, gain] = read(s)?;
            if !(1..=3).contains(&count) {
                return Err(invalid());
            }
            let mut links = std::array::from_fn(|_| Link {
                joint: 0,
                weighted_delta: [0.; 3],
            });
            let mut total = 0u16;
            for l in &mut links[..count as usize] {
                let v = u16::from_le_bytes(read(s)?) as usize;
                l.joint = part.vertices.get(v).ok_or_else(invalid)?.bone;
                let [weight] = read(s)?;
                total += weight as u16;
                for d in &mut l.weighted_delta {
                    let scaled = i16::from_le_bytes(read(s)?);
                    if scaled.unsigned_abs() > 2048 {
                        return Err(invalid());
                    }
                    *d = scaled as f32 * weight as f32 / 256.;
                }
            }
            if total != 4 {
                return Err(invalid());
            }
            nodes.push(Node {
                links,
                gain: gain as f32 / 128.,
            });
        }
        let mut spans = HashMap::<_, Vec<_>>::new();
        for _ in 0..nf {
            let k = u16::from_le_bytes(read(s)?) as usize;
            let &(key, corners) = part.source.get(k).ok_or_else(invalid)?;
            let mut ids = vec![0; if key[0] == 3 { 15 } else { 30 }];
            for index in &mut ids {
                *index = u16::from_le_bytes(read(s)?);
                if *index as usize >= nv {
                    return Err(invalid());
                }
            }
            spans.entry(key).or_default().push(Span {
                corners,
                nodes: ids,
            });
        }
        Ok(Self {
            hands,
            nodes,
            spans,
        })
    }

    pub(super) fn apply(
        &self,
        part: &Part,
        group: &Group,
        fits: &HashMap<u8, Fit>,
        samples: &Samples,
        frame: &mut Frame,
    ) {
        // Sparse, nearly planar hand samples can produce an oversized wrist.
        // Match the projected scale to the torso and preserve finger directions.
        let reference = fits.get(&2).or_else(|| fits.get(&3));
        for (bone, mesh) in &self.hands {
            let Some(fit) = fits.get(bone) else { continue };
            if samples[bone].len() < 5 {
                continue;
            }
            let aligned = reference.map(|body| {
                let scale =
                    |f: &Fit| (f.0.iter().flatten().map(|d| d * d).sum::<f32>() * 0.5).sqrt();
                let ratio = (scale(body) / scale(fit).max(0.001)).clamp(0.78, 1.10);
                Fit(
                    fit.0.map(|axis| axis.map(|d| d * ratio)),
                    [0.; 3],
                    fit.point([0.; 3]),
                )
            });
            let fit = aligned.as_ref().unwrap_or(fit);
            let indices: Vec<_> = group
                .iter()
                .filter_map(|&(i, _, uv)| (part.rigid.get(&uv) == Some(&Some(*bone))).then_some(i))
                .collect();
            if indices.len() >= 3
                && let Some(hand) = mesh.project(fit, [0.; 4])
            {
                frame.attachments.insert(indices[indices.len() / 2], hand);
                frame.hidden.extend(indices);
            }
        }
        // Ambiguous mirrored UVs require positional evidence from the other
        // polygons of that joint. Never assign a limb just from texture order.
        let mut known = vec![None; part.vertices.len()];
        for &(_, p, key) in group {
            if let Some(Some(ids)) = part.faces.get(&key) {
                for j in 0..p.n as usize {
                    known[ids[j] as usize] = Some(screen(p, j));
                }
            }
        }
        let mut cache = vec![None; self.nodes.len()];
        for &(i, p, key) in group {
            if frame.hidden.contains(&i) {
                continue;
            }
            let Some(choices) = self.spans.get(&key) else {
                continue;
            };
            let span = if choices.len() == 1 {
                &choices[0]
            } else {
                let Some((score, span)) = choices
                    .iter()
                    .map(|candidate| {
                        let mut score = 0i32;
                        for k in 0..p.n as usize {
                            let j = candidate.corners[k] as usize;
                            let v = &part.vertices[j];
                            let estimate =
                                known[j].or_else(|| fits.get(&v.bone).map(|f| f.point(v.position)));
                            if let Some(pt) = estimate {
                                score += if length(sub(pt, screen(p, k))) < 1.6 {
                                    1
                                } else {
                                    -2
                                };
                            }
                        }
                        (score, candidate)
                    })
                    .max_by_key(|s| s.0)
                else {
                    continue;
                };
                if score < 1 {
                    continue;
                }
                span
            };
            let mut out = Vec::with_capacity(span.nodes.len());
            for (face, ids) in span.nodes.chunks_exact(15).enumerate() {
                let tri = [face, face + 1, face + 2].map(|j| screen(p, j));
                for (&id, t) in ids.iter().zip(GRID) {
                    let index = id as usize;
                    // Repeated UVs can identify multiple polygons. Cache only
                    // the offset, never another polygon's screen coordinates.
                    let [a, b, c] = t.map(|v| v as f32 * 0.25);
                    let base: Point =
                        std::array::from_fn(|j| a * tri[0][j] + b * tri[1][j] + c * tri[2][j]);
                    let sample = cache[index].get_or_insert_with(|| {
                        let mut pos: Point = [0.; 2];
                        let node = &self.nodes[index];
                        for link in &node.links {
                            if let Some(fit) = fits.get(&link.joint) {
                                let offset = fit.delta(link.weighted_delta);
                                if length(offset) < 12. {
                                    pos[0] += offset[0];
                                    pos[1] += offset[1];
                                }
                            }
                        }
                        [pos[0], pos[1], node.gain]
                    });
                    out.push([base[0] + sample[0], base[1] + sample[1], sample[2]]);
                }
            }
            frame.body.insert(i, out);
        }
        join_seams(group, frame);
    }
}

// Adjacent pieces can have independent UV islands. Join every sample along
// an actual common edge, including a face whose material was ambiguous.
fn join_seams(group: &Group, frame: &mut Frame) {
    // Triangle grid edge samples in original strip corner order.
    const SAMPLES: [[usize; 5]; 5] = [
        [0, 1, 2, 3, 4],
        [4, 8, 11, 13, 14],
        [14, 12, 9, 5, 0],
        [15, 20, 24, 27, 29],
        [29, 28, 26, 23, 19],
    ];
    let mut edges = HashMap::<Edge, [Point; 5]>::new();
    for &(i, p, _) in group {
        let Some(mesh) = frame.body.get(&i) else {
            continue;
        };
        for (k, &(a, b)) in EDGES.iter().take(if p.n == 3 { 3 } else { 5 }).enumerate() {
            let key = edge(p, a, b);
            if key[0] == key[1] {
                continue;
            }
            edges.entry(key).or_insert_with(|| {
                let mut row = SAMPLES[k].map(|idx| [mesh[idx][0], mesh[idx][1]]);
                if key[0] != (p.verts[a].x, p.verts[a].y) {
                    row.reverse()
                }
                row
            });
        }
    }
    for &(i, p, _) in group {
        if frame.hidden.contains(&i) {
            continue;
        }
        for (k, &(a, b)) in EDGES.iter().take(if p.n == 3 { 3 } else { 5 }).enumerate() {
            let key = edge(p, a, b);
            let Some(row) = edges.get(&key) else { continue };
            let mesh = frame.body.entry(i).or_insert_with(|| {
                let mut m = Vec::new();
                for face in 0..p.n as usize - 2 {
                    let v = [face, face + 1, face + 2].map(|j| screen(p, j));
                    for t in GRID {
                        let [x, y, z] = t.map(|n| n as f32 * 0.25);
                        let q: Point =
                            std::array::from_fn(|h| x * v[0][h] + y * v[1][h] + z * v[2][h]);
                        m.push([q[0], q[1], 1.]);
                    }
                }
                m
            });
            let rev = key[0] != (p.verts[a].x, p.verts[a].y);
            for (j, &idx) in SAMPLES[k].iter().enumerate() {
                mesh[idx][..2].copy_from_slice(&row[if rev { 4 - j } else { j }]);
            }
        }
        if p.n == 4
            && let Some(m) = frame.body.get_mut(&i)
        {
            for (a, b) in [4, 8, 11, 13, 14].into_iter().zip(15..20) {
                m[b] = m[a];
            }
        }
    }
}
