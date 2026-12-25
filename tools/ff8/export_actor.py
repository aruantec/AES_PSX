"""Export one bind-pose Blender character with FFVIII bone-local weights.
Usage after Blender's -- separator
    export_actor.py -- modelstage3 d022,d023 rinoa.png output/rinoa
Select the skinned mesh objects in the saved file. Supply one UV atlas.
Set ff8_joint on each deform bone (or name it boneN where N = joint-1).
Use the rig's ff8_scale property for units per Blender unit.
"""
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import sys

import bpy


def encode(obj):
    arm = obj.find_armature()
    if arm is None:
        raise ValueError(f"{obj.name} has no armature")
    scale = float(arm.get('ff8_scale', 1.0))
    if scale <= 0:
        raise ValueError('Expected positive ff8_scale')
    bind = arm.matrix_world.inverted() @ obj.matrix_world
    mesh = obj.data
    mesh.calc_loop_triangles()
    uv = mesh.uv_layers.active.data
    weights = {}
    for tri in mesh.loop_triangles:
        record = bytearray([0])
        for loop in tri.loops:
            idx = mesh.loops[loop].vertex_index
            if idx not in weights:
                vertex = mesh.vertices[idx]
                links = []
                for group in vertex.groups:
                    name = obj.vertex_groups[group.group].name
                    bone = arm.data.bones.get(name)
                    if bone is None or not bone.use_deform or group.weight <= 0:
                        continue
                    if 'ff8_joint' in bone:
                        joint = int(bone['ff8_joint'])
                    elif name.startswith('bone') and name[4:].isdigit():
                        joint = int(name[4:])+1
                    else:
                        raise ValueError(f"Unmapped bone {name}")
                    if not 0 <= joint < 64:
                        raise ValueError(f"Unsupported field joint {joint}")
                    local = bone.matrix_local.inverted() @ (bind @ vertex.co)
                    links.append((group.weight, joint, local * scale))
                links.sort(key=lambda t: -t[0])
                links = links[:4]
                if not links:
                    raise ValueError(f"Unweighted vertex {idx} in {obj.name}")
                total = sum(w for w, _, _ in links)
                weights[idx] = bytes([len(links)]) + b''.join(
                    struct.pack('<B4f', j, w/total, *p) for w,j,p in links)
            u, v = uv[loop].uv
            if not (0 <= u <= 1 and 0 <= v <= 1):
                raise ValueError(f"UV outside atlas in {obj.name}")
            record.extend(struct.pack('<ff', u, 1-v))
            record.extend(weights[idx])
        yield record


def main():
    directory, names, page, output = sys.argv[sys.argv.index('--')+1:]
    directory, page, output = map(Path, (directory, page, output))
    header = page.read_bytes()[:24]
    w,h = struct.unpack_from('>2I', header, 16)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or w != h or w%256 or not 256 <= w <= 4096:
        raise ValueError('Expected a square PNG atlas with side divisible by 256, up to 4096')
    with (directory/'geometry.tsv').open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    names = set(names.split(','))
    missing = names.difference(r['name'] for r in rows)
    if missing:
        raise ValueError(f"Unknown field models {missing}")
    parts = sorted({int(r['part']) for r in rows if r['name'] in names})
    if not 1 <= len(parts) <= 128:
        raise ValueError('Expected 1 to 128 field parts')
    triangles = [t for obj in bpy.context.selected_objects if obj.type=='MESH' for t in encode(obj)]
    if not 1 <= len(triangles) <= 24000:
        raise ValueError('Select meshes with a combined 1 to 24000 triangles')
    digest = sha256((directory/'models.psxm').read_bytes()).digest()
    output.parent.mkdir(exist_ok=True, parents=True)
    data = struct.pack('<8s32sIH', b'APSCHAR1', digest, w, len(parts))
    data += struct.pack(f'<{len(parts)}HI', *parts, len(triangles))
    png = output.with_suffix('.png')
    if png.resolve() != page.resolve():
        shutil.copyfile(page, png)
    output.with_suffix('.rig').write_bytes(data+b''.join(triangles))
    print(output, len(triangles), 'triangles, assigned parts', parts)


if __name__ == '__main__':
    main()

