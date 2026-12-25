"""Blender 3.6 offline converter. Run from a directory containing extracted
squall/ and quistis/ archives, with --factory-startup --disable-autoexec.
Only bind geometry, weights and diffuse pages are exported. No actions.
"""
from pathlib import Path
import shutil
import struct
import bpy

PAGES = [
    ('0000_s_eh100', 'squall/diss_00_upscayl_4x_ultramix_balanced-DiffuseTexture.png'),
    ('0002_s_eh100', 'squall/diss_01_upscayl_4x_ultramix_balanced.png'),
    ('mesh0', 'quistis/DiffuseTexture-DiffuseTexture.png'),
    ('mesh1', 'quistis/DiffuseTexture-DiffuseTexture-1.png'),
]


def squall(group, p):
    # Armature space is Y-up, +Z forward. FF8 local -Z follows each bone.
    x, y, z = p
    side = int(group.startswith('r_'))
    base = group[2:] if group.startswith(('l_', 'r_')) else group
    if base in ('head', 'jaw', 'brow', 'cheek', 'hair', 'eyebrow', 'mouth_scale'):
        return 10, (166*z, -166*x, -170*(y-.445))
    if base == 'neck':
        return 5, (168*z, -168*x, -174*(y-.3411))
    if base in ('hip', 'belt', 'fur2') or base.startswith('cloth'):
        return 3, (-165*z, -183*x, 199*y)
    if base in ('chest', 'waist', 'clavicle', 'jacket', 'b_jacket', 'fur1', 'pendant'):
        return 2, (168*z, -178*x, -170*y)
    if base.startswith('fing'):
        base = 'hand'
    joint, lateral, height, depth, stretch = {
        'femur': (12, .0834, -.1668, 0, 162),
        'tibia': (16, .0834, -.6058, 0, 192),
        'foot': (20, .0834, -1.1187, -.0587, 170),
        'toe': (20, .0834, -1.1187, -.0587, 170),
        'uparm': (14, .1679, .3062, -.0071, 180),
        'arm_help': (14, .1679, .3062, -.0071, 180),
        'foarm': (18, .1679, .038, -.0071, 170),
        'hand': (22, .1679, -.2364, .0011, 150),
    }[base]
    if joint == 16:
        depth = .0587*(y-height)/.5129
    return joint + side, (-160*(z-depth), -168*(x-lateral*(1-2*side)), stretch*(y-height))


def skin(obj, vertex, slot):
    point = obj.matrix_local @ vertex.co
    weights = sorted(vertex.groups, key=lambda g: -g.weight)[:4]
    total = sum(g.weight for g in weights)
    assert total > 0
    for g in weights:
        name = obj.vertex_groups[g.group].name
        if slot == 0:
            joint, local = squall(name, point)
        else:
            joint = int(name[4:])+1
            local = (obj.parent.data.bones[name].matrix_local.inverted() @ point)*.01
            # The right arm's local roll differs by a half turn in the idle rig.
            if joint in (9, 17, 23, 27):
                local.x, local.y = -local.x, -local.y
        yield struct.pack('<B4f', joint, g.weight/total, *local)


def export(out, slot, folder):
    name = ('squall', 'quistis')[slot]
    scene = next(Path(name).glob('*.blend')).resolve()
    bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=False, use_scripts=False)
    triangles = []
    for page in [2*slot, 2*slot+1]:
        obj_name, path = PAGES[page]
        shutil.copyfile(path, folder / f'{page}.png')
        obj = bpy.data.objects[obj_name]
        mesh = obj.data
        mesh.calc_loop_triangles()
        weights = [list(skin(obj, v, slot)) for v in mesh.vertices]
        for tri in mesh.loop_triangles:
            buf = bytearray([page])
            for idx in tri.loops:
                u, v = mesh.uv_layers.active.data[idx].uv
                u -= int(page == 1)
                v = -v if page == 2 else 1-v
                assert 0 <= u <= 1 and 0 <= v <= 1
                w = weights[mesh.loops[idx].vertex_index]
                buf.extend(struct.pack('<ffB', u, v, len(w)))
                buf.extend(b''.join(w))
            triangles.append(buf)
    out.write(struct.pack('<I', len(triangles)))
    out.writelines(triangles)
    print(name, len(triangles), 'triangles')


folder = Path('export').resolve()
folder.mkdir(exist_ok=True)
with (folder/'rig.bin').open('wb') as out:
    out.write(b'APSRIG01')
    for slot in range(2):
        export(out, slot, folder)

