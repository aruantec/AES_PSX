"""Convert the four supplied Blender rigs into independent FFVIII field skins.
Run with Blender 3.6 in the directory containing the extracted actor folders.
The sibling modelstage3/ folder must contain the matching geometry.tsv and models.psxm.
"""
from pathlib import Path
import csv
from hashlib import sha256
import struct
import bpy
import numpy as np

ROOT = Path.cwd()
OUT = ROOT / 'export/actors'
OUT.mkdir(exist_ok=True, parents=True)
BASE = ROOT.parent / 'modelstage3'
DIGEST = sha256((BASE / 'models.psxm').read_bytes()).digest()
with (BASE / 'geometry.tsv').open() as f:
    ROWS = list(csv.DictReader(f, delimiter='\t'))

# Scale, field variants, quarter turns, half turns, diffuse page IDs.
PROFILES = {
    'seifer': (1.45, [*range(32,38),65], {17,20}, {29,37,41}, [0,2]),
    'rinoa': (.96, [22,23,24,25,26,51], {10,12}, {18,24,29}, [0,1]),
    'zell': (1.35, [9,10,11,12,14], {9,11}, {15,19,23}, ['ffdtex0*','ffdtex1*',0]),
    'edea': (1.38, [40,41,42], {13,16}, {17,23,29,35}, [0,1]),
}
EDEA = dict(zip([2,3,6,13,14,15,16,17,18,19,22,23,24,25,28,29,30,31,34,35],
                [2,3,5,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25]))

def weights(name, obj, vertex, force):
    scale, _, quarter, half, _ = PROFILES[name]
    point = obj.matrix_local @ vertex.co
    groups = [(obj.vertex_groups[g.group].name,g.weight) for g in vertex.groups if g.weight > 0]
    if force:
        groups = [('bone'+str(force-1),1.)]
    result = []
    for key, w in sorted(groups, key=lambda a: -a[1])[:4]:
        j = int(key[4:])+1
        joint = EDEA.get(j) if name == 'edea' else j
        if joint is None:
            continue  # Battle-only costume controls have no field equivalents.
        local = (obj.parent.data.bones[key].matrix_local.inverted() @ point)*(.01*scale)
        x,y,z = local
        if j in quarter:
            x,y = y,-x
        if j in half:
            x,y = -x,-y
        result.append((joint,w,x,y,z))
    return result

def write_actor(name, parts, triangles, pixels):
    side = pixels.shape[0]
    assert pixels.shape == (side,side,4) and 256 <= side <= 4096 and side%256 == 0
    assert 0 < len(triangles) <= 24000 and parts
    data = struct.pack('<8s32sIH', b'APSCHAR1', DIGEST, side, len(parts))
    data += struct.pack(f'<{len(parts)}HI',*parts,len(triangles))
    (OUT / (name+'.rig')).write_bytes(data + b''.join(triangles))
    sheet = bpy.data.images.new(name,side,side,alpha=True)
    sheet.pixels.foreach_set(np.ascontiguousarray(pixels[::-1]).ravel())
    sheet.update()
    sheet.filepath_raw = str(OUT / (name+'.png'))
    sheet.file_format = 'PNG'
    sheet.save()
    print(name, parts, len(triangles), 'triangles')

def export(name):
    folder = ROOT / name
    bpy.ops.wm.open_mainfile(filepath=str(next(folder.glob('*.blend'))),load_ui=False,use_scripts=False)
    _, variants, _, _, pages = PROFILES[name]
    parts = sorted({int(r['part']) for r in ROWS if r['name'] in {f'd{v:03}' for v in variants}})
    atlas = np.zeros((1024,1024,4),np.float32)
    rects = []
    for i, page in enumerate(pages):
        suffix = '-' + str(page) if page else ''
        stem = page if isinstance(page,str) else 'DiffuseTexture-DiffuseTexture'+suffix
        tex = bpy.data.images.load(str(next(folder.glob(stem+'.png'))),check_existing=False)
        w,h = tex.size
        assert w==h and w<=512
        src = np.empty(w*h*4,np.float32)
        tex.pixels.foreach_get(src)
        x,y = 512*(i%2),512*(i//2)
        atlas[y:y+h,x:x+w] = src.reshape(h,w,4)[::-1]
        rects.append((x,y,w))
    triangles = []
    meshes = [('mesh0',0,None),('mesh1',1,None)]
    if name == 'zell':
        meshes += [('mesh0.001',2,23),('mesh0.002',2,22)]
    for obj_name,page,force in meshes:
        x,y,w = rects[page]
        obj = bpy.data.objects[obj_name]
        mesh = obj.data
        mesh.calc_loop_triangles()
        influences = [weights(name,obj,v,force) for v in mesh.vertices]
        for tri in mesh.loop_triangles:
            buf = bytearray([0])
            for idx in tri.loops:
                u,v = mesh.uv_layers.active.data[idx].uv
                v = -v if page == int(name!='seifer') else 1-v
                assert -.001 <= u <= 1.001 and -.001 <= v <= 1.001, (name,obj_name,u,v)
                positions = influences[mesh.loops[idx].vertex_index]
                if not positions:
                    break
                total = sum(a[1] for a in positions)
                def coord(off,t):
                    return (off+max(.5,min(w-.5,t*w)))/1024
                buf.extend(struct.pack('<ffB',coord(x,u),coord(y,v),len(positions)))
                for joint,weight,*point in positions:
                    assert max(map(abs,point)) <= 512
                    buf.extend(struct.pack('<B4f',joint,weight/total,*point))
            else:
                triangles.append(buf)
    write_actor(name,parts,triangles,atlas)

if __name__ == '__main__':
    for character in PROFILES:
        export(character)

