"""Build local US Disc 1 curved field meshes. Python 3.10+, no third-party packages.

Format notes: https://qhimm.ifcaro.net/qhimm/index.php/FF8/PlaystationMedia/
https://qhimm.ifcaro.net/qhimm/index.php/FF8/FileFormat_MCH/
PS1 vertices are 8 bytes. Read face kind per record (triangles and quads interleave).
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import math
from pathlib import Path
import struct

def word(data, p=0):
    return struct.unpack_from("<I", data, p)[0]

def lzs(src):
    end = word(src) + 4
    if end > len(src):
        raise ValueError("Invalid LZS length")
    out = bytearray()
    i = 4
    while i < end:
        flags = src[i]
        i += 1
        for bit in range(8):
            if i >= end:
                break
            if flags & (1 << bit):
                out.append(src[i])
                i += 1
            else:
                if i + 1 >= end:
                    raise ValueError("Incomplete LZS pair")
                index = src[i] + ((src[i+1] & 240) << 4)
                size = (src[i+1] & 15) + 3
                i += 2
                distance = ((len(out) - 18 - index) & 4095) or 4096
                for _ in range(size):
                    out.append(out[-distance] if distance <= len(out) else 0)
            if len(out) > 8388608:
                raise ValueError("Oversized LZS input")
    return bytes(out)

def archives(disc):
    def read(lba, length):
        if length > 16*1024*1024:
            raise ValueError("Oversized archive")
        disc.seek(lba * 2352)
        buf = disc.read(((length + 2047)//2048)*2352)
        return b"".join(buf[i+24:i+2072] for i in range(0,len(buf),2352))[:length]

    if b"FF8DISC1.IMG" not in read(22,2048):
        raise ValueError("Expected FFVIII Disc 1")
    lba,size = struct.unpack_from("<II", read(826,2048),16)
    table = lzs(read(lba,(size+2047)//2048*2048))[165536:173560]
    if word(table,76*8) != 33293 or word(table,1002*8) != 85389:
        raise ValueError("Unsupported disc layout")
    def field(i):
        return read(*struct.unpack_from("<II",table,i*8))

    for i in range(76):
        data = field(i)
        if len(data) < 256:  # dummy entries
            continue
        p = data.index(b"\xff"*4,0,256)
        yield f"d{i:03}", data[word(data,p+4):]
    seen = set()
    for i in range(78,1003,3):
        data = field(i)
        pos = 0
        while pos+32 <= min(len(data),2048):
            start, _, size, kind = struct.unpack_from("<4I",data,pos)
            if not start or start >= len(data) or start % 2048:
                break
            marker = pos+12
            if kind >> 24 != 0xd0:
                while marker < pos+64 and word(data,marker) != 0xffffffff:
                    marker += 4
                if marker >= pos+64:
                    raise ValueError(f"Unknown LZK header in {i}")
            offset = word(data,marker+4)
            slot = data[marker+8:marker+12].decode("ascii")
            pos = marker+20
            if kind >> 24 == 0xd0:
                continue  # main cast uses the shared MCH bank
            if not offset and kind != 0xffffffff:
                continue  # animation-only reference
            raw = data[start:start+size]
            if raw in seen:
                continue
            seen.add(raw)
            yield slot, lzs(raw)[offset:]

def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def unit(a):
    s = max(math.sqrt(dot(a,a)),1e-8)
    return tuple(x/s for x in a)

def normal(a,b,c):
    x,y,z = sub(b,a)
    u,v,w = sub(c,a)
    return unit((y*w-z*v,z*u-x*w,x*v-y*u))

def mesh(data, prop):
    bones,nv,_,nf,_,ns,_,_,_,_,vp,_,fp,_,sp,_,_ = struct.unpack_from("<7I2H8I",data)
    if not nv or not nf:
        return
    if not (nv <= 65535 and fp+64*nf <= len(data) and sp+8*ns <= len(data) and vp+8*nv <= fp):
        raise ValueError("Invalid model ranges")
    xyz = [struct.unpack_from("<hhh",data,vp+8*i) for i in range(nv)]
    skin = [0]*nv
    for i in range(ns):
        first,count,joint = struct.unpack_from("<3H",data,sp+8*i)
        if first+count > nv or joint > 255:
            raise ValueError("Invalid skin")
        skin[first:first+count] = [joint]*count
    faces = defaultdict(list)
    edges = defaultdict(list)
    neighbors = defaultdict(list)
    for i in range(nf):
        p = fp+i*64
        opcode = data[p+3]
        if opcode not in (0x25,0x2d):
            continue
        size = 3 if opcode == 0x25 else 4
        ids = struct.unpack_from("<4H",data,p+12)[:size]
        if max(ids) >= nv:
            raise ValueError("Invalid vertex")
        uv = data[p+44:p+44+size*2]
        page = struct.unpack_from("<H",data,p+54)[0]
        faces[page].append((ids,uv))
        for a,b,c in ([ids[:3]] if size == 3 else [ids[:3],(ids[2],ids[1],ids[3])]):
            n = None
            if skin[a] == skin[b] == skin[c]:
                n = normal(xyz[a],xyz[b],xyz[c])
                # Weight by the corner angle. Splitting a flat face into more
                # triangles must not pull the normal towards that side.
                for v,j,k in ((a,b,c),(b,c,a),(c,a,b)):
                    left = unit(sub(xyz[j],xyz[v]))
                    right = unit(sub(xyz[k],xyz[v]))
                    angle = math.acos(max(-1.,min(1.,dot(left,right))))
                    neighbors[v].append((n,angle))
            for x,y in ((a,b),(b,c),(c,a)):
                edges[tuple(sorted((x,y)))].append(n)

    @lru_cache(None)
    def midpoint(a,b):
        # Quadratic edge through the midpoint of a cubic point-normal patch.
        # Creases, open seams and mixed-bone patches retain their straight edge.
        zero = (0.,0.,0.)
        pair = edges[a,b]
        if len(pair)!=2 or None in pair or dot(*pair)<(0.61 if prop else 0.26):
            return zero
        def averaged(v):
            local = [tuple(x*angle for x in n) for n,angle in neighbors[v]
                     if min(dot(n,p) for p in pair) > (0.32 if prop else 0.025)]
            return unit(tuple(map(sum,zip(*local)))) if local else unit(tuple(map(sum,zip(*pair))))
        x,y = averaged(a),averaged(b)
        d = sub(xyz[b],xyz[a])
        p,q = dot(d,x),dot(d,y)
        offset = tuple((q*j-p*i)/8 for i,j in zip(x,y))
        length = math.hypot(*offset)
        if length < 0.015:
            return zero
        # Arc midpoint for a circular section with an allowance for shallow
        # curvature. Clamp the radius change near thin or irregular features.
        cosine = min(1.,max(0.,dot(x,y)))
        gain = min(2/(1+math.sqrt(0.5+0.5*cosine)),
                   (0.09 if prop else 0.135)*math.hypot(*d)/length)
        return tuple(v*gain for v in offset)

    for page,records in sorted(faces.items()):
        index = {}
        vertices = bytearray()
        triangles = bytearray()
        curves = set()
        def add(key,point,bone):
            if key not in index:
                index[key] = len(index)
                vertices.extend(struct.pack("<3fB",*point,bone))
            return index[key]
        for ids,uv in records:
            original = [add(v,xyz[v],skin[v]) for v in ids]
            pairs = [(0,1),(1,2),(2,0)]
            if len(ids)==4:
                pairs.extend([(1,3),(3,2)])
            extra = []
            for i,j in pairs:
                a,b = sorted((ids[i],ids[j]))
                delta = midpoint(a,b)
                if any(delta):
                    curves.add((a,b))
                if skin[a]!=skin[b]:
                    extra.append(65535)  # dynamic joint midpoint
                else:
                    point = tuple((x+y)*0.5+z for x,y,z in zip(xyz[a],xyz[b],delta))
                    extra.append(add((a,b),point,skin[a]))
            triangles.extend(struct.pack("<B8s9H",len(ids),uv,*(original+[0]*(4-len(ids))+extra+[65535]*(5-len(extra)))))
        if index and len(index)<65535:
            yield page, len(index), len(records), sum(len(ids)-2 for ids,uv in records), len(curves), vertices+triangles

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    stats = Counter()
    seen = {}
    files = []
    with args.bin.open("rb") as disc, (args.output/"geometry.tsv").open("x",encoding="utf-8") as log:
        print("name\tpage\tpart\tvertices\tfaces\toriginal_triangles\tmaximum_triangles\tcurved_edges",file=log)
        for name,data in archives(disc):
            parts = list(mesh(data,name.startswith("o")))
            if not parts:
                print("Empty or unsupported:",name)
                continue
            stats[name[0]] += 1
            for page,nv,nf,base,curves,payload in parts:
                blob = struct.pack("<HH",nv,nf)+payload
                if blob not in seen:
                    seen[blob]=len(files)
                    files.append(blob)
                    stats["base"] += base
                    stats["curves"] += curves
                print(name,page,seen[blob],nv,nf,base,base*16,curves,sep="\t",file=log)
    with (args.output/"models.psxm").open("xb") as out:
        out.write(struct.pack("<8sI",b"APSMESH1",len(files)))
        out.writelines(files)
    print(len(files),"unique parts,",stats)

if __name__=="__main__":
    main()
