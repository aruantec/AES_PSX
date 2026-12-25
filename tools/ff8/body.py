"""Fitted, weighted field body meshes. Coordinates are in the individual
joint spaces of the companion PSXM. Keep material seams and the guest's
ordering-table boundaries by emitting a separate index span per primitive.
"""
from collections import defaultdict
from math import hypot, sin, cos, exp, atan2, sqrt
from struct import pack, iter_unpack

# Upper arms, forearms, thighs, shins, footwear, hands. Field rigs use
# different numbering even when the characters share an animation.
RIGS = [
    ((14,15),(18,19),(12,13),(16,17),(20,21),(22,23)),
    ((14,17),(20,23),(12,13),(18,19),(24,25),(26,27)),
    ((16,18),(22,24),(14,15),(20,21),(25,26),(27,29)),
    ((14,16),(19,21),(12,13),(17,18),(22,23),(24,25)),
    ((14,15),(18,19),(12,13),(16,17),(20,21),(22,23)),
    ((18,22),(25,29),(16,17),(23,24),(30,31),(32,34)),
    ((28,29),(36,37),(22,23),(30,31),(38,39),(40,41)),
    ((14,16),(19,21),(12,13),(17,18),(22,23),(24,25)),
    ((16,19),(23,25),(14,15),(21,22),(26,27),(28,29)),
]
# Waist, upper sleeve, cuff, thigh, calf, fabric relief.
CUT = [
    (.94,.84,.88,.95,.94,.88), (.94,.94,.92,.98,.96,.35),
    (.95,1.00,.97,.99,.96,.22), (.96,1.00,.99,.98,.97,.14),
    (.96,.96,.94,.92,.92,.90), (.94,.96,.94,.96,.95,.62),
    (.94,.94,.92,.93,.95,.62), (.97,.91,.94,.98,.99,.54),
    (.96,.92,.91,.93,.94,.78),
]

def diff(p,q):
    return tuple(x-y for x,y in zip(p,q))

def norm(p):
    d=max(hypot(*p),.0001)
    return tuple(x/d for x in p)

def clamp(t):
    return min(1.,max(0.,t))

def bell(x):
    return exp(-x*x)

def profile(slot,kind,p,slim):
    """Sculpt silhouette and local detail. Do not move contact surfaces."""
    x,y,z=p
    waist,upper,cuff,thigh,calf,cloth=CUT[slot]
    value=1
    if kind in (0,1,2,3):
        length=(46,48,74,96)[kind]
        t=clamp(-z/length)
        angle=atan2(y,x)
        if kind==0:
            s=upper+.068*bell((t-.18)*4)+.036*bell((t-.51)*6)
            s-=((.145 if slim else .065)*t)
        elif kind==1:
            s=cuff+(.06 if not slim else -.16)*(1-t)+.043*bell((t-.33)*6)
            s-=.058*bell((t-.8)*9)
        elif kind==2:
            s=thigh+.045*bell((t-.28)*4)-.046*t
        else:
            s=calf+.056*bell((t-.26)*5)-.046*bell((t-.66)*6)+.047*t**3
        if slot==7 and kind==2:
            s=1.0
        # Bias wrinkles toward the elbow, cuff, knee and boot top.
        bend=(bell((t-.89)*6) if kind in (0,2) else
              bell((t-.15)*6)+.67*bell((t-.83)*9))
        relief=cloth*bend*sin(t*34+1.9*sin(angle)+.35*cos(3*angle))
        s+=.034*relief
        value+=.093*relief+.045*cos(angle*2-.65)
        return (x*s,y*s,z),value
    if kind==4:
        # Keep the original sole plane. Round the toe and pull in the instep.
        toe=clamp((-x-15)/20)
        return (x+.95*toe*toe,y*(1-.09*toe**3),z),1-.055*toe
    if kind==6:
        t=clamp(-z/65)
        s=waist+(1-waist)*clamp(t*1.6)
        drape=.026*cloth*sin(.38*z+.145*y)*bell((t-.27)*4)
        return (x*(s+drape),y*s,z),1+2.8*drape
    if kind==7:
        s=1-.035*bell(z/18)
        return (x*s,y*s,z),1
    return p,1

def encode_body(data,slot,head,slim,nv):
    rig=RIGS[slot]
    roles={b:j for j,pair in enumerate(rig) for b in pair}
    roles.update({2:6,3:7})
    vertices=list(iter_unpack("<3fB",data[:13*nv]))
    faces=list(iter_unpack("<9s9H",data[13*nv:]))
    # Weld in joint space, including page-local UV splits.
    points={}
    original={}
    shaped={}
    for key,*ids in faces:
        for index in ids[:key[0]]:
            p=vertices[index]
            bone=p[3]
            original[index]=p
            points.setdefault(p,index)
            shaped[index]=profile(slot,roles.get(bone,8),p[:3],slim)
    grid=[(4-i-j,j,i) for i in range(5) for j in range(5-i)]
    triangles=[]
    neighbors=defaultdict(set)
    for k,(key,*ids) in enumerate(faces):
        ids=[points[original[j]] for j in ids[:key[0]]]
        if all(vertices[j][3]==head for j in ids):
            continue
        tris=[ids[:3]]
        if len(ids)==4:
            tris.append(ids[1:])
        triangles.append((k,tris))
        for tri in tris:
            for a,b in zip(tri,tri[1:]+tri[:1]):
                if vertices[a][3]==vertices[b][3]:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
    # A mild relaxation of the sparse control cage removes pointed elbows,
    # angular shoulders and hard corners on skirts without shrinking seams.
    rest={}
    for index,(p,light) in shaped.items():
        kind=roles.get(vertices[index][3],8)
        close=[shaped[j][0] for j in sorted(neighbors[index]) if hypot(*diff(shaped[j][0],p))<28]
        if kind in (0,1,2,3,6,7) and len(close)>=3:
            d=tuple(sum(a)/len(close)-b for a,b in zip(zip(*close),p))
            g=min(.145,1.25/max(.001,hypot(*d)))
            p=tuple(v+g*q for v,q in zip(p,d))
        rest[index]=(p,light)

    nodes={}
    payload=bytearray()
    indices=bytearray()
    def node(tri,weights):
        links=defaultdict(int)
        for j,w in zip(tri,weights):
            if w:
                links[j]+=w
        key=tuple(sorted(links.items()))
        if key in nodes:
            return nodes[key]
        nodes[key]=len(nodes)
        groups=defaultdict(list)
        for j,w in key:
            groups[vertices[j][3]].append((j,w))
        light=0
        skin=[]
        for bone,items in groups.items():
            total=sum(w for j,w in items)
            ps=[(vertices[j][:3],w/total) for j,w in items]
            p=tuple(sum(v[i]*w for v,w in ps) for i in range(3))
            kind=roles.get(bone,8)
            base,value=profile(slot,kind,p,slim)
            # Round limb sections, conserving the artist's major/minor radii.
            # Coarse triangular facets otherwise cut straight across the muscle.
            curved=[0.,0.,0.]
            if kind in (0,1,2,3,6,7,4):
                axes=(1,2) if kind==4 else (0,1)
                center=-14 if kind==4 else 0
                x,y=p[axes[0]],p[axes[1]]-center
                mean=sum(hypot(v[axes[0]],v[axes[1]]-center)*w for v,w in ps)
                r=hypot(x,y)
                if r>.58*mean and r>2:
                    mult=(.72,.77,.71,.76,.53,0,.39,.45)[kind]
                    arc=min((mean-r)*mult,2.1)
                    curved[axes[0]]=arc*x/r
                    curved[axes[1]]=arc*y/r
                    value+=.038*arc
            raw=tuple(sum(shaped[j][0][i]*w/total for j,w in items) for i in range(3))
            shift=tuple(curved[i]+base[i]-raw[i] for i in range(3))
            light+=total*value/4
            for j,w in items:
                offset=diff(rest[j][0],vertices[j][:3])
                skin.append((j,w,*(round((q+d)*64) for q,d in zip(offset,shift))))
        payload.extend(pack('<BB',len(skin),round(light*128)))
        for link in skin:
            payload.extend(pack('<HB3h',*link))
        return nodes[key]
    for k,tris in triangles:
        row=[node(tri,t) for tri in tris for t in grid]
        indices.extend(pack('<H',k)+pack('<%dH'%len(row),*row))
    return (pack('<4BHH',*rig[-1],10+2*slot,11+2*slot,len(nodes),len(triangles))+
            payload+indices)

