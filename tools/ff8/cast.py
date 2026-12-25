"""Generate skinned FFVIII field replacements from geometry.tsv and models.psxm.

python cast.py MODEL_FOLDER CAST_FOLDER
Place the matching square 3x3 portrait material in CAST_FOLDER/faces.png.
Coordinates are local to the field head joint (+X forward, -Z up).
"""
import csv
from hashlib import sha256
from math import cos, sin, tau, pi, exp, sqrt
from pathlib import Path
import struct
import argparse
from body import encode_body

# Atlas order, head bone, field archive variants, base hair colour, proportion
CAST = [
    ("Squall", 10, [*range(8),52], (61,38,28), 1.0),
    ("Quistis", 10, [18,19,20,21,50], (194,148,79), .91),
    ("Rinoa", 11, [22,23,24,25,26,51], (35,26,27), .88),
    ("Selphie", 10, [27,28,29,30], (122,66,33), .89),
    ("Zell", 10, [9,10,11,12,14], (202,156,78), .96),
    ("Irvine", 11, [15,16,17], (113,69,44), .97),
    ("Seifer", 19, [*range(32,38),65], (185,151,92), 1.02),
    ("Kadowaki", 10, ["p017"], (37,33,24), 1.02),
    ("Laguna", 11, [43,44,71], (38,34,32), .99),
    ("Squall (infirmary)", 10, [49,53], (61,38,28), 1.0),
]

# Bone-space proportions. Lateral width also applies to the scalp, spectacles,
# bandage and ears. Jaw and chin controls act only below the cheekbone.
#     width, jaw, chin, length below eyes, nose, socket, eye spacing, cheek cut
PROFILE = [
    (.920,.905,.84,1.115,4.10,.81,.975,.85), # Squall
    (.888,.860,.77,1.105,3.54,.63,.985,.74), # Quistis
    (.920,.885,.79,1.065,3.28,.52,1.01,.50), # Rinoa
    (.940,.899,.83,1.025,3.10,.47,1.04,.38), # Selphie
    (.945,.959,.90,1.055,3.79,.73,.975,.73), # Zell
    (.906,.917,.85,1.130,4.24,.75,.960,.91), # Irvine
    (.952,.991,.94,1.086,4.18,.92,.975,.92), # Seifer
    (.969,.982,.91,1.030,3.65,.71,.970,.56), # Kadowaki
    (.931,.936,.88,1.099,4.00,.78,.985,.79), # Laguna
]

def tint(rgb, gain, light=0):
    return tuple(min(255,max(0,round(c*gain+light))) for c in rgb)

def mix(a,b,t):
    return tuple(x+(y-x)*t for x,y in zip(a,b))

def unit(a):
    s=max(.00001,sqrt(sum(v*v for v in a)))
    return tuple(v/s for v in a)

def cross(a,b):
    x,y,z=a
    u,v,w=b
    return y*w-z*v,z*u-x*w,x*v-y*u

def curve(nodes,t):
    while len(nodes)>1:
        nodes=[mix(a,b,t) for a,b in zip(nodes,nodes[1:])]
    return nodes[0]

def tex_y(z,slot):
    eye=[.304,.315,.32,.27,.273,.26,.255,.28,.255][slot]
    points=[(-38,.02),(-20,.024),(-11,eye),(-3,.625),(2.6,.833),(8,.973),(12,.975)]
    for (a,y),(b,q) in zip(points,points[1:]):
        if z<=b:
            return y+(q-y)*(z-a)/(b-a)
    return .975

class Head:
    def __init__(self,index):
        self.slot=index%9
        self.vertices=[]
        self.faces=[]
        self.hair=CAST[index][3]
        self.scale=CAST[index][4]*(.975 if self.slot in (0,1) else 1.)
        self.sculpt()
        if self.slot in (0,1):
            self.parted_hair()
            if index==9:
                self.gauze()
            if self.slot==1:
                self.glasses()
        else:
            self.crown()
            self.locks()

    def vertex(self,p,c,uv=(-1.,-1.)):
        x,y,z=p
        if hasattr(self,"slot"):
            y*=PROFILE[self.slot][0]
        self.vertices.append((x*self.scale,y*self.scale,z*self.scale,*uv,*c))
        return len(self.vertices)-1

    def surface(self,n,m,fn,wrap=True):
        prev=[]
        for i in range(m+1):
            row=[fn(i/m,j/n) for j in range(n if wrap else n+1)]
            if prev:
                for j in range(n):
                    k=(j+1)%len(row)
                    self.faces.extend([(prev[j],prev[k],row[j]),(row[j],prev[k],row[k])])
            prev=row

    def oval(self,p,r,color,n=12,m=8):
        def point(t,u):
            a,b=pi*t,tau*u
            normal=(sin(a)*cos(b),sin(a)*sin(b),-cos(a))
            pos=tuple(x+y*z for x,y,z in zip(p,r,normal))
            return self.vertex(pos,tint(color,.80+.2*normal[0]-.21*normal[2]))
        self.surface(n,m,point)

    def sculpt(self):
        # z, back and front extent, half width. Chin moves forward under the mouth.
        bands=[(-32,2,7,3),(-29,-7,15,11),(-25,-12,19,14),(-21,-14,21,15),
               (-18,-14,22,15.4),(-15,-14,22.4,15.7),(-13,-14,22,15.8),
               (-11,-14,21.5,15.9),(-9,-13,21.7,16),(-7,-12,22,15.9),
               (-5,-11,21.8,15.5),(-3,-9,21.7,15),(-2,-8,21.6,14.8),
               (-1,-6,21.8,14.4),(1,-3,21.9,13.8),(2.5,0,22.1,13.1),
               (4,3,21.5,12),(6,7,21.1,10.3),(8,11,21,7),(9,14,20,4.7),(9.7,17,18,1)]
        slot=self.slot
        _,jaw,chin,lower,nose,socket,spacing,cut=PROFILE[slot]
        def face(t,u):
            z,back,front,w=bands[round(t*(len(bands)-1))]
            a=u*tau
            c=cos(a)
            taper=min(1,max(0,(z+7)/8))
            tip=min(1,max(0,(z-1)/7))
            w*=1+(jaw-1)*taper+(chin-jaw)*tip
            # Plane changes from cheek to mandible. Leave the orbital rim
            # and mouth centre intact while pulling in the lower side planes.
            hollow=exp(-((z+1.6)/3.45)**2)
            w-=cut*hollow*.65
            y=w*sin(a)
            x=(back+front)/2+(front-back)*c/2
            if c>0:
                plane=sin(2*a)**2
                x+=(1.08+.63*exp(-((z+7.7)/2.35)**2)-cut*hollow)*plane
                x+=nose*exp(-(y/2.32)**2-((z+3.45)/(5 if z<-3 else 1.65))**2)
                x-=socket*exp(-((abs(y)-7*spacing)/3.7)**2-((z+11)/2.5)**2)
                x+=.42*exp(-((abs(y)-6)/4.3)**2-((z+14.7)/1.9)**2)
                x+=.53*tip*exp(-(y/4.5)**2)
                x+=.47*exp(-((z-2.7)/1.45)**2-(y/5.4)**2)
            v=tex_y(z,slot)
            span=28.5*spacing*(1-.09*taper)
            tx=min(.987,max(.013,.5-y/span))
            if c<.24:
                tx=.016 if y>0 else .984
                v=.58
            gain=.73+.26*max(0,c)-.12*max(0,z-4)/6-.05*sin(a)
            if c>0:
                gain*=1-.12*cut*hollow*sin(2*a)**2+.05*exp(-((z+7.2)/2.3)**2)*sin(2*a)**2
            gain*=1-.098*exp(-((z+17)/4)**2)-.095*max(0,(z-3)/6)
            # Map the portrait using the rest landmarks before lengthening
            # the lower face so lids and lip animation track the new profile.
            z+=max(0,z+11)*(lower-1)
            if slot==7:
                gain*=1.045
            return self.vertex((x,y,z),tint((255,251,248),gain),((slot%3+tx)/3,(slot//3+v)/3))
        self.surface(48,len(bands)-1,face)
        for side in (-1,1):
            self.oval((4,side*15.3,-7),(3.8,2.4,5.6),(213,148,112))
            self.oval((4.8,side*17,-7.2),(2.3,.85,3.8),(164,91,70),10,5)
            if slot in (1,2,4,8):
                self.oval((5,side*16.8,-2.5),(.86,.95,1.18),(217,210,194),8,4)

    def crown(self):
        def cap(t,u):
            a=u*tau
            c=cos(a)
            edge=1.56-.7*c-.18*cos(2*a)+.24
            if self.slot in (4,6,7):
                edge-=.09
            b=t*edge
            side=1.0 if self.slot in (4,6,7) else 1.045
            x=4+20.1*sin(b)*c
            y=17.45*side*sin(b)*sin(a)
            z=-14-22.6*cos(b)
            g=.63+.42*cos(b)+.19*c+.105*sin(a*13+t*3)
            return self.vertex((x,y,z),tint(self.hair,g))
        self.surface(40,11,cap)

    def tube(self,nodes,r,color=None,axis=(0,1,0),flat=.5,taper=True,n=6,m=8):
        # Tapered locks with an elliptical cross section and a strand highlight.
        color=color or self.hair
        def point(t,u):
            p=curve(nodes,t)
            tangent=unit(tuple(b-a for a,b in zip(curve(nodes,t-.001),curve(nodes,t+.001))))
            v=unit(cross(tangent,axis))
            w=unit(cross(v,tangent))
            width=r*(max(.005,1-t**1.8)**.83*(.64+.53*sin(pi*t)) if taper else 1)
            pos=tuple(p[i]+width*(cos(tau*u)*w[i]+flat*sin(tau*u)*v[i]) for i in range(3))
            key=.5+.5*sin(tau*u)
            sheen=exp(-((t-.36)/.15)**2)*key**4 if taper else 0
            return self.vertex(pos,tint(color,.56+.52*key+.18*sin(pi*t)+.23*sheen,19*sheen))
        self.surface(n,m,point)

    def gauze(self):
        def point(t,u):
            a=(u-.5)*pi
            return self.vertex((4+19*cos(a),16.6*sin(a),-20+4.1*t+1.6*sin(a)),
                               tint((245,235,219),(.87+.11*cos(a))*(.85 if t in (0,1) else 1)))
        self.surface(28,4,point,False)

    def locks(self):
        slot=self.slot
        # A swept shell of overlapping curved locks. Keep the centre part open.
        for j in range(24):
            a=(j+.5)*tau/24
            x,y=cos(a),sin(a)
            if x>.66 and slot not in (4,6,7):
                continue
            lift=1.6*sin(3*j)
            tip=-6-12*x+lift
            if slot in (2,8,5) and x<.3:
                tip+=18
            if slot==3:
                tip+=6
            radius=18.9 if slot in (4,6,7) else 20.2
            path=[(6,0,-34.2),(3+radius*x,18*y,-41+lift),
                  (3+1.16*radius*x,22*y,-22+lift),(3+radius*x,17*y,tip)]
            if slot==3 and x<.3:
                path.extend([(2+20*x,22*y,tip+2),(-2+26*x,36*y,tip-9)])
            if slot in (4,6,7):
                path=[(17,5*y,-27),(11+17*x,18*y,-40),(-1+19*x,20*y,-22),(-4+16*x,16*y,tip)]
            self.tube(path,4.75,tint(self.hair,.86+.18*cos(7*j)),(-y,x,0),.57,m=10)
        if slot in (2,3,5,8):
            for side in (-1,1):
                for i in range(5):
                    a=i/4
                    spread=(6 if slot==0 else 8)+a*12
                    end=-11+12*a+2*sin(5*i+side)
                    if slot==2:
                        end+=10*a
                    if slot==1:
                        end-=5
                    self.tube([(9,-2,-33),(25,side*(3+8*a),-38+4*a),
                               (32-a*13,side*(spread+2),-21),(26-14*a,side*spread,end)],
                              3.5,tint(self.hair,1.04-.18*cos(6*a)),(a,side*(1-a),0),.56,m=11)
            if slot==8:
                for j in range(3):
                    self.tube([(9,-6,-32),(26+j,-8,-32),(29-j,-1,-18),(26+j,2+j*1.6,-4-j*3)],
                              2.45-j*.46,tint(self.hair,1.1-.14*j),m=11)
        if slot==4:
            for j in range(11):
                y=sin(j*3.88)
                self.tube([(8,9*y,-27),(15,14*y,-37),(18-2.7*j,13*y,-54+4*cos(j))],
                          4.15,tint(self.hair,1+.14*cos(j)),flat=.8)
        elif slot==5:
            self.hat()
        elif slot==6:
            for j in range(-4,5):
                self.tube([(19,3*j,-22),(29,4*j,-31),(14,3*j,-45),(-6,3*j,-33)],
                          3,tint(self.hair,1+.14*cos(j)),flat=.82)
        elif slot==7:
            self.oval((-14,0,-22),(9,11,10),self.hair,18,10)
            for i in range(8):
                a=tau*i/8
                self.tube([(-9,6*cos(a),-22+6*sin(a)),(-22,12*cos(a),-22+12*sin(a)),
                           (-24,0,-22)],3,axis=(0,-sin(a),cos(a)),flat=.65)

    def parted_hair(self):
        # Continuous scalp from the part to the nape. Each half follows a
        # swept arc. A single shared hairline replaces intersecting cylinders.
        tied=self.slot==1
        brown=(80,49,32)
        gold=(190,137,65)
        base=gold if tied else brown
        def scalp(t,u):
            a=tau*u
            c=cos(a)
            theta=1.84-.78*c-.067*cos(2*a)
            if tied:
                theta-=.085
            b=t*theta
            drift=(.135 if tied else .23)*sin(b)+.03*sin(5*a)*t
            phi=a+drift
            ridge=.72*sin(11*a+.5*sin(a)*t)+.38*sin(23*a+2*t)
            volume=sin(b)*(1+ridge*(.015 if tied else .038))
            x=3.0+(20.6 if tied else 22.1)*volume*cos(phi)
            y=(18.0 if tied else 19.4)*volume*sin(phi)-2.4*(1-t)**2
            z=-13-(21.8 if tied else 23.2)*cos(b)+.43*ridge*sin(b)
            gain=.68+.25*cos(b)+.16*c+.09*ridge
            return self.vertex((x,y,z),tint(base,gain),(-3-u*30,t))
        self.surface(104,23,scalp,False)
        def blade(path,width,side,shade,seed,steps=13):
            # Cambered ribbons carry continuous root-to-tip strand coordinates.
            def lock(t,u):
                x,y,z=curve(path,t)
                d=2*u-1
                w=width*(.32+.82*sin(pi*t)**.68)*(1-t**4)
                bulge=1.35*(1-d*d)*sin(pi*t)
                dx,dy=(.95*t,side*(1-t))
                x+=d*w*dx+bulge*.5*t
                y+=d*w*dy+side*bulge*t
                z-=bulge*(1-t)
                gain=shade*(.79+.29*(1-d*d)+.13*sin(3*t)-.19*t*t)
                return self.vertex((x,y,z),tint(base,gain),(-3-seed-u*1.35,t))
            self.surface(7,steps,lock,False)
        for side in (-1,1):
            # Broad cascading locks over either temple. Different part widths,
            # sweep, length and flyaways break up the silhouette.
            for j in range(8):
                r=j/7
                lift=1.5*sin(j*3.7+side)
                if tied:
                    path=[(12-14*r,-3,-32),(25-18*r,side*12,-36),
                          (22-22*r,side*21,-25),(6-20*r,side*18,-13),
                          (-12-6*r,side*6,-20+lift)]
                else:
                    path=[(13-20*r,-2,-35),(25-28*r,side*11,-42+lift),
                          (25-34*r,side*24,-22+lift),(13-31*r,side*21,-12+lift),
                          (8-25*r,side*(17+3*sin(j*5)),1+lift+4*r)]
                blade(path,4.0,side,.88+.19*cos(j*2.7),j*1.65)
            if not tied:
                for j in range(7):
                    k=j/6
                    blade([(2,0,-34),(-12,side*13,-36),(-20,side*19*k,-19),
                           (-20+7*k,side*(7+11*k),5+6*cos(3*j))],3.4,side,.83,11+j)
            # Temple fringe. Side locks extend past the cheek on Quistis.
            for j in range(4):
                r=j/3
                end= -11-6*r if not tied else 7-6*r
                blade([(12,-3,-33),(24,side*4-4,-35-3*r),
                       (31-4*r,side*12,-24),(23-3*r,side*(12+4*r),-14),
                       (18-4*r,side*(15+1.9*r),end+side*2)],3.3-r,side,
                      1+.17*sin(j*4+side),6+j*2)
        if tied:
            self.oval((-13,0,-29),(9,9,8),(132,77,32),22,14)
            self.oval((-14,0,-31),(9.7,9.3,2),(135,39,23),20,6)
            for i in range(10):
                a=tau*i/10
                blade([(-9,0,-26),(-22,12*cos(a),-27+9*sin(a)),
                       (-19,12*cos(a),-38+6*sin(a)),(-13,0,-38)],3.9,1 if i<5 else -1,1,i)
        else:
            for side in (-1,1):
                for i in range(5):
                    u=i/4
                    blade([(7,-2,-35),(20-25*u,side*16,-41+3*u),
                           (21-31*u,side*22,-20),(10-31*u,side*(23+2*cos(i*4)),-12-6*u)],
                          2.45,side,1+.11*cos(i*3),9+i)
            # Off-centre forelock, sweeping across the bandage.
            for j in range(3):
                blade([(9,-4,-34),(21,-6,-37),(28,-5+j,-26),
                       (28,1+j,-21),(24,4+2*j,-10-3*j)],2.3-.42*j,1,1+.12*j,17+j)

    def glasses(self):
        metal=(90,71,52)
        for side in (-1,1):
            def ring(t,u):
                a=t*tau
                r=.38*cos(u*tau)
                y=side*(7.5+(6.4+r)*cos(a))
                return self.vertex((25.1-.024*y*y+.38*sin(u*tau),y,-10.7+(3.8+r)*sin(a)),
                                   tint(metal,1-.34*sin(a)))
            self.surface(5,24,ring)
            self.tube([(20.4,side*13.9,-11),(13,side*16,-12),(4,side*16,-11)],
                      .36,metal,axis=(0,0,1),taper=False,flat=1,m=5)
        self.tube([(25.1,-1.2,-11),(25.3,0,-12),(25.1,1.2,-11)],.34,metal,
                  axis=(0,0,1),taper=False,flat=1,m=4)

    def hat(self):
        # Rolled sides of the leather brim and a pinched crown.
        rings=[(0,-23,0),(31,-23,-5),(31,-24,-5),(19,-24,0),
               (19,-25,0),(18.7,-28,0),(18.4,-29,0),(17,-40,0),(12,-43,0),(0,-40,0)]
        def profile(t,u):
            i=round(t*(len(rings)-1))
            radius,z,roll=rings[i]
            a=tau*u
            color=(55,36,26) if i in (4,5) else (122,75,47)
            return self.vertex((3+radius*cos(a),.9*radius*sin(a),z+roll*sin(a)**2),
                               tint(color,.78+.14*cos(a)+.21*(i in (2,6,8))))
        self.surface(40,len(rings)-1,profile)

    def encode(self):
        return (struct.pack("<HH",len(self.vertices),len(self.faces))+
                b"".join(struct.pack("<5f3B",*row) for row in self.vertices)+
                b"".join(struct.pack("<3H",*tri) for tri in self.faces))

class Hand(Head):
    """Wrist cuff, metacarpal pad, opposed thumb and four curved fingers."""
    def __init__(self,slot,side):
        self.vertices=[]
        self.faces=[]
        self.scale=[.91,.80,.83,.8,.96,.93,.92,.84,.92][slot]
        glove=slot in (0,4,5,6)
        leather=(35,32,36) if slot!=5 else (100,65,41)
        skin=(229,170,134)
        color=leather if glove else skin
        self.oval((0,0,-1.7),(6.1,4.6,6.3),color,14)
        self.oval((-.4,0,-9),(7.7,4.35,8.85),color,18,10)
        if glove:
            self.oval((0,0,-2),(6.4,4.75,2.3),tint(color,.73))
        for i,x in enumerate((-5.6,-2.05,1.55,4.95)):
            length=[14.4,15.2,13.8,11.5][i]
            end=-14-length
            bend=side*(3.25+1.15*i)
            self.oval((x,-.4*side,-13),(2.18,2.95,3.28),color)
            self.tube([(x,0,-13),(x*1.08,-side,-18),
                       (x*1.13,bend*.32,end+1),(x*1.05,bend,end)],
                      1.78-i*.075,skin if slot==4 else color,axis=(1,0,0),
                      flat=1.08,taper=False,n=9,m=8)
            self.oval((x*1.05,bend,end),(1.72-i*.07,1.7,1.7),skin if slot==4 else color,9,5)
        self.oval((-5,side*1.7,-9),(4.1,3.85,5.6),color)
        self.tube([(-5,side,-6),(-10,side*3,-9),(-10.2,side*4,-14),(-9.2,side*6.4,-17.1)],
                  2.45,color,axis=(1,0,0),flat=.94,taper=False,n=10)
        self.oval((-9.2,side*6.4,-17.1),(2.38,2.32,2.4),color)

def generate(src,dest):
    data=(src/"models.psxm").read_bytes()
    if data[:8]!=b"APSMESH1":
        raise ValueError("Expected an APSMESH1 field pack")
    names={f"d{k:03}" if isinstance(k,int) else k:index
           for index,(_,_,variants,_,_) in enumerate(CAST) for k in variants}
    with (src/"geometry.tsv").open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    # Each costume can span several independent texture pages.
    payloads={}
    parts={}
    start=12
    for i in range(struct.unpack_from("<I",data,8)[0]):
        nv,nf=struct.unpack_from("<HH",data,start)
        payloads[i]=(nv,memoryview(data)[start+4:start+4+13*nv+27*nf])
        bones=data[start+16:start+4+13*nv:13]
        start+=4+13*nv+27*nf
        for row in rows:
            name=row["name"]
            if int(row["part"])!=i or name not in names:
                continue
            slot=names[name]
            bone=CAST[slot][1]
            slim=int(name in ("d000","d001","d004","d007","d049","d052","d053") and bones.count(14)>=10)
            parts.setdefault(i,(bone,slot,slim | (2 if name in ('d020','d050') else 0)))
    if start!=len(data):
        raise ValueError("Invalid field pack size")
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"cast.psxc").open("wb") as out:
        out.write(struct.pack("<8s32sHH",b"APSCAST2",sha256(data).digest(),len(CAST)+18,len(parts)))
        for i,(name,*_) in enumerate(CAST):
            model=Head(i)
            out.write(model.encode())
            print(name,len(model.faces),"triangles, parts",[p for p,v in parts.items() if v[1]==i])
        for slot in range(9):
            for side in (1,-1):
                out.write(Hand(slot,side).encode())
        for part,binding in parts.items():
            out.write(struct.pack("<HBBB",part,*binding))
            bone,index,slim=binding
            nv,page=payloads[part]
            out.write(encode_body(page,index%9,bone,slim & 1,nv))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models",type=Path)
    parser.add_argument("cast",type=Path)
    options=parser.parse_args()
    generate(options.models,options.cast)

