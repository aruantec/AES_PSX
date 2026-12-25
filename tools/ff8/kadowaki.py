"""Build Kadowaki's skinned field mesh from two approved design sheets.

Run in the imports staging directory with Blender 3.6. Source materials live
in ../originals/. All positions are relative to the original p017 rig.
"""
from pathlib import Path
from math import atan2, cos, sin, tau, pi, exp, sqrt
import struct
import sys
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from import_cast import ROOT, ROWS, write_actor

SIDE = 2304
atlas = np.zeros((SIDE,SIDE,4),np.float32)
for name,w,h,y in [('turnaround',1254,1254,0),('concept-01',1536,1024,1264)]:
    image = bpy.data.images.load(str(ROOT.parent/'originals'/f'kadowaki-{name}.png'))
    assert tuple(image.size) == (w,h)
    pixels = np.empty(w*h*4,np.float32)
    image.pixels.foreach_get(pixels)
    atlas[y:y+h,:w] = pixels.reshape(h,w,4)[::-1]

tris = []

def V(j, pos, u, v, sketch=False):
    uv = ((u+.5)/SIDE,(v+.5+1264*sketch)/SIDE)
    return struct.pack('<ffBB4f',*uv,1,j,1.,*pos)

def sheet(n,m,fn):
    for i in range(m+1):
        row = [fn(i,k/n) for k in range(n+1)]
        if i:
            for a in range(n):
                b = a+1
                tris.extend([b'\0'+prev[a]+prev[b]+row[a], b'\0'+row[a]+prev[b]+row[b]])
        prev = row

def oval(j,center,r,uv,n=14,m=9):
    def point(i,u):
        t,a=pi*i/m,tau*u
        d=(sin(t)*cos(a),sin(t)*sin(a),-cos(t))
        p=tuple(x+q*b for x,q,b in zip(center,d,r))
        return V(j,p,*uv(*d))
    sheet(n,m,point)

def head():
    # z, center of the face (before nose/lips), half-width at cheek,
    # x at the widest point and the back of the jaw, sketch midline UV.
    # X is forward, Z down in the field rig. The mandible turns inward
    # beneath the chin independently of the curve of the lower lip.
    bands = [
        (-25,16,10,5,-6,790,159),(-22,20.5,12,5,-7,796,171),
        (-20,22.1,13.3,5,-7,799,188),(-17,22.85,13.9,5,-7,803,222),
        (-14.2,23.2,14,5,-7,806,261),(-12.2,23.25,14.1,5,-7,808,289),
        (-11.3,22.8,14.1,5,-7,809,300),(-10.2,22.18,14.2,5,-7,813,314),
        (-9.3,22,14.25,5,-7,818,325),(-8.1,21.98,14.3,5,-7,823,339),
        (-6.5,22,14.18,5,-7,832,358),(-5,21.98,14.05,5,-6,842,377),
        (-3.75,21.94,13.84,5.1,-5,847,389),(-3.15,21.95,13.65,5.2,-4,848,395),
        (-2.62,22,13.51,5.2,-3,843,401),(-2.2,22.1,13.38,5.2,-2,831,405),
        (-1.7,22.3,13.17,5.3,-1,822,410),(-1.1,22.45,12.96,5.5,0,817,416),
        (-.4,22.5,12.75,5.6,1,815,426),(.7,22.41,12.43,5.9,2,813,439),
        (1.3,22.28,12.26,6.1,2.4,812,445),(1.72,22.19,12.09,6.35,2.9,811,449),
        (2.12,22.1,11.92,6.6,3.55,810,453),(2.46,22,11.7,7,4.2,810,457),
        (2.95,21.88,11.36,7.7,5.2,809,463),(3.45,21.82,10.94,8.5,6.4,808,469),
        (4.12,21.74,10.17,9.7,7.65,807,477),(4.9,21.7,9.17,11.2,9,806,486),
        (5.7,21.69,8.1,12.9,10.45,805,498),(6.67,21.54,6.67,14.6,11.9,801,511),
        (7.4,21.2,5.35,16,13.1,798,520),(7.94,20.6,4.2,17.1,14.2,796,525),
        (8.22,19.91,3,17.9,15.2,793,527),(8.33,18.75,.01,18.5,18.4,791,528)]
    def face(i,u):
        z,front,width,hinge,back,mid,v = bands[i]
        # More meridians at the lips, eyes and nose than under the hair.
        a = abs(2*u-1)
        theta = a*pi/1.5 if a<=.75 else pi*(2*a-1)
        c = cos(theta)
        width *= 1-.125*exp(-((z-2.85)/4.3)**2)
        d = width*sin(theta)
        y = d if u>.5 else -d
        x = hinge + c*((front-hinge) if c>=0 else (hinge-back))
        if c>0:
            x += (1.05+1.0*exp(-((z+6.4)/3.4)**2))*sin(2*theta)**2
            x -= .71*exp(-((d-7.3)/3.7)**2-((z+10.2)/1.73)**2)
            # Rounded bridge and alae, with a soft transition to philtrum.
            x += np.interp(z,[-12,-9,-6,-3.75,-3.15,-2.62,-2.2,-1.7,-1.1,-.4],
                             [0,1.25,2.8,4.22,4.29,3.92,3.1,1.32,.37,0])*exp(-(d/2.12)**2)
            x += 1.24*exp(-((d-2.31)/1.14)**2-((z+2.53)/.95)**2)
            # Fixed resting expression. The corners follow the cheek,
            # the lip seam recedes, the pad of the chin projects below it.
            m = exp(-(d/4.95)**3)
            bow = .22*exp(-((d-1.28)/.84)**2)
            corner = .28*(1-exp(-(d/3.7)**2))
            x += m*(.89*exp(-((z-1.51+bow)/.7)**2)
                    +.88*exp(-((z-2.98)/.72)**2)-.09*exp(-((z-2.12)/.28)**2)
                    -.42*exp(-((z-4.47)/.78)**2)+.18*exp(-((z-6.55)/1.19)**2))
            z += corner*exp(-((z-2)/2.05)**2)
        # Match the near eye, mouth corner and jaw to separate landmarks.
        # Move across the cheek monotonically, even behind the eye.
        eye = exp(-((z+10.45)/3.4)**2)
        lip = exp(-((z-2.15)/2.15)**2)
        k = min(theta/(pi/2),1.)
        chin = max(0,z-2.5)
        edge = 602+max(0,z+2)*3.2+chin*19.7
        landmarks = [mid,mid-22+5*lip,mid-44+9*lip,743+11*lip,714+8*lip,678,640,602]
        nose = max(0,mid-813)
        landmarks[1]-=.72*nose
        landmarks[2]-=nose
        U = np.interp(k,[0,.1,.2,.3,.43,.58,.77,1],landmarks)
        U += (edge-602)*k**1.7
        U = max(U,edge)
        v += (.81*lip-.19*eye)*min(6,d)
        v -= (22-1.9*max(0,z))*k**3
        v -= 2.4*eye*exp(-((d-4.3)/2.4)**2)
        # Follow the drawn jawline from earlobe to chin. Compress the
        # extreme edge only, preserving the colour under the cheekbone.
        limit = np.interp(U,[597,610,632,660,700,745,785,818],[424,456,474,487,503,517,530,526])
        if v>limit-10:
            v=limit-10*exp(-(v-limit+10)/10)
        if c<0:
            U = edge+(-c)*32
            v += 6*(-c)
        if z>2:
            z -= .47*sin(pi*min(1,(z-2)/6.33))*k
        return V(10,(x,y,z),U,v,True)
    sheet(80,len(bands)-1,face)

    # Sweep from the crown to the hairline, then roll the rim into the
    # temples. Each guide describes one meridian from front to nape.
    # angle, hairline xyz, maximum reach at the sides of the skull.
    guides = np.array([
        (0,22.76,0,-20.4,22.76,0),(.18,22.56,3.55,-20.58,22.56,3.55),
        (.4,21.88,7.25,-20.1,21.88,7.25),(.6,20.47,9.93,-19.42,20.47,9.93),
        (.79,18.21,12.34,-18.46,18.21,12.34),(.97,15.4,13.85,-16.3,15.4,13.85),
        (1.13,12.66,14.72,-12.1,12.66,14.72),(1.27,9.35,14.79,-5.27,9.35,15.69),
        (1.37,7.51,14.59,-7.3,7.51,15.94),(1.59,3.4,14.08,-7.38,3.4,16.21),
        (1.78,.74,13.44,-.7,-.5,15.82),(2.,-1.63,11.3,2.15,-4.5,14.92),
        (2.3,-3.6,8.9,3.9,-8.5,12.24),(2.6,-4.69,6.5,4.7,-11,8.67),
        (2.87,-5.52,3.1,5.1,-12.3,4.49),(pi,-5.91,0,5.24,-12.7,0)]).T
    def cap(i,u):
        a = abs(u-.5)*tau
        ex,ey,ez,mx,my = [np.interp(a,guides[0],v) for v in guides[1:]]
        b = min(i/23,1)*np.arccos((-13-ez)/18.62)
        w = max(0,(b-pi/2)/.5)
        w = min(1,w/max(.01,(np.arccos((-13-ez)/18.62)-pi/2)/.5))
        x = 4+(mx-4)*sin(b)+w*w*(ex-4-(mx-4)*sin(b))
        y = my*sin(b)+w*w*(ey-my*sin(b))
        z = -13-18.62*cos(b)
        if ez<-13:
            adj = (1/sqrt(1-((ez+13)/18.62)**2)-1)
            x += (mx-4)*sin(b)*adj
            y += my*sin(b)*adj
        if i>23:
            x -= (x-4)*(.025 if i==24 else .13)
            y *= .975 if i==24 else .87
            z += .08 if i==24 else -.57
        # Profile hair follows the bun rather than radiating from a pole.
        U = 1194+8.22*x-1.42*abs(y)
        sweep = atan2(abs(y),-z-13)/pi
        v = 103+281*sweep-23*exp(-((x-8)/7)**2)*sweep+37*exp(-((x+12)/4.3)**2)
        return V(10,(x,y if u>.5 else -y,z),U,v,True)
    sheet(92,25,cap)
    # Auricle with a raised helix and inset concha.
    for sign in (-1,1):
        def ear(i,u):
            r = [0,.38,.63,.81,.94,1,.91,.48,0][i]
            h = r*sin(u*tau)
            d = r*cos(u*tau)
            x = 4.65+3.16*d*(1-.18*h)+1.2*h
            y = [14.94,15.14,15.37,15.83,15.88,15.62,14.28,12.63,12.35][i]-1.04*d-.05-.12*h
            return V(10,(x,sign*y,-5.33+4.57*h),1227+39*d+13*h,371+54*h,True)
        sheet(24,8,ear)
    oval(10,(-12.03,0,-12.1),(5.5,8.27,9.55),
         lambda x,y,z:(1006+23*x+6*abs(y),288+89*z,True),28,16)

def uniform():
    # One continuous surface across the waist. Negative X is forward on
    # the hip but positive X is forward on the thorax. Split only the hem.
    # z, front/back reach, half width, texture row, projected half width
    rings=[(-63,11.8,11.8,11.8,205,39),(-61.8,14,14,17,208,48),
           (-60,16,16,27,211,60),(-56,18,18,33,224,91),
           (-51,19,20,35,238,108),(-46,22,21,34,252,104),
           (-40,25,21,33,274,100),(-35,27,21,32,291,98),
           (-29,29,21,33,311,96),(-23,29,21.5,33,332,94),
           (-19,28,21.5,32,348,92),(-14,26,21,31,366,88),
           (-9,24,21,30,383,83),(-5,23,20,30,397,81),
           (-2,23.2,20.5,29.8,406,80),(2,23.4,21,30,423,81),
           (7,24,22,32,441,86),(13,25,23,34,467,95),
           (19,26,24,36,490,105),(25,27,25,37,515,113),
           (32,28,25.5,38,544,120),(38,28.5,26,39,568,123),
           (45,29,26,39.5,599,129),(54,29,26,40,644,135),
           (63,29,26,40,689,139),(74,29,26,41,738,144),
           (83,29,26,41.5,785,146),(84,29,26,41.5,790,146)]
    for sign in (-1,1):
        for front in (False,True):
            def panel(i,u):
                z,rx,bx,w,v,r=rings[max(i-1,0)]
                # Keep the front material continuous over the side seam.
                angle=u*(1.985 if front else pi-1.985)
                t=max(0,(z-38)/46)
                start=(.132*t+.005*t*t) if front else 0
                a=angle+start*(1-u)
                if i==0:
                    c=cos(a) if front else -cos(a)
                    # Split UV islands here so the link to the back panel
                    # never interpolates across the blank part of the sheet.
                    uv=322-22*sign*sin(a) if front else 935+22*sign*sin(a)
                    return V(5,(11.5*c,sign*11.5*sin(a),-.3+1.9*c),uv,202)
                y=sign*w*sin(a)
                x=(rx if front else -bx)*cos(a)
                if front and a>pi/2:
                    x=-bx*cos(pi-a)
                elif front:
                    x+=2.9*exp(-((z+26)/12)**2)*sin(2*a)**2
                    x+=.58*exp(-((y+5)/1.9)**2)*max(0,cos(a))
                phase=a if front else pi-a
                x+=cos(phase)*(.46*sin(8*phase+z*.10)+.24*sin(4*phase-z*.15))
                u0=322+max(0,min(1,(v-245)/120))*19
                if front:
                    # Follow the inside of the painted silhouette, including
                    # the hollow under the arm and the flared bottom edge.
                    half=np.interp(v,[187,211,242,300,330,378,408,442,491,550,610,690,790],
                                   [29,57,90,89,85,78,73,81,98,111,121,131,140])
                    edge=322-sign*half
                    gap=23*t*sign
                    uv=u0-gap+(edge-u0+gap)*(.81*sin(u*pi/2)+.19*u)
                    # Preserve the sloping coat hem and keep samples inside
                    # the two panels on either side of the slit.
                    v-=18*t**3*sin(angle)**2
                else:
                    half=np.interp(v,[187,211,242,300,330,378,408,442,491,550,610,690,790],
                                   [28,56,89,90,86,79,75,82,99,111,121,131,140])
                    uv=935+sign*half*sin(angle)*.97
                    v-=17*t**3*sin(angle)**2
                return V(2 if z<0 else 3,(x,y,z) if z<0 else (-x,y,-z),uv,v)
            sheet(24 if front else 16,len(rings),panel)
    def neck(i,u):
        c,s=cos(tau*u),sin(tau*u)
        z,r,v=[(-.3,11.5,202),(-1.77,11.67,199),(-2.2,11.32,198),
               (-2.2,10.36,198),(-2.08,9.87,198),(-2.08,9.87,0),
               (-3.65,9.51,0),(-7,9.16,0),(-12,9.07,0),(-18,9.61,0)][i]
        x,y=r*c,r*s
        z+=1.9*c
        if i>=5:
            shift=min(1.,max(0.,(-z-3.98)/4))
            return V(5,(x+shift,y,z),1226+8.66*x,516+z*3.59+1.81*x,True)
        return V(5,(x,y,z),322-22*s,v)
    # Match the coat meridians at the green collar, including the back.
    def collar(i,u):
        k=abs(2*u-1)*40
        a=1.985*k/24 if k<=24 else 1.985+(pi-1.985)*(k-24)/16
        return neck(i,a/tau if u>.5 else -a/tau)
    sheet(80,9,collar)
    # Skirt follows the hips at the top and each leg at the knees.
    for sign,j in [(-1,12),(1,13)]:
        def skirt(i,u):
            a=pi*u
            z,w,rx,v=[(25,34,25,809),(43,35,25.9,822),(68,36,25,846),
                      (83,35,24,868),(96,35,23,892),(111,35,23,906)][i]
            x=-rx*.92*cos(a)
            y=sign*w*(.8 if i<4 else .969)*sin(a)
            uv=321-107*sign*sin(a)
            if i<4:
                return V(3,(x,y,-z),uv,v)
            return V(j,(x,y-sign*12,40-z),uv,v)
        sheet(28,5,skirt)
    # Close both sides of the skirt between the moving thighs.
    for front in (-1,1):
        def seam(i,u):
            j=12 if u==0 else 13
            level,rx=[(83,24),(96,23),(111,23)][i]
            if i==0:
                return V(3,(front*rx*.92,0,-level),321,868)
            return V(j,(front*rx*.92,12-24*u,40-level),321,868+i*19)
        sheet(1,2,seam)
    # A dark inner layer keeps the overlapping panels closed during turns.
    oval(3,(0,0,-63),(22,26,34),lambda x,y,z:(320-y*88,847+z*38),24,9)

def sleeves():
    for s,j,b,h in [(-1,14,19,24),(1,16,21,25)]:
        # Keep a shared ring around the bending elbow.
        rings=[(11,2,231,124,3),(8,9,238,126,9),(3,12,249,127,13),
               (-4,13.2,270,130,16),(-12,13,295,134,21),(-20,12.7,317,141,25),
               (-29,12,352,150,26),(-37,11.3,375,155,27),(-41,12.7,389,160,29),
               (-44,11.9,397,161,29),(-47,12.5,407,163,28),
               (-50,11.4,414,166,28),(-54,12.1,425,168,28),(-59,11.7,437,171,29),
               (-62,11.5,448,175,27),(-70,11.2,474,187,26),
               (-79,10.7,510,200,25),(-84,10.3,530,210,25),(-85,10.7,535,212,25),
               (-90,10.5,554,218,23),(-90,8.2,565,223,14),(-94,8,570,226,14),
               (-94,6.2,570,226,12),(-94.12,5.25,571,226,5)]
        for front in (True,False):
            def sleeve(i,u):
                z,r,v,offset,span=rings[i]
                angle=pi*(u-.5)
                r+=.73*sin(5*angle+.30*z)*exp(-((z+45)/16)**2)
                x=r*cos(angle)*(-1 if front else 1)
                y=r*sin(angle)
                offset=[116,117,118,121,125,133,141,148,154,158,160,163,167,172,177,188,203,210,212,218,224,225,225,225][i]
                span=[3,6,9,13,16,19,21,21,21,20,20,21,20,20,20,19,18,18,17,14,9,9,8,6][i]
                # Follow the sleeve's diagonal grain across the forearm.
                U=322-s*(offset-2)-y/r*span*.97 + x/r*span*.24
                if i<18:
                    v+=s*(y/r)*span*.46
                # Both sides of the elbow share the same blend. A soft
                # radius prevents the outside from folding into a point.
                if -59<z<-37:
                    w=(z+59)/22
                    grow=1+.14*sin(w*pi)
                    return struct.pack('<ffBB4fB4f',(U+.5)/SIDE,(v+.5)/SIDE,2,
                        j,w,x*grow,y*grow,z,b,1-w,x*grow,y*grow,z+47)
                return V(j if z>=-47 else b,(x,y,z if z>=-47 else z+47),U,v)
            sheet(14,len(rings)-1,sleeve)
        def palm(i,u):
            # Share the cuff's last ring, then follow the hand. This
            # prevents wrist triangles poking through a flat end cap.
            if i==0:
                return V(b,(5.25*cos(tau*u),5.25*sin(tau*u),-47.12),81+6*cos(tau*u),586)
            z,r,q,v=[(-3.2,5.86,4.5,592),(-6,7,4.7,600),
                     (-12,7.2,4,620),(-15,6.65,3,627),(-16,4,2,630)][i-1]
            return V(h,(cos(tau*u)*r,sin(tau*u)*q,z),82+(v-582)*(-.27)+7*cos(tau*u),min(v,611))
        sheet(28,5,palm)
        for k in range(5):
            def finger(i,u):
                a=tau*u
                t=[0,.22,.46,.7,.87,.96,1][i]
                if k==4:
                    x,y,z,r=-4-5*t+1.8*t*t,-s*(1+5*t),-5-13*t,[2.8,2.7,2.45,2.06,1.78,1.18,.01][i]
                else:
                    x=(k-1.5)*(3.48+.12*t)+1.4*t*t
                    y=-s*(.6+3*t*t)
                    z=-12-t*[13,15,14,11][k]
                    r=[2.02,1.87,1.74,1.59,1.46,.96,.04][i]
                return V(h,(x+r*cos(a),y+r*sin(a),z),60+3.1*cos(a),623+30*t)
            sheet(9,6,finger)

def legs():
    for s,j,b in [(-1,17,22),(1,18,23)]:
        def leg(i,u):
            z,rx,ry,v,w=[(8,12,12,920,29),(0,12,12,929,30),(-15,13,12.5,964,34),
                         (-29,12,11,1012,31),(-50,9,8,1081,22),
                         (-63,8,7.3,1128,16),(-77,7.6,7.3,1164,15),(-85,6,6,1174,14)][i]
            return V(j,(rx*cos(tau*u),ry*sin(tau*u),z),261-.76*w*sin(tau*u),v)
        sheet(20,7,leg)
        def shoe(i,u):
            z,xr,yr,c,v=[(-3,9,7,-1,1186),(-6,13,9,-4,1192),(-9,18,9.5,-8,1199),
                         (-12,20,10.1,-10,1208),(-17,20,10,-10,1216),
                         (-18,20.2,10.3,-10,1220),(-20,20.2,10.3,-10,1224),
                         (-20,1,1,-10,1225)][i]
            a=tau*u
            return V(b,(c+.89*xr*cos(a),.92*yr*sin(a),z),260-25*sin(a),v)
        sheet(22,7,shoe)

head()
uniform()
sleeves()
legs()
parts=sorted({int(r['part']) for r in ROWS if r['name']=='p017'})
write_actor('kadowaki',parts,tris,atlas)

