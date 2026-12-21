"""2D/3D geometry primitives for pose estimation."""
from __future__ import annotations
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Vec2:
    x: float; y: float
    def __add__(self,o): return Vec2(self.x+o.x,self.y+o.y)
    def __sub__(self,o): return Vec2(self.x-o.x,self.y-o.y)
    def __mul__(self,s): return Vec2(self.x*s,self.y*s)
    __rmul__=__mul__
    def dot(self,o): return self.x*o.x+self.y*o.y
    def norm(self): return math.hypot(self.x,self.y)
    def normalized(self):
        n=self.norm()
        return Vec2(0.0,0.0) if n==0 else Vec2(self.x/n,self.y/n)
    def to_tuple(self): return (self.x,self.y)

def distance(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])
def midpoint(a,b): return ((a[0]+b[0])/2.0,(a[1]+b[1])/2.0)
def centroid(points):
    pts=list(points)
    if not pts: raise ValueError("centroid of empty sequence")
    return (sum(p[0] for p in pts)/len(pts), sum(p[1] for p in pts)/len(pts))
def bounding_box(points):
    pts=list(points)
    if not pts: raise ValueError("bounding_box of empty sequence")
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    return (min(xs),min(ys),max(xs),max(ys))
def bbox_area(box): return max(0.0,box[2]-box[0])*max(0.0,box[3]-box[1])
def bbox_center(box): return ((box[0]+box[2])/2.0,(box[1]+box[3])/2.0)
def angle_between(u,v):
    """Angle in degrees between vectors u and v (tuples)."""
    nu=math.hypot(*u); nv=math.hypot(*v)
    if nu==0 or nv==0: raise ValueError("zero-length vector")
    c=max(-1.0,min(1.0,(u[0]*v[0]+u[1]*v[1])/(nu*nv)))
    return math.degrees(math.acos(c))
def angle_at_vertex(a,b,c):
    """Angle ABC in degrees, vertex at b."""
    return angle_between((a[0]-b[0],a[1]-b[1]),(c[0]-b[0],c[1]-b[1]))
def rotate_point(p,degrees,center=(0.0,0.0)):
    r=math.radians(degrees); cos_r,sin_r=math.cos(r),math.sin(r)
    x,y=p[0]-center[0],p[1]-center[1]
    return (center[0]+x*cos_r-y*sin_r, center[1]+x*sin_r+y*cos_r)
def lerp(a,b,t):
    if not 0.0<=t<=1.0: raise ValueError("t must be in [0,1]")
    return (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t)
def clamp(v,lo,hi): return max(lo,min(hi,v))
