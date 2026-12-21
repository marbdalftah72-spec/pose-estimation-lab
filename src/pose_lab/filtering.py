"""Temporal filtering for keypoint streams: moving average, EMA, median, 1-Euro."""
from __future__ import annotations
import math, statistics

def moving_average(values,window=3):
    if window<1: raise ValueError("window must be >= 1")
    vals=list(values); out=[]
    for i in range(len(vals)):
        lo=max(0,i-window+1); out.append(sum(vals[lo:i+1])/(i-lo+1))
    return out
def exponential_smoothing(values,alpha=0.5):
    if not 0<alpha<=1: raise ValueError("alpha must be in (0,1]")
    out=[]; prev=None
    for v in values:
        prev=v if prev is None else alpha*v+(1-alpha)*prev; out.append(prev)
    return out
def median_filter(values,window=3):
    if window<1 or window%2==0: raise ValueError("window must be odd and >= 1")
    vals=list(values); half=window//2; out=[]
    for i in range(len(vals)):
        out.append(statistics.median(vals[max(0,i-half):i+half+1]))
    return out

class OneEuroFilter:
    """One-Euro filter (Casiez et al.) for a single scalar stream."""
    def __init__(self,min_cutoff=1.0,beta=0.0,d_cutoff=1.0):
        self.min_cutoff=min_cutoff; self.beta=beta; self.d_cutoff=d_cutoff
        self._x=None; self._dx=0.0; self._t=None
    @staticmethod
    def _alpha(cutoff,dt):
        tau=1.0/(2*math.pi*cutoff); return 1.0/(1.0+tau/dt)
    def __call__(self,x,timestamp):
        if self._x is None:
            self._x=x; self._t=timestamp; return x
        dt=timestamp-self._t
        if dt<=0: raise ValueError("timestamps must increase")
        dx=(x-self._x)/dt
        a_d=self._alpha(self.d_cutoff,dt)
        self._dx=a_d*dx+(1-a_d)*self._dx
        cutoff=self.min_cutoff+self.beta*abs(self._dx)
        a=self._alpha(cutoff,dt)
        self._x=a*x+(1-a)*self._x; self._t=timestamp
        return self._x
    def reset(self): self._x=None; self._dx=0.0; self._t=None

def smooth_pose_sequence(poses,alpha=0.5):
    """EMA-smooth every keypoint coordinate across a pose sequence."""
    if not poses: return []
    out=[poses[0].copy()]; prev={k.name:(k.x,k.y) for k in poses[0].keypoints}
    for pose in poses[1:]:
        p=pose.copy()
        for k in p.keypoints:
            if k.name in prev:
                px,py=prev[k.name]
                k.x=alpha*k.x+(1-alpha)*px; k.y=alpha*k.y+(1-alpha)*py
            prev[k.name]=(k.x,k.y)
        out.append(p)
    return out
def kalman_1d(values,process_noise=0.01,measurement_noise=0.1):
    """Simple scalar Kalman filter; returns filtered estimates."""
    if not values: return []
    x=float(values[0]); p=1.0; out=[x]
    for z in values[1:]:
        p=p+process_noise
        gain=p/(p+measurement_noise)
        x=x+gain*(z-x); p=(1-gain)*p; out.append(x)
    return out
