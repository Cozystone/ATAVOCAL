"""Numeric, deterministic vocal organ. The body never opens a device or a file."""
import math
import numpy as np
from numba import njit


@njit
def _render(q, velocity, state, right, left, goal, stiffness, load, rate, out):
    n = len(right)
    areas = np.empty(n)
    reflections = np.empty(n-1)
    step = rate // 100
    for t in range(0, len(out), step):
        g = goal[t // step]
        k = stiffness[t // step]
        for j in range(8):
            # Exact critically damped spring under a constant drive over 10 ms.
            w = 10 + 74*k[j]
            offset = q[j]-g[j]
            carry = velocity[j]+w*offset
            decay = math.exp(-.01*w)
            q[j] = g[j]+(offset+.01*carry)*decay
            velocity[j] = (velocity[j]-.01*w*carry)*decay
            q[j] = min(1., max(0., q[j]))
        drive, tension, voice, jaw, place, tongue, lip, velum = q
        flow = max(0., 2*drive-1) * state[0] ** .5
        state[0] = min(1.,max(0.,state[0]+.01*(max(0.,1-2*drive)*.85-flow*.45)))
        pitch = (85 + 245*tension*tension + 22*load) * (1+.014*load*math.sin(state[5]))
        state[5] = (state[5]+.01*math.tau*5.3) % math.tau
        for j in range(n):
            x = (j+.5)/n
            area = (.8+1.7*jaw*x) * (1-.96*tongue*math.exp(-((x-.25-.52*place)/.14)**2))
            areas[j] = max(.004, area * (1-.996*lip**3*x**9))
        for j in range(n-1):
            reflections[j] = (areas[j]-areas[j+1])/(areas[j]+areas[j+1])
        aperture = min(1.,areas[-1]*(1-lip**8))
        trapped = flow*(1-aperture)
        release = max(0.,state[6]-trapped)
        state[6] += .38*(trapped-state[6])
        for i in range(t,t+step):
            state[1] = (state[1]+pitch/rate)%1.
            phase = state[1]
            glottis = math.sin(math.pi*phase/.64)**2 if phase < .64 else 0.
            state[2] = (1664525*int(state[2])+1013904223)%4294967296
            noise = state[2]/2147483648.-1.
            source = flow*(voice*(glottis-.32)+(.04+.35*(1-voice)+.08*load)*noise)
            old = right[0]
            right[0] = source+.72*left[0]
            for j in range(n-1):
                scattered = reflections[j]*(old+left[j+1])
                arriving = right[j+1]
                right[j+1] = .994*(old-scattered)
                left[j] = .994*(left[j+1]+scattered)
                old = arriving
            left[-1] = -(.78+.19*(1-aperture))*old
            state[3] += (1-math.exp(-math.tau*350/rate))*(old-state[3])
            radiation = aperture*old + velum*.55*state[3]
            out[i] = math.tanh(3*(radiation-.91*state[4])+noise*release*math.exp(-5*(i-t)/step))
            state[4] = radiation


class Mouth:
    def __init__(self, rate=16000, size=1., sections=None):
        if rate not in (16000,24000,48000) or not .7 <= size <= 1.5:
            raise ValueError("unsupported sample rate or tract scale")
        n = round(rate*.17*size/343) if sections is None else sections
        if not isinstance(n,int) or not 3 <= n <= 64:
            raise ValueError("invalid section count")
        self.rate = rate
        self.q = np.full(8,.5)
        self.velocity = np.zeros(8)
        self.state = np.array([1.,0.,123.,0.,0.,0.,0.])
        self.right = np.zeros(n)
        self.left = np.zeros(n)

    @property
    def posture(self):
        return np.r_[self.q,self.state[0]]

    def speak(self, goal, stiffness=.55, load=0.):
        # One command or twenty overlapping-control frames per beat.
        shape = (20,8)
        goal = np.broadcast_to(np.asarray(goal,dtype=float),shape)
        k = np.broadcast_to(np.asarray(stiffness,dtype=float),shape)
        if not (np.isfinite(goal).all() and np.isfinite(k).all() and np.isfinite(load)):
            raise ValueError("nonfinite drive")
        out = np.empty(self.rate//5,np.float32)
        _render(self.q,self.velocity,self.state,self.right,self.left,
                goal.clip(0,1),k.clip(0,1),float(np.clip(load,0,1)),self.rate,out)
        return out


class Ear:
    def __init__(self, rate):
        self.rate = rate
        n = rate//20
        self.window = np.hanning(n)
        self.bands = np.maximum.accumulate(np.round(np.geomspace(2,n//2,17)).astype(int))

    def hear(self, samples):
        frames = samples.reshape(4,-1)
        spectrum = np.abs(np.fft.rfft(frames*self.window)) / self.window.sum()
        bands = [np.log1p(180*spectrum[:,a:max(a+1,b)].mean())
                 for a,b in zip(self.bands[:-1],self.bands[1:])]
        envelope = np.log1p(10*np.sqrt((frames**2).mean(1)))
        # Periodicity cue from the observed waveform, never the glottal setting.
        corr = np.fft.irfft(np.abs(np.fft.rfft(frames[-1]*self.window,n=2*len(self.window)))**2)
        lo,hi=self.rate//400,self.rate//65
        lag=lo+np.argmax(corr[lo:hi])
        strength=np.clip(corr[lag]/max(corr[0],1e-12),0,1)
        return np.r_[bands,envelope,strength,strength*self.rate/(400*lag)]
