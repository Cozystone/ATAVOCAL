"""External acoustic inversion and blind assets. Labels do not enter Mouth."""
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from scipy.signal import correlate,resample_poly
from scipy.linalg import solve_toeplitz
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from organ import Mouth
from timbre_probe import pitch
from scipy.io.wavfile import write

OUT=Path('vowel_samples')
RATE=24000
LETTERS=list('아에이오우')
CAL=np.array([[740,1159],[455,1987],[279,2294],[370,698],[330,814]])
EXTERNAL=np.array([[793,1261],[611,2031],[307,2134],[389,740],[326,773]])
TENSION=np.sqrt((120-85)/245)


def command(p):
    return np.array([.79,TENSION,.99,*p,.04])


def vowel(clear,p):
    m=Mouth(rate=RATE,resonant=True,clear=clear)
    g=command(p)
    # Common warm-in; keep the 0.4 s steady sample, not the transition.
    m.speak(g)
    return np.r_[m.speak(g),m.speak(g)]


def acoustics(y):
    x=resample_poly(y[len(y)//2-1200:len(y)//2+1200],1,3).astype(float)
    x=np.r_[x[0],x[1:]-.96*x[:-1]]*np.hamming(len(x))
    ac=correlate(x,x,method="fft")[len(x)-1:]
    pairs=[]
    for order in (8,10,12):
        roots=np.roots(np.r_[1.,-solve_toeplitz(ac[:order],ac[1:order+1])])
        hz=np.angle(roots)*4000/np.pi
        bw=-np.log(np.abs(roots))*8000/np.pi
        poles=np.sort(hz[(hz>160)&(hz<3600)&(bw<650)])
        if len(poles)>=2:
            pairs.append(poles[:2])
    if not pairs:
        return np.array([np.nan,np.nan])
    return np.median(pairs,axis=0)


def invert(clear):
    poses=qmc.Sobol(4,scramble=True,seed=411).random_base2(10)
    poses=poses*np.array([.94,.98,.85,.88])+.01
    measured=np.array([acoustics(vowel(clear,p)) for p in poses])
    loss=np.linalg.norm(np.log(measured[:,None,:]/CAL),axis=2)
    return poses[np.nanargmin(loss,axis=0)]


def level(y):
    # Exact RMS on the played token including ramps. No within-token compression.
    y=y.copy()
    ramp=np.linspace(0,1,240)
    y[:240]*=ramp
    y[-240:]*=ramp[::-1]
    return y*.09/np.sqrt(np.mean(y*y))


def save(name,y):
    if np.max(abs(y))>1:
        raise ValueError("clipping")
    write(OUT/name,RATE,np.rint(y*32767).astype('<i2'))


def evaluate(clear,poses):
    rng=np.random.default_rng(1417)
    rows=[]
    for i,p in enumerate(poses):
        for _ in range(32):
            q=np.clip(p+rng.uniform(-.023,.023,4),0,1)
            y=level(vowel(clear,q))
            ff=acoustics(y)
            distance=np.linalg.norm(np.log(ff/EXTERNAL),axis=1)
            predicted=int(distance.argmin()) if np.isfinite(ff).all() else -1
            rows.append([i,predicted,*ff,pitch(y[2400:4800])[0],20*np.log10(np.sqrt(np.mean(y*y)))])
    return rows


def sentence(clear,poses):
    # External performance score: 아이가 우유를 마셔요. Mouth never accepts text.
    a,e,i,o,u=poses
    neutral=(e+u)*.5
    oral_back=[.08,.18,1.,.02]
    lateral=[.27,.89,.94,.10]
    hiss=[.16,.98,.98,.10]
    closed=[.18,.47,.38,1.]
    eo=[.72,.21,.35,.42]
    events=[(.10,neutral,0,.20,.1),(.23,a,.98,.77,.05),(.21,i,.98,.76,.04),
            (.07,oral_back,.08,.76,.02),(.24,a,.96,.78,.05),(.09,neutral,0,.35,.08),
            (.22,u,.97,.77,.04),(.09,i,.96,.73,.08),(.19,u,.96,.77,.07),
            (.045,lateral,.86,.72,.24),(.12,neutral,.95,.74,.07),(.06,lateral,.91,.72,.18),
            (.10,closed,.95,.76,.93),(.24,a,.98,.79,.12),(.105,hiss,.04,.84,.03),
            (.07,i,.86,.75,.03),(.20,eo,.96,.79,.04),(.09,i,.94,.75,.09),
            (.34,o,.98,.76,.08),(.12,neutral,.2,.38,.06)]
    cmds=[]
    for duration,p,voicing,breath,nose in events:
        g=command(p);g[[0,2,7]]=[breath,voicing,nose]
        cmds.extend([g.copy() for _ in range(round(100*duration))])
    g=np.array(cmds)
    t=np.linspace(0,1,len(g))
    hz=np.interp(t,[0,.12,.29,.46,.57,.73,.86,1],[125,152,132,160,129,145,136,105])
    g[:,1]=np.sqrt((hz-85)/245)
    g=np.pad(g,((0,(-len(g))%20),(0,0)),mode='edge')
    m=Mouth(rate=RATE,resonant=True,clear=clear)
    return np.concatenate([m.speak(frame,.82) for frame in g.reshape(-1,20,8)])


def bench():
    rng=np.random.default_rng(42)
    seq=rng.random((100,8))
    costs=[[],[]]; elapsed=[[],[]]
    for r in range(12):
        for k in ([1,0] if r%2 else [0,1]):
            m=Mouth(rate=RATE,resonant=True,clear=bool(k));m.speak(seq[0])
            start=time.process_time_ns()
            for g in seq:
                t=time.perf_counter_ns();m.speak(g)
                costs[k].append((time.perf_counter_ns()-t)/1e6)
            elapsed[k].append((time.process_time_ns()-start)/1e6/20)
    return [dict(p95_ms=float(np.percentile(c,95)),cpu_ms_per_s=float(np.mean(e))) for c,e in zip(costs,elapsed)]


def main():
    OUT.mkdir(exist_ok=True)
    old,new=[invert(k) for k in (False,True)]
    result=dict(old_poses=old.tolist(),new_poses=new.tolist())
    for tag,k,p in [('before',False,old),('after',True,new),('matched_before',False,new)]:
        rows=evaluate(k,p);result[tag]=rows
        print(tag,[round(np.mean([v[0]==v[1] for v in rows if v[0]==i]),2) for i in range(5)])
    rng=np.random.default_rng(9457)
    order=rng.permutation(5)
    gap=np.zeros(4800)
    for tag,clear,poses in [('before',False,old),('after',True,new),('matched_before',False,new)]:
        tones=[level(vowel(clear,p)) for p in poses]
        save(tag+'.wav',np.concatenate([np.r_[tones[i],gap] for i in order]))
        y=sentence(clear,poses)
        save(tag+'_sentence.wav',level(y))
    result['key']=[LETTERS[i] for i in order]
    result['cost']=bench(); print(result['cost'])
    Path('vowel_pilot.json').write_text(json.dumps(result,ensure_ascii=False,default=float),encoding='utf-8')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()

