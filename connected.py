"""External Hangul rehearsal driver for open syllables and nasal codas."""
import json
from pathlib import Path
import numpy as np
from tempo_probe import play,write_audio
from vowels import command

def trajectory(text,poses):
    a,e,i,o,u=poses
    vowels={0:a,4:[.72,.21,.35,.42],5:e,1:e,8:o,13:u,18:[.15,.38,.51,.03],20:i}
    # Posture, adduction, nasal opening. Same motor gestures in every context.
    onsets={0:([.03,.46,1,.02],.48,.02),2:([.05,.9,1,.03],.96,.92),
            3:([.04,.93,1,.02],.48,.02),5:([.08,.91,1,.03],.91,.04),
            6:([.13,.45,.36,1],.97,.94),7:([.12,.48,.35,1],.53,.02),
            9:([.16,.94,.98,.08],.04,.03)}
    frames=[]
    def emit(p,n,voice,nose):
        g=command(p);g[[0,2,7]]=[.76,voice,nose]
        frames.extend([g]*n)
    for char in text.replace(' ',''):
        idx=ord(char)-0xac00
        if not 0<=idx<11172: raise ValueError(char)
        initial,vowel,coda=idx//588,(idx//28)%21,idx%28
        if initial!=11:
            p,v,n=onsets[initial];emit(p,4 if initial==5 else 7,v,n)
        emit(vowels[vowel],14,.97,.04)
        if coda:
            p,v,n=onsets[{4:2,8:5,16:6}[coda]];emit(p,7,v,n)
    g=np.array(frames)
    # Anticipation differs by actuator: lips start rounding ahead of the tongue.
    for j,radius in [(3,2),(4,3),(5,1),(6,4),(7,2)]:
        kernel=np.arange(1,radius+2,dtype=float)[::-1]
        g[:,j]=np.correlate(np.pad(g[:,j],(0,radius),mode='edge'),kernel/kernel.sum(),'valid')
    t=np.linspace(0,1,len(g))
    g[:,1]=np.sqrt((137+16*np.sin(np.pi*t)-23*t-85)/245)
    return g

if __name__=='__main__':
    poses=np.array(json.loads(Path('tempo_results.json').read_text())['poses'])
    for k,text in enumerate(['누나가 바다를 본다','나비가 나무로 간다'],1):
        seq=trajectory(text,poses)
        assert np.array_equal(seq,trajectory(text.replace(' ',''),poses))
        for name,speed in [('normal',1.),('fast',1.35)]:
            y,_=play(seq,speed)
            assert np.isfinite(y).all()
            write_audio(f'unknown{k}_{name}',y)

