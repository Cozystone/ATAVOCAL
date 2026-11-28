"""Context-weighted Korean rehearsal timing. No changes to mouth or audio playback."""
import json
from pathlib import Path
import numpy as np
from connected import trajectory
from tempo_probe import play,write_audio


def phrasing(text,poses):
    base=trajectory(text,poses)
    chars=text.replace(' ','')
    edges=[0]
    nuclei=[]
    for ch in chars:
        idx=ord(ch)-0xac00
        onset,coda=idx//588,idx%28
        lead=0 if onset==11 else 4 if onset==5 else 7
        nuclei.append(edges[-1]+lead)
        edges.append(edges[-1]+lead+14+7*bool(coda))
    assert edges[-1]==len(base)
    # Allocate more time to arrive at distant articulations. Preserve the
    # utterance's real duration so a slower rendition cannot win by default.
    weights=np.ones(len(base))
    breath=np.zeros(len(base))
    for i,start in enumerate(nuclei):
        end=edges[i+1]
        travel=np.linalg.norm(base[start+5,3:7]-base[max(start-5,0),3:7])
        weights[start:start+14]=.74+.30*travel+.48*(i==len(chars)-1)
        weights[edges[i]:start]=1.12
        phase=np.linspace(0,1,end-edges[i])
        breath[edges[i]:end]=(.018+.024*travel)*np.sin(np.pi*phase)-.013
    base[:,0]+=breath
    # Approximate breath groups with word boundaries near the midpoint. Do
    # not insert silence. Declarative contour only.
    words=text.split()
    breaks=np.cumsum([len(w) for w in words])[:-1]
    mid=edges[min(breaks,key=lambda n:abs(n-len(chars)/2))] if len(breaks) else 0
    for left,right in zip(([0,mid] if mid else [0]),([mid,len(base)] if mid else [len(base)])):
        phase=np.arange(right-left)/max(1,right-left-1)
        initial=(ord(chars[edges.index(left)])-0xac00)//588
        hz=np.interp(phase,[0,.28,.71,1],[151 if initial==9 else 128,151,133,109 if right==len(base) else 148])
        base[left:right,1]=np.sqrt((hz-85)/245)
    axis=np.cumsum(weights)-weights/2
    points=np.linspace(axis[0],axis[-1],len(base))
    return np.column_stack([np.interp(points,axis,col) for col in base.T])


if __name__=='__main__':
    poses=np.array(json.loads(Path('tempo_results.json').read_text())['poses'])
    for n,text in enumerate(['사슴이 바다로 간다','어머니가 나무를 본다'],1):
        for tag,fn in [('old',trajectory),('new',phrasing)]:
            g=fn(text,poses)
            for speed,scale in [('normal',1.),('fast',1.35)]:
                audio,_=play(g,scale)
                assert np.isfinite(audio).all()
                write_audio(f'context{n}_{tag}_{speed}',audio)
                print(n,tag,speed,len(audio)/24000)
