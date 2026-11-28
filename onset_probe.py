"""Source-noise diagnostic: vary turbulence seed only, measure noise-to-signal."""
import sys,json
from pathlib import Path
import numpy as np
from organ import Mouth
from connected import trajectory
from tempo_probe import write_audio
from scipy.io.wavfile import read
tag=sys.argv[1]
p=np.array(json.loads(Path('tempo_results.json').read_text())['poses'])
rows=[];waves=[]
for word in ['아','아가','아마','아다']:
    g=trajectory(word,p)
    def render(seed):
        m=Mouth(rate=24000,contact=True)
        m.state[2]=seed
        return m.speak_frames(g,.94)
    y,z=render(123),render(759)
    n=1440
    noise=np.mean((y[:n]-z[:n])**2)/2
    rows.append(float(10*np.log10(noise/np.mean(y[:n]**2))))
    waves.extend([y,np.zeros(6000)])
write_audio('onset_'+tag,np.concatenate(waves))
print(tag,rows)
