"""Audit attained apertures for the failed listening tokens, frame by frame."""
import json
import numpy as np
from pathlib import Path
from connected import trajectory
from organ import Mouth

poses=np.array(json.loads(Path('tempo_results.json').read_text())['poses'])
for word in json.loads(Path('medial_key.json').read_text(encoding='utf8')):
    m=Mouth(rate=24000,articulate=True)
    aperture=[]
    for g in trajectory(word,poses):
        m.speak_frames(g[None],.94)
        jaw,front,height,lip=m.q[3:7]
        seal=np.clip((height-.91)/.09,0,1)*(1-.35*jaw)
        aperture.append((1-lip**8)*(1-seal**3))
    print(word, round(min(aperture[14:21]),3))
