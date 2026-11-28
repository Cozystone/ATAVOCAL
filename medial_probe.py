"""Listen for a medial consonant with identical vowel context and pitch drive."""
import json
from pathlib import Path
import numpy as np
from connected import trajectory
from tempo_probe import play,write_audio
from vowels import RATE

def main():
    poses=np.array(json.loads(Path('tempo_results.json').read_text())['poses'])
    rng=np.random.default_rng(4938)
    tokens=[]
    key=[]
    candidates=['아바','아다','아가','아마','아나','아라']
    for index in rng.permutation(len(candidates)):
        word=candidates[index]
        drives=trajectory(word,poses)
        drives[:,1]=np.sqrt((125-85)/245)
        y,_=play(drives,1.)
        tokens.extend([y,np.zeros(RATE//3)])
        key.append(word)
    write_audio('medial_blind',np.concatenate(tokens))
    Path('medial_key.json').write_text(json.dumps(key,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':
    main()
