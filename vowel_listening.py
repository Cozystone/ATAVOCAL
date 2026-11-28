"""Build a portable, offline, anonymous listening sheet from fresh motor trials."""

import base64
import io
import json
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from vowels import RATE, LETTERS, OUT, level, vowel


def wav_url(y):
    f = io.BytesIO()
    write(f, RATE, np.rint(y * 32767).astype("<i2"))
    return "data:audio/wav;base64," + base64.b64encode(f.getvalue()).decode()


def main():
    results = json.loads(Path("vowel_results.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(19273)
    items = []
    levels = [[], []]
    for mode, key in enumerate(("old_poses", "new_poses")):
        for i, p in enumerate(results[key]):
            for _ in range(3):
                y = level(
                    vowel(bool(mode), np.clip(p + rng.uniform(-0.023, 0.023, 4), 0, 1))
                )
                levels[mode].append(20 * np.log10(np.sqrt(np.mean(y[2400:7200] ** 2))))
                items.append([mode, i, wav_url(y)])
    print("plateau spread dB:", [np.ptp(x) for x in levels])
    rng.shuffle(items)
    # Browser also randomizes the trial order on each opening.
    html = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>ATAVOCAL 듣기</title>
    <style>body{max-width:680px;margin:8vh auto;font:20px system-ui;padding:16px}button{font:inherit;margin:6px;padding:10px}pre{white-space:pre-wrap}</style>
    <h1>어떤 모음이 들렸나요?</h1><p>새 입과 이전 입을 섞었습니다. 들린 대로 고르세요. 끝에서 결과가 나옵니다.</p>
    <p id="progress"></p><audio id="player" controls></audio><p id="buttons"></p><pre id="report"></pre>
    <script>const trials=ITEMS, letters=['아','에','이','오','우','모르겠음'];let idx=0;
    for(let i=trials.length-1;i>0;i--){let j=Math.floor(Math.random()*(i+1));[trials[i],trials[j]]=[trials[j],trials[i]]}
    let scored=[Array(5).fill(0),Array(5).fill(0)];
    function show(){if(idx===trials.length){buttons.replaceChildren();player.remove();progress.textContent='완료';
    report.textContent=scored.map((s,i)=>(i?'새 입':'이전 입')+'  '+s.reduce((a,b)=>a+b,0)+'/15\\n'+s.map((v,j)=>letters[j]+' '+v+'/3').join('   ')).join('\\n\\n');return}
    progress.textContent=(idx+1)+' / '+trials.length;player.src=trials[idx][2];buttons.replaceChildren();
    letters.forEach((v,j)=>{let b=document.createElement('button');b.textContent=v;b.onclick=()=>{if(j===trials[idx][1])scored[trials[idx][0]][j]++;idx++;show()};buttons.append(b)})}show()</script>"""
    (OUT / "listen.html").write_text(
        html.replace("ITEMS", json.dumps(items)), encoding="utf8"
    )


if __name__ == "__main__":
    main()
