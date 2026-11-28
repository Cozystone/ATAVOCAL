"""Assessor-only hand-scored prompts: an upper-bound probe, never an organ input."""

import json
from pathlib import Path
import numpy as np
from timbre_probe import NAMES, OUT, render, wav


def transition(a, b, start, span, t):
    mix = np.clip((t - start) / span, 0, 1)
    mix = mix * mix * (3 - 2 * mix)
    return a + (b - a) * mix[:, None]


def build():
    # Jaw opening, tongue advance/elevation and lip rounding. Shared numeric postures.
    open_a = np.array([0.94, 0.43, 0.15, 0.06])
    high_i = np.array([0.14, 0.98, 0.96, 0.06])
    round_u = np.array([0.15, 0.18, 0.86, 0.84])
    mid_o = np.array([0.43, 0.21, 0.61, 0.76])
    mid_e = np.array([0.46, 0.88, 0.65, 0.12])
    glide = np.array([0.11, 0.16, 0.94, 0.95])
    prompts = [
        ("ko", "아이", [open_a, high_i]),
        ("ko", "오이", [mid_o, high_i]),
        ("ko", "아우", [open_a, round_u]),
        ("ko", "우유", [round_u, high_i, round_u]),
        ("en", "we", [glide, high_i]),
        ("en", "way", [glide, mid_e, high_i]),
        ("en", "woe", [glide, mid_o, round_u]),
        ("en", "why", [glide, open_a, high_i]),
    ]
    t = np.arange(80) / 100
    rows = []
    rng = np.random.default_rng(9173)
    for lang, word, poses in prompts:
        for name in NAMES:
            score = np.tile(
                np.array([0.77, 0.52, 0.97, 0.5, 0.5, 0.5, 0.5, 0.09]), (80, 1)
            )
            score[:, 0] = np.interp(
                t, [0, 0.06, 0.15, 0.58, 0.74], [0.44, 0.69, 0.82, 0.80, 0.44]
            )
            score[:, 1] = np.interp(t, [0, 0.18, 0.45, 0.75], [0.47, 0.62, 0.54, 0.38])
            score[:, 3:7] = poses[0]
            if lang == "ko":
                score[:, 3:7] = transition(poses[0], poses[1], 0.28, 0.12, t)
                score[:, 2] = np.interp(
                    t, [0, 0.25, 0.32, 0.42, 0.75], [0.05, 0.98, 0.52, 0.98, 0.94]
                )
                if len(poses) == 3:
                    score[:, 3:7] += (
                        transition(poses[1], poses[2], 0.38, 0.12, t) - poses[1]
                    )
            else:
                score[:, 3:7] = transition(poses[0], poses[1], 0.08, 0.15, t)
                if len(poses) == 3:
                    score[:, 3:7] += (
                        transition(poses[1], poses[2], 0.34, 0.24, t) - poses[1]
                    )
            token = rng.bytes(4).hex() + ".wav"
            wav(token, render(name, score), 0.9)
            rows.append(dict(lang=lang, word=word, model=name, file=token))
    rng.shuffle(rows)
    script = json.dumps(rows, ensure_ascii=False)
    page = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>ATAVOCAL 청취</title>
<style>body{max-width:42rem;margin:3rem auto;padding:1rem;font:18px system-ui}button,select{font:inherit;padding:.4rem}audio{display:block;margin:1rem 0}</style>
<h1>영어·한국어 청취</h1><p>먼저 들린 말을 적고 자연스러움을 1~5로 매겨 주세요. 안 들리면 빈칸으로 넘겨도 됩니다. 16개 응답 뒤 정답과 두 입의 결과를 보여 줍니다. 응답은 이 창에만 있습니다.</p>
<p id="stage"></p><audio controls></audio><input aria-label="들린 말"><select aria-label="자연스러움"><option value="">평점 생략</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select> <button>기록</button><pre id="result"></pre>
<script>const rows=DATA; let i=0; const ans=[]; const el=s=>document.querySelector(s);
function show(){el('#stage').textContent=(i+1)+'/16 · '+(rows[i].lang=='ko'?'한국어':'English');el('audio').src='timbre_samples/'+rows[i].file;el('input').value='';el('select').value=''}
el('button').onclick=()=>{ans.push([el('input').value.trim().toLowerCase(),el('select').value]);if(++i<rows.length){show();return}
el('button').disabled=true;const lines=[];for (const m of ['previous','resonant'])for(const l of ['ko','en']){
const ix=rows.map((r,j)=>r.model==m&&r.lang==l?j:-1).filter(j=>j>=0);const scores=ix.map(j=>ans[j][1]).filter(Boolean).map(Number);
lines.push(m+' '+l+' · 전사 '+ix.filter(j=>ans[j][0]==rows[j].word).length+'/4 · 평점 '+(scores.length?(scores.reduce((a,b)=>a+b,0)/scores.length).toFixed(2):'—'))}
rows.forEach((r,j)=>lines.push((j+1)+'. '+r.word+' / '+(ans[j][0]||'—')));el('#result').textContent=lines.join('\\n')};show()</script></html>"""
    Path("listening.html").write_text(page.replace("DATA", script), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build()
