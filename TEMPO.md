# 발음과 속도

같은 8개 수치 몸짓의 한국어 연주를 [이전 입](tempo_samples/previous_normal.wav), [새 입](tempo_samples/new_normal.wav), [느리게](tempo_samples/new_slow.wav), [빠르게](tempo_samples/new_fast.wav), [한 문장 안에서 느리게 시작해 빨라지는 버전](tempo_samples/new_changing.wav)으로 들을 수 있다. 파일마다 같은 RMS로 맞췄다. [다섯 모음 듣기](tempo_samples/blind_vowels.wav)는 별도 순서다. [원자료와 모음 정답](tempo_results.json).

직전 버전에서 한 청취자가 이전 8/15, 개선 후 13/15를 기록했다. 개선 후에도 ‘우’는 1/3이었다. 어떤 모음으로 잘못 들었는지는 기록되지 않았다. 이번 연주는 혀·입술 자세를 찾아 ‘우’의 첫 공명을 더 낮추고 ‘오’와 벌렸다. 120 Hz 발성에서 측정한 첫 공명 차이는 33 Hz에서 151 Hz로, 둘째 차이는 63 Hz에서 245 Hz로 늘었다. 음향 차이가 새 청취자의 받아쓰기에 얼마나 도움이 되는지는 아직 미측정이다. 문장은 외부에서 수치로 지휘한 동일 문구다. 새 입은 코로 빠지는 소리와 혀 가까이에서 생기는 마찰·폐쇄가 풀리는 소리를 따로 울리고, 이번 연주에서 조음 강성을 .82에서 .94로 바꿨다. 몸의 변경과 연주 변경이 함께 들어갔다.

Mouth(articulate=True)는 자유로운 8칸 제어를 그대로 받는다. speak_frames는 임의 개수의 10 ms 몸짓을 한 호흡으로 이어 낸다. GestureClock은 수치 운동열을 읽는 속도를 매 호출 바꾼다. 속도 0은 현재 자세를 쥔다. 그동안에도 발성과 호흡은 물리 시간대로 진행된다. 몸이 직접 다음 자세를 만들면 운동열 없이 speak_frames만 써도 된다.

    mouth = Mouth(articulate=True)
    clock = GestureClock(motor_frames)
    while not clock.done:
        frames = clock.take(tempo=current_tempo(), frames=10)
        audio = mouth.speak_frames(frames)

current_tempo는 호출자가 정한다. ATANOR가 어떤 상황에 얼마의 속도를 고를지 학습시키는 정책은 별도 과제다. 0.75배·1배·1.45배에서 문장 길이는 3.90·2.92·2.02초, 같은 고정 음높이 몸짓의 측정 기본주파수는 모두 120 Hz였다. 빠를수록 혀가 목표 자세에 머무를 시간은 짧아진다. 극단적 가속의 명료도는 보장되지 않는다.

재현은 python tempo_probe.py와 python -m unittest -q. 24 kHz, 200 ms 출력 블록의 운동 시계와 합성을 함께 잰 예열 후 데스크톱 CPU p95는 이전 0.449 ms, 새 입 0.415 ms였다. 스피커 지연, 전력, ATANOR 전체 실행 비용은 포함하지 않는다.

## 자기 목소리로 조음을 고칠 수 있는가

사람은 들려오는 모음의 공명을 바꾸면 조음을 보상하고, 턱의 기계적 변화에도 적응한다. 예측하지 못한 포먼트 교란에 대한 반응은 한 연구에서 약 99~143 ms였다. [Houde·Jordan](https://pubmed.ncbi.nlm.nih.gov/9469813/) · [Tremblay 등](https://www.nature.com/articles/nature01710) · [Tourville 등](https://pmc.ncbi.nlm.nih.gov/articles/PMC3658624/).

독립 실험에서 각 자세 주변을 네 방향으로 조금씩 움직여 자기 입의 실제 자세 변화와 소리의 변화를 짝지었다. 목표는 원래 한 번 낸 소리의 16대역 스펙트럼이다. 시험 도중 혀·입술 등의 운동에 숨은 편차를 주고, 같은 편차에서 보정 켬/끔을 짝지었다. 100 ms마다 들은 소리로 다음 동작을 보정했다. 5모음 × 8교란, 600 ms째의 평균 스펙트럼 오차는 0.6195 → 0.1826 (38/40 개선), 보정기가 직접 보지 않은 F1·F2 로그거리도 0.1734 → 0.0557 (39/40 개선)이었다. 단일 합성 입의 지속음 측정이다. 국소 교정에 미리 쓴 발성이 필요하며, 연결 발화의 짧은 자음에서는 이전 소리를 뒤늦게 고치는 문제를 아직 풀지 않았다. 이 실험 보정기는 위 문장 음원이나 ATANOR의 실시간 정책에 들어 있지 않다. 재현은 python feedback_probe.py. [짝별 원자료](feedback_results.json).

## 연결 발음 청취 후속

한 청취자가 이전 문장을 알아들었고 ‘아이바’, ‘우유(이유)을’, ‘마시여요’에 가깝다고 보고했다. [이전 연주](tempo_samples/new_normal.wav)와 [조음 타이밍 수정](tempo_samples/phrased_normal.wav)은 2.92초이며 같은 기본주파수 명령과 같은 발성기관을 사용한다. [빠른 연주](tempo_samples/phrased_fast.wav)는 2.02초다. 이전 연주에서 ‘셔’ 앞부분에 70 ms 동안 ‘이’ 자세를 유지하던 것을 20 ms로 줄였다. ‘가’의 막힘이 풀릴 때 입술 둥글림을 늦추고, ‘를’의 앞뒤 혀 접촉과 가운데 입술 자세를 나누었다. 사람이 연주를 조정한 한 문장의 시험이다. 새 판의 자연스러움과 다른 문장으로의 일반화는 미측정이다. python phrasing_probe.py로 재현한다.

지난 6개 가운데 자음의 블라인드 결과는 청취자 1명이 모두 식별하기 어렵다고 답했다. 억지로 붙인 음절을 자음별 정답률로 해석하지 않는다. aperture_probe.py는 해당 몸짓을 다시 실행해 중간 자음 시작 뒤 70 ms 안의 최소 구강 개방 계수를 출력한다. 이 수는 모델 내부의 음향 이득으로, 해부학적 면적 측정값이 아니다.
