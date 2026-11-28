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
