# CHIMERA 발성 몸체

원본 전체를 upstream/chimera 서브모듈의 68b4bc7b68c33a458ec784f3f58a76672f1c7a19에 고정했다. 원본 UI, 한국어 가창 계획기, CLI, Rust 물리 엔진과 라이선스는 그 안에 있다. ATANOR가 사용할 주 접면은 chimera_native.ChimeraMouth다. 기존 VocalBridge(...,backend="chimera")는 이전 8채널 학습기의 호환 시험용이다. 기존 호출의 기본 backend는 legacy다.

    git submodule update --init --recursive
    cargo build --locked --release --manifest-path upstream/chimera/Cargo.toml -p chimera-wasm -p chimera-cli

Python이 같은 호스트의 네이티브 공유 라이브러리를 로드한다. 별도 빌드 경로를 쓰면 ATAVOCAL_CHIMERA_LIB에 완전한 라이브러리 경로를 지정한다. Windows x64로 검증했다. 음원 합성 중 네트워크·브라우저·GPU는 필요하지 않다.

    import numpy as np
    from chimera_native import ChimeraMouth
    mouth = ChimeraMouth()
    buffer = np.empty(480, np.float32)   # 48 kHz, 10 ms
    try:
        mouth.motor(np.full(30, .5))    # 예시 운동 벡터
        mouth.render_into(buffer)       # 같은 몸, 이어지는 시계
        positions, source = mouth.sense()
        airway = mouth.airway()         # 필요한 관측 때만
    finally:
        mouth.close()

숫자 30개는 원본 순서의 조음 17개, 음원 설정 12개, 호흡 게이트 하나다. 조음은 턱, 혀몸 X·Y, 혀끝 X·Y·말림, 혀뿌리, 입술 벌림·돌출·너비, 순치 접촉, 연구개, 후두, 후두 입구, 가성대, 혀 옆길, 혀등이다. 음원은 f0, glide, pressure, breathiness, tension, fry, roughness, vibrato depth/rate, drift, voiced, brightness 순서다. voiced만 문턱이 있는 원본 스위치다. motor는 전부 0~1, set_targets는 원본 단위와 NaN(해당 목표 유지)을 받는다. sense는 실제 도달한 17개 조음 위치와 F0·폐압·유성 상태를, airway는 인두·구강 단면 및 연구개와 소음의 내부 계측을 반환한다. 세밀한 계측은 학습자에게 자동 주입하지 않는다. 듣기에는 출력 PCM을 귀에 연결한다. 참조 가창이나 글자 입력은 학습자의 운동 경로 바깥이다. 한 인스턴스를 한 몸이 단일 스레드에서 소유한다. 가창 점수나 웹 조작까지 같은 Python 래퍼에 복제하지 않았다.

## 성능 경계

원본 CLI로 기존 ‘우리’ 가창 파일을 다시 생성한 WAV SHA256은 af34208f1db9fd7092d2b21f4f4bc33126792af9945bdfffea4ca69965c5d7b5로 두 파일이 동일했다. 48 kHz 원본 모형을 계속 구동하고, 대상 변경·소리 읽기·몸 감각 조회를 별개 호출로 열었다. 출력 배열을 재사용한다. 완전 무복사는 아니다. 네이티브 출력 버퍼에서 호출자의 배열로 옮긴다.

Ryzen 9 9950X3D의 단일 몸에서 100 ms 합성 호출 p95 약 14.1 ms. 2.4초짜리 같은 운동열을 10 ms와 120 ms 블록으로 읽어도 PCM은 비트 일치했다. 이 비교에서 CPU 시간 이득은 재현되지 않았다. 같은 목표라도 음원 설정까지 무조건 매번 다시 쓰는 조건은 음원이 달라졌다. 따라서 출력 분할만 바꾸고 운동 명령의 시각을 보존한다. [원자료](chimera_bench.json)

같은 고정 소스를 호스트 전용으로 빌드해 비교할 수 있다. 별도 CARGO_TARGET_DIR에서 RUSTFLAGS="-C target-cpu=native"로 위 빌드를 실행하고 python chimera_cpu_probe.py portable-library native-library 로 시험한다. 해당 호스트용 바이너리만 사용한다. 40개 운동 2쌍에서 최대 샘플 차이 0이었고, 양쪽 쌍 모두 중앙 시간이 감소했다. 다른 호스트·다른 명령·모든 음색의 동등성은 미검증이다. [원자료](chimera_cpu_results.json)

python vowel_energy.py --chimera 는 Windows RAPL CPU 패키지의 누적 에너지를 읽는다. 구형 8채널 경로로 같은 원본 몸을 반복 사용한 데스크톱 처리량 측정이며 mode 0과 1은 복제 인스턴스다. 유휴 차감 후 8구간의 중앙값은 합성 음성 1초당 1.95 J, 범위 −1.03~5.51 J였다. 다른 부하와 기준 전력 변화가 커서 안경 전력이나 빌드 간 에너지 절감으로 해석할 수 없다. [원자료](chimera_energy.json)

## 숨과 발성의 독립 조절 실험

지난 문장 연결 보정은 청취자 한 명이 이전 방식을 선호했다. 그 보정을 기본 동작으로 채택하지 않는다. phonation.py는 기존 수치 운동 위에 선택적으로 폐압·성대 접촉 성향·공명 성향을 실어 주는 함수다. 중립은 항등이며 모든 원본 운동축을 계속 직접 쓸 수 있다. 접촉 성향은 후방 누설·긴장·닫힘 모양을 함께 바꾸는 제어이며 실제 성대 접촉 면적의 측정값은 아니다. 196 Hz 한 모음 2×2의 측정과 음원은 phonation_probe.py로 재생성한다. M1/M2를 재현했다는 판정이나 joule 절감 주장은 하지 않는다. 과학적 배경: https://pubmed.ncbi.nlm.nih.gov/15807029/ 및 https://pubmed.ncbi.nlm.nih.gov/24437789/
