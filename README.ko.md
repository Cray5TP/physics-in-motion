<p align="center"><img src="assets/hero.ko.png" alt="물리 영상 여섯 편, 전부 검증. 블랙홀 그림자 가장자리 오차 2e-6 (실측)" width="100%"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-191919?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-338ced?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/tests-13_passing-00a888?style=flat-square" alt="테스트 13개 통과">
  <img src="https://img.shields.io/badge/measured-2e--6_shadow_edge_error-e76624?style=flat-square" alt="실측 그림자 가장자리 오차 2e-6">
</p>

<h1 align="center">🌑 블랙홀 그림자 가장자리가 교과서 값 3√3 M과 2e-6 안쪽으로 맞아요.<br>나머지 다섯 시뮬레이션도 마찬가지예요.</h1>

<h3 align="center">블랙홀 렌즈, 궤도, 이중 진자, 양자 터널링, 격자 볼츠만 풍동, 초유체 양동이를 NumPy와 PyTorch로 짧은 영상으로 그려요.<br>모두 닫힌 식 값과 비교하는 <code>--check</code>가 있고, 그 검사를 전부 pytest로 묶었어요. 아래 숫자는 전부 시뮬레이션 결과이고, 이 PC의 CPU 한 대에서 잰 값이에요.</h3>

<br>

<table align="center"><tr>
<td align="center" width="33%"><h2>🌑 2e-6</h2><b>그림자 가장자리 vs 3√3 M</b><br><sub>b<sub>c</sub> = 5.19616, 이론값 5.19615 (RK4 빛 경로)</sub></td>
<td align="center" width="33%"><h2>🪐 +37% vs 4e-5</h2><b>6바퀴 뒤 에너지 오차</b><br><sub>오일러 vs 리프프로그, 같은 걸음(한 바퀴 1600걸음)</sub></td>
<td align="center" width="33%"><h2>⏱️ 2.4초</h2><b>블랙홀 1280x720 한 프레임</b><br><sub>CPU 프로세스 하나, GPU 없이</sub></td>
</tr></table>

<p align="center"><a href="#-설치">🚀 설치</a> · <a href="#-결과">📊 결과</a> · <a href="#%EF%B8%8F-동작-방식">⚙️ 동작 방식</a> · <a href="#%EF%B8%8F-한계">⚠️ 한계</a> · <a href="README.md">🇺🇸 English</a></p>

<p align="center"><img src="assets/results.ko.png" alt="모든 검사의 닫힌 식 대비 상대 오차 (로그 눈금)" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="네 편의 영상: 블랙홀, 오일러 대 리프프로그 궤도, 이중 진자 200개, 벽에 부딪히는 파동 묶음. 전부 시뮬레이션" width="70%"></p>

## 전후 비교

<p align="center"><img src="assets/before-after.ko.png" alt="적용 전과 후 비교" width="100%"></p>

왼쪽은 6바퀴를 돈 뒤 오일러 방식으로, 궤도가 풀려 나가고 에너지 오차가 +37%예요. 오른쪽은 같은 행성과 같은 시간 간격의 립프로그 방식으로, 참 타원 위에 남고 에너지 오차는 4e-5예요. 둘 다 `physics_in_motion.orbit_integrators`로 계산했고 `python analysis/before_after.py`로 만들었어요.

## 🤔 왜 만들었나요

예쁜 물리 데모는 틀려도 눈치채기 어려워요. 빛이 조금 더 휘거나, 적분기가 조용히 에너지를 얻거나, 파동 묶음이 확률을 흘려도 그림은 멀쩡해 보여요. 여기서는 모든 영상 뒤에 다시 재 볼 수 있는 숫자가 있어요. 각 모듈은 먼저 물리를 끝까지 계산해 두고(걸음 고정, 난수 고정), 아는 답과 비교한 다음에야 프레임을 그려요. 그래서 같은 입력이면 같은 영상이 나와요.

| 모듈 | 보여 주는 것 | 비교 기준 | torch |
|---|---|---|:-:|
| `blackhole_lens.py` | 슈바르츠실트 빛 휨, 강착 원반, `--stmap` UV 내보내기 | 그림자 경계 3√3 M, 광자구 접근, 약한 휨 급수, 평평한 시공간 극한 | 불필요 |
| `blackhole_film.py` | 같은 빛 경로 표, 영화 룩, 선택 `--hdri` 하늘 | (렌즈 표를 공유) | 불필요 |
| `orbit_integrators.py` | 한 케플러 궤도에서 오일러 vs 리프프로그 | 케플러 주기, 에너지, 각운동량 | 불필요 |
| `double_pendulum.py` | 1e-8 rad씩 다른 진자 200개가 무지개로 갈라짐 | 정규 모드 주기, 에너지, dt 수렴 | 불필요 |
| `tunneling.py` | 얇은 벽에 부딪히는 파동 묶음(스플릿 스텝 FFT) | 1차원 투과 공식, 노름, 자유 퍼짐 | 불필요 |
| `lbm_tunnel.py` | D2Q9 풍동: 카르만 소용돌이 vs 회전 원기둥 | 스트로할 수 | 선택 |
| `gpe_bucket.py` | 뉴턴의 양동이: 일반 유체 vs 초유체 소용돌이 | 강체 회전, 토마스-페르미 상태, 양자화된 순환, 파인만 규칙 | 선택 |

공통 도구(잡음, 번짐 + ACES 톤 매핑, 등장방형 샘플링, ffmpeg 파이프, torch 확인)는 `common.py`에 있어요.

## 🚀 설치

<p align="center"><img src="assets/terminal.gif" alt="궤도와 블랙홀 검사가 오차를 출력하고 pytest가 통과하는 터미널" width="88%"></p>

```sh
git clone https://github.com/Cray5TP/physics-in-motion
cd physics-in-motion
pip install -r requirements.txt      # numpy, scipy, opencv-python, pillow  (mp4 출력에만 PATH의 ffmpeg 필요)
pip install pytest
python -m pytest -q tests            # 테스트 13개, 오프라인, 약 35초
```

```sh
python -m physics_in_motion.orbit_integrators --check
python -m physics_in_motion.blackhole_film --still 6 hole.png --width 1280      # 약 3초
python -m physics_in_motion.blackhole_film hole.mp4 --width 1280                # 12초 영상, 프로세스 8개
python -m physics_in_motion.blackhole_lens --stmap 20 stmap.png                 # 합성용 렌즈 UV 지도 + 카메라 .json
python examples/quickstart.py                                                    # 네 영상의 정지 화면을 out/에 저장
```

`lbm_tunnel`과 `gpe_bucket`은 PyTorch가 필요해요(`pip install torch`, CPU 빌드로 충분해요. GPU가 있으면 자동으로 쓰고, `PIM_CPU=1`이면 CPU로 고정해요). torch가 없으면 두 모듈의 테스트는 안내 메시지와 함께 건너뛰고, 나머지 다섯 모듈은 그대로 동작해요.

**선택: HDRI 배경.** 아무것도 함께 넣지 않았어요. 기본 하늘은 절차적으로 만든 별밭과 은하수 띠이고, 진자·터널링 배경은 절차적으로 만든 부드러운 조명판이에요. 실제 방이나 하늘을 쓰려면 등장방형 `.hdr` 파일을 직접 받아서(예: [Poly Haven](https://polyhaven.com/hdris)의 CC0 파일) `blackhole_film`, `double_pendulum`, `tunneling`에 `--hdri 파일경로`를 주세요. 결과를 공개하기 전에 그 파일의 라이선스를 확인하세요.

## 📊 결과

모든 숫자는 `python analysis/run_checks.py`에서 나와요(원본 출력: [analysis/results.json](analysis/results.json)). 그림은 `analysis/make_figures.py`가 그려요. 물리는 전부 **시뮬레이션**이에요(기준은 닫힌 식이고, 실험 데이터는 없어요).

| 검사 | 측정값 | 기준 | 차이 |
|---|--:|--:|--:|
| 블랙홀 그림자 가장자리 b<sub>c</sub> | 5.19616 | 3√3 = 5.19615 | 2.0e-6 |
| b = b<sub>c</sub>(1+1e-4)에서 가장 가까운 거리 | 3.0249 | 3.0249 (1/b² = u²(1−2u)의 근) | 1.2e-7 |
| 약한 휨, b = 50 M / 200 M (rad) | 0.085083 / 0.020300 | 급수 0.085081 / 0.020300 | 3.0e-5 / 1.1e-7 |
| 리프프로그 주기 | 6.28358 | 케플러 2π = 6.28319 | 6.4e-5 |
| 리프프로그 최대 에너지 오차, 6바퀴 | 4.2e-5 | 오일러는 바퀴마다 +6, +15, +24, +30, +31, +37% | 해당 없음 |
| 이중 진자 느린/빠른 모드 주기 (s) | 2.62107 / 1.08588 | 2.62105 / 1.08568 | 8.5e-6 / 1.9e-4 |
| RK4 에너지 표류, 진자 200개, 24초 | 3.9e-10 | 0 | 3.9e-10 |
| dt를 절반으로 했을 때 이웃 간격 (3초) | – | – | 3.9e-6 (상대) |
| 터널링 투과 확률, 격자 1024 / 512 | 0.2049 / 0.1978 | 묶음 평균 1차원 공식 0.2072 | 0.0023 / 0.0094 (절대) |
| 30 시간 단위 뒤 자유 퍼짐 폭 | – | σ√(1+(t/2σ²)²) | 6e-5 (상대) |
| 풍동 스트로할 수, Re = 100 | 0.173 | 무한 영역 0.164 (막힘비 12.5%가 값을 올려요) | +5.8%, 테스트 범위 0.15~0.21 안 |
| 일반 유체, 스핀업 뒤 v / (Ωr) | 0.9981 | 1 (강체 회전) | 1.9e-3 |
| 초유체 바닥 상태: μ vs g·ρ | 21.7145 | 토마스-페르미 관계 | 4e-5 |
| 심어 둔 소용돌이 하나의 순환 / κ, r = 2, 4, 6 | 1.0000, 1.0000, 1.0000 | 1 | < 1e-6 |
| 소용돌이 격자 15개, 최근접 거리 | 2.24 | 2.46 (파인만 밀도의 삼각 격자) | 비 0.91 |

<table><tr>
<td width="50%"><img src="assets/energy.ko.png" alt="그림 1 에너지 오차 오일러 vs 리프프로그"><br><sub><b>그림 1</b> 오일러는 근일점마다 에너지를 얻어요(6바퀴 뒤 +37%). 같은 걸음의 리프프로그는 ±0.004% 안에 머물러요. 시뮬레이션.</sub></td>
<td width="50%"><img src="assets/convergence.ko.png" alt="그림 2 걸음 크기에 따른 수렴"><br><sub><b>그림 2</b> 걸음을 16배 줄이면 리프프로그 오차는 256배 줄어요(4.2e-5에서 1.6e-7). 오일러는 0.37에서 0.038이에요. 시뮬레이션.</sub></td>
</tr><tr>
<td><img src="assets/pendulum.ko.png" alt="그림 3 나비 효과"><br><sub><b>그림 3</b> 양 끝 진자 사이 간격(t = 0에서 2e-6 rad)이 e<sup>1.41 t</sup>로, 초당 약 4.1배씩 커지다가 t = 10초 근처에서 포화해요. 시뮬레이션.</sub></td>
<td><img src="assets/fps.ko.png" alt="그림 4 프레임당 초"><br><sub><b>그림 4</b> 이 CPU에서 프레임당 걸리는 초(16:9 영상은 1280x720, LBM 패널은 1280x320). 초유체 막대는 유도값이에요: 6.6ms짜리 233걸음이고, 프레임 전체를 재 것은 아니에요.</sub></td>
</tr></table>

숫자가 말하는 것, 꾸밈없이:

- **렌즈 표가 가장 강한 결과예요.** 그림자 가장자리, 가장 가까운 거리, 약한 휨이 모두 닫힌 식과 1e-5 이하로 맞고, 질량 0 실행은 직선 광선을 1e-7로 되살려요.
- **같은 걸음이면 리프프로그가 오일러보다 오차가 4자릿수 작고, 걸음을 줄일수록 격차가 커져요**(오차 ∝ 1/N², 오일러는 대략 1/N). 비용은 한 걸음에 힘 계산 한 번으로 같아요.
- **터널링 정확도는 격자가 좌우해요.** 투과 오차가 0.0094(폭 512)에서 0.0023(폭 1024)로 줄어요. 기본값인 2048 격자는 여기서 돌리지 않았어요.
- **스트로할 검사는 일부러 느슨해요.** 0.173은 무한 영역 문헌값보다 5.8% 높아요. 채널 막힘이 방향을 설명하지만, 격자 오차와 분리해 보지는 못했어요(R = 12에서 0.173, 더 작은 R = 6 실행은 0.172였고 results.json에는 없어요).
- **소용돌이 격자는 도움을 받아야 생겨요.** 벽이 완전히 매끈하면 140 시간 단위 동안 소용돌이가 하나도 안 생겨요. 코드가 벽에 작은 요철과 약한 열 요동을 넣고, 그 결과(소용돌이 15개, 비 0.91)는 검사가 허용하는 0.85~1.15 범위 안이에요.

이 PC 한 대에서 쟀어요: AMD Ryzen(Family 25 Model 97, 스레드 32), Python 3.12.8, NumPy 2.4.6, OpenCV 5.1.0, PyTorch 2.15.0(CPU 빌드), Windows 11, 2026-12-14. 프레임 시간은 프로세스 하나, 3회 중 최소이고 준비 단계(표·물리 계산)는 뺐어요. 준비 계산은 진자 6.3초(물리 24초 분), 터널링 15.8초(격자 1024에서 600프레임)이고, 렌즈 검사 전체는 0.4초예요.

## ⚙️ 동작 방식

1. **먼저 계산하고 나중에 그려요.** 모든 모듈이 걸음과 시드를 고정해 물리를 먼저 적분해 저장하고, 프레임은 저장된 상태만 읽어요. `--check`는 이 계산을 닫힌 식과 비교해요.
2. **블랙홀.** 빛은 블랙홀을 지나는 평면 안에서만 움직여서, 충격 매개변수 b마다 비네 방정식 `u'' = −u + 3Mu²`를 RK4로 한 번 적분해 궤도각에 대한 표로 만들어요. 화면 점은 (b, φ) 칸을 읽고, 카메라 광선은 원반 면과 φ₀ + kπ에서 만나요(1~4차 상). 원반 색은 g·T 흑체에 밝기 g⁴(`--science`), 또는 대칭인 영화 룩이에요.
3. **궤도와 진자.** 같은 행성에 오일러와 kick-drift-kick 리프프로그를 적용해요. 이중 진자는 질량이 같은 라그랑주 식을 고정 걸음 RK4로 200개 상태를 한꺼번에 풀어요.
4. **터널링.** 2차원 슈뢰딩거 방정식을 대칭 스플릿 스텝 FFT로 풀고 가장자리에는 cos<sup>1/8</sup> 흡수막을 둬요. 벽이 x에만 의존하므로 2차원 투과 확률은 묶음의 운동량 퍼짐으로 평균한 1차원 공식과 같아야 해요.
5. **풍동.** D2Q9 BGK 격자 볼츠만, 움직이는 벽 반사, 와도를 빨강/파랑으로 칠해요. 위아래 Re = 100이 같고 아래 원기둥만 돌아요.
6. **초유체 양동이.** 회전 좌표계의 감쇠 그로스-피타예프스키 방정식을 교대 방향 FFT 스플릿 스텝으로 풀고, 옆에 축대칭 점성 스핀업을 둬요. 소용돌이는 2x2 칸의 위상 감김으로 세요.
7. **룩.** `common.finish`가 줄여서 그린 뒤 네 가지 가우스 반지름으로 번지게(에너지 보존) 하고, ACES 곡선과 약한 필름 입자를 더해요.

```sh
python -m pytest -q tests                       # 테스트 13개, torch 테스트는 torch 없으면 건너뜀
python analysis/run_checks.py                   # 모든 검사 + 프레임 시간 -> analysis/results.json (CPU로 약 8분)
python analysis/make_figures.py                 # matplotlib 필요
python -m physics_in_motion.gpe_bucket --lattice --n 256 --dt 0.004    # 140 시간 단위 소용돌이 실행, CPU로 약 2분
```

## ⚠️ 한계

- **닫힌 식 비교뿐이에요.** 실험이나 다른 시뮬레이션 코드와는 비교하지 않았고, 검사는 모듈마다 몇 가지 양만 다뤄요(예: 강착 원반 음영이나 고차 상의 차수는 검사하지 않아요).
- **블랙홀 룩은 일부가 연출이에요.** 원반은 얇고 반투명하며 잡음 무늬가 있고, 온도와 색 과장은 제가 정한 값이에요. 기본 영화 룩은 하늘 배경을 실제 경로의 35%만 휘게 해요(`--science`는 전체 휨과 도플러 밝기를 써요). 빛이 오는 데 걸리는 시간은 무시해요.
- **기본 배경은 HDRI 원본과 달라요.** 절차적 별밭과 조명판은 제가 바꿔 넣은 것이고, 이전 룩에 맞추지 않았어요.
- **여기서는 CPU만 썼어요.** 설치된 PyTorch가 CPU 빌드라서 GPU 경로는 돌려 보지 않았어요. 전체 크기 실행(초유체 n = 512, dt = 0.001, 140 시간 단위. 6.6ms 걸음으로 계산하면 약 15분이지만 유도값이고 실제로 돌리지 않았어요)은 하지 않았고, 소용돌이 격자 검사는 n = 256, dt = 0.004로 돌렸어요.
- **mp4 출력은 작은 크기로만 점검했어요.** 1080p 전체 영상은 CPU 하나로 수십 분이 걸려서 돌리지 않았어요.
- 터널링은 격자 512와 1024 두 가지로만 확인했고, 스트로할 허용 범위는 넓어요(0.15~0.21).
- Python 3.12에서만 시험했어요(`pyproject.toml`의 3.10 이상은 NumPy 2 요구 조건에서 온 값이에요).

## ⭐ 도움이 됐다면

저장소에 별을 눌러 주시고, 추가했으면 하는 물리 검사가 있으면 이슈로 알려 주세요.

## 📄 라이선스

MIT. 제3자의 이미지·영상·HDRI·글꼴은 넣지 않았어요. [CREDITS.md](CREDITS.md)를 보세요.
