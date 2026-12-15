# Rummikub Master 🀄

규칙만 알고 시작해서 **자기대국(self-play)으로 학습하는 루미큐브 AI**, 그리고 최종적으로 휴대폰 화면을
읽어 실시간으로 조언하는 **코치**를 만드는 프로젝트입니다. GPU 없이 CPU만으로 학습하는 것을 목표로 합니다.

A self-play Rummikub AI that learns from the rules alone (no hand-written strategy), trained on CPU only,
with the end goal of a real-time coach that reads the phone game screen.

## 현재 상태 (M0 + M2 + M3 + M4 1단계)

> **2026-12-15 새 진단과 계획: [docs/PLAN_V2.md](docs/PLAN_V2.md).** 끝까지 참았다가 한 번에 끝내는 세 줄짜리 봇(`hoarder99`)이
> greedy를 99.7%, m5를 88.7% 이깁니다. 아래 순위표에는 이런 상대가 없어서 실력을 제대로 재지 못했습니다.
> 끝내기를 놓치는 버그(기회의 9.7%)도 찾았습니다.
>
> **0, 1단계 완료 (학습 없이 판단 규칙과 측정만):** 끝낼 수 있으면 반드시 끝내고(화면에도 100%), 상대가 바로 다음 차례에 끝낼 확률을
> 계산해 점수에 넣고, 같은 국면에서는 같은 수를 둡니다. 같은 패를 자리를 바꿔 두 번씩 둔 800판 기준으로
> greedy 상대 88.8% → **92.8%**, tactician 81.1% → **87.4%**, 참는 봇 13.4% → **42.6%** ([EVALUATION 3.7](docs/EVALUATION.md)).
> 참는 봇이 들어간 새 2인 순위표([ladder_v2.md](docs/ladder_v2.md))에서는 hoarder99 1649, tactician99 1646, **베타 AI 1524**, 예전 동작 1345, greedy 1000입니다.
> 베타 AI와 추천도 이 판단을 씁니다. 목표(greedy 99%, 참는 봇과 대등)까지는 2단계 이후의 학습이 필요합니다.

**규칙만 알고 자기대국으로 배운 AI(`models/m4.npz`)가 손코딩 봇 8종과 예전 버전을 모두 넣은 2인전 Elo 순위표에서 1위입니다.**

"greedy 봇만 이기면 무슨 소용이냐"는 지적이 맞았습니다. 조커를 아끼고 3장 이상일 때만 내는 두 줄짜리 봇(`tactician`)도
greedy를 65% 이깁니다. 그래서 이제는 스타일이 다른 여러 상대와 예전 버전을 모두 넣은 순위표로 잽니다
([EVALUATION.md](docs/EVALUATION.md), 전체 표 [ladder.md](docs/ladder.md)).

| 2인전 순위표 (쌍마다 200판, 총 9,000판) | Elo (95% 구간) | m4의 맞대결 승률 |
|---|---|---|
| **m4** (이번 학습) | **1294** (1268–1320) | – |
| m3_v2 (이전 버전) | 1147 (1124–1171) | 72% |
| tactician (조커 아끼기 + 3장 이상만, 학습에 안 씀) | 1099 (1072–1125) | 73% |
| greedy-tiles (최대한 많이 내기, 학습에 안 씀) | 1000 (기준) | 84% |
| human50 (복잡한 재배치를 절반 놓침, 학습에 안 씀) | 932 (910–955) | 87% |

* **최신 `models/m5.npz`** (베타 AI): 바로바로 내는 사람 같은 상대를 더 섞어 이어서 학습. m4와 맞대결 55.0%, tactician 상대 80.8%
  (m4는 같은 판에서 76.5%), greedy 상대 89.3% (2인, 400판). 자세히: [EVALUATION 3.6](docs/EVALUATION.md)
* **4인전**: m3_v2 1178, m5 1161, m4 1153으로 구간이 겹쳐 차이 없음. 모두 봇들(1000~1038)보다는 셉니다.
* **학습량**: 자기대국 총 29,628판. M3까지 18,300판(인원별 기록 없음) + m4·m4b·m5 11,328판(2인 4,913 / 3인 2,429 / 4인 3,986).
  절반 이상을 예전 버전·사람 흉내 봇과 섞어 두었습니다(특정 상대에게만 강해지는 것 방지).
* **최종 지표는 공식 앱 "프로" 봇 상대 실전 승률**입니다. 판마다 `data/pro_games.csv`에 기록합니다
  (`python scripts/pro_record.py add --players 4 --result win`, [EVALUATION 0](docs/EVALUATION.md)).
* **화면의 승률 숫자**: 가치망은 "모두가 AI처럼 둔다"는 가정의 승률을 내서, 그리디·사람처럼 바로 내는 상대가 1~2장 남은 위험을
  잘 못 느낍니다. 베타는 지금 상대와 실제로 둔 판으로 보정한 승률을 보여 줍니다([EVALUATION 3.4](docs/EVALUATION.md)).
* **after-state 가치망** (NumPy MLP, CPU): 솔버가 "최대한 내기"와 "일부 남기기" 후보를 만들고, 망이 각 후보 뒤의
  상태와 "먹기"(뽑힐 수 있는 타일 전체의 기대값)를 평가해 고른다. 전략 규칙은 하나도 없다. M3 실험과 틀렸던 진단:
  [ROADMAP 4.3](docs/ROADMAP.md#m3-결과-a-단계-탐색-없이-1수-평가만)
* **결정 시 탐색**(`search:` 에이전트): 상대 패를 여러 번 가정해 한 바퀴 앞을 둬 보는 첫 구현. 아직 효과가 오차 안이라 기본은 꺼 둠.


* **정확한 규칙 엔진**: 테이블을 타일 멀티셋으로 보고, 합법 여부를 동적계획법으로 정확히 판정
  (van Rijn et al. 2015 확장: 조커, 테이블 제약, 30점 등록, 임의 가중치, 실제 배치 복원)
* **브루트포스 대조 테스트**: 수천 개의 무작위 배치에서 DP 결과 = 완전탐색 결과
* **Rust 코어** (`rust/`, PyO3): Python 구현과 한 줄씩 대응하는 이식. 무작위 4,500여 건 + 실전 국면에서
  가중치·선택한 수·배치까지 **100% 동일**함을 테스트로 보장. 상한(upper bound) 가지치기까지 더해
  실전 국면 한 번 풀기 평균 0.8ms, 4코어에서 **초당 270~430판** 자기대국
* **기준 봇**: random, greedy-tiles, greedy-points, 사람 흉내 봇(casual, casual-plus, human50/75), 스타일 봇
  (tactician, joker-keeper, hoarder) + 좌석 순환·신뢰구간이 있는 병렬 대전 도구와 Elo 순위표(`ladder.py`)
* **숨은 패 확률 v0** (`belief.py`): 타일별 "다음에 뽑을 확률 / 더미에 남아 있을 확률 / 상대별 보유 확률"
  (정확한 초기하분포, 시뮬레이션 대조 테스트). 학습형 믿음 모델로 확장 예정

| 대전 (2,000판, 좌석 순환) | 결과 (95% 신뢰구간) |
|---|---|
| greedy-tiles vs random (2인) | 74.1% (72.1–76.0) : 25.9% |
| greedy-tiles vs greedy-points (2인) | 49.4% (47.2–51.5) : 50.6% |
| 4인 (tiles / points / random / random) | 56.1% / 35.5% / 3.5% / 4.9% |

## 베타: 브라우저에서 AI와 대전

**▶ https://ngh3651.github.io/rummikub-master/** (폰·PC 브라우저, 설치·로그인 없음)

* 학습한 AI(`models/m5.npz`) 또는 그리디 봇과 1:1. 106장, 조커 2장, 첫 등록 30점.
* 타일을 **끌어다** 묶음·빈 테이블·내 패에 놓는 방식(손가락·마우스). 눌러서 여러 장 골라 함께 끌거나 **+**를 눌러도 됩니다.
  테이블 묶음을 쪼개고 다시 붙이는 재배치도 되고, 완료를 누르면 엔진이 규칙을 검사합니다.
* **AI 추천**: 학습한 AI가 내 자리라면 무엇을 할지와 예상 승률. **단계별로 보기**를 누르면 지금 테이블에서 추천 배치까지
  "어느 묶음(또는 내 패)에서 무엇을 빼서 어디에 놓는지"를 한 단계씩 보여 줍니다. 안내를 켠 채로 직접 끌어 옮기면
  한 번 옮길 때마다 지금 테이블에서 남은 단계를 다시 계산해 다음 단계로 넘어가고, 다르게 옮겨도 그 상태에서 이어 갑니다
  (`src/rummikub/moves.py`: 그대로 남는 타일이 가장 많도록 묶음을 짝지은 뒤 남은 이동을 나열).
* **서버 없이 기기에서 계산**: 같은 파이썬 규칙 엔진을 [Pyodide](https://pyodide.org)로 돌리고, 정확한 솔버는 Rust 코어를
  WebAssembly로 컴파일해 씁니다(`web/solver-wasm`, Python 기준 구현과 4,568개 사례에서 결과 100% 일치를 CI가 확인).
  가치망의 행렬 곱은 JavaScript가 맡아 NumPy 없이 동작하고, 학습 때와 같은 수를 두는지 `tests/test_lite.py`가 확인합니다.
  AI 한 수는 보통 0.1초 안팎.
* 로컬 실행:
  ```bash
  rustup target add wasm32-unknown-unknown
  cargo build --release --target wasm32-unknown-unknown --manifest-path web/solver-wasm/Cargo.toml
  (cd /tmp && npm pack pyodide@314.0.8 && tar xzf pyodide-314.0.8.tgz)
  python scripts/build_web.py --out _site --pyodide-dir /tmp/package
  python -m http.server -d _site 8000          # http://localhost:8000
  ```

로드맵과 설계 근거: [docs/ROADMAP.md](docs/ROADMAP.md)

## 개발 중: 폰 화면을 읽는 실시간 코치 (M6 프로토타입)

공식 앱 화면을 PC로 미러링(`scrcpy`)해 읽고, **내 차례가 되면 무엇을 낼지 추천한 뒤 타일을 한 장씩 어디로
옮길지 안내**합니다. 한 단계를 화면에서 확인해야 다음 단계를 보여 주고, 다르게 옮기면 그 상태에서 다시 계산합니다.
설계·조사·측정: [docs/COACH.md](docs/COACH.md)

```
추천: 내기: 검정 9, 파랑 9 · 예상 승률 50.7% · 3단계 (~15초)
비슷한 수: 먹기(타일 한 장 가져오기) 50.2%
1/3. 내 패의 검정 9를 빈 곳(위에서 1번째 줄 가운데)에 놓으세요
좋아요 (1/3)
2/3. 내 패의 파랑 9를 검정 9 오른쪽에 붙이세요
좋아요 (2/3)
3/3. '노랑 9-10-11-12' 묶음의 노랑 9를 '9 그룹(검정·파랑)' 오른쪽 끝에 붙이세요
다 됐어요! 이제 차례 끝내기를 누르세요
```

* **끌기 횟수가 가장 적은 재배치**: 같은 타일을 내는 배치 중 사람이 가장 적게 끌어도 되는 배치를 정수계획법(HiGHS)으로
  고른다. 런을 한 장 빼서 둘로 쪼개기, 조커 자리 바꾸기, 격자 칸·여백까지 반영. 국면당 중앙값 0.01초.
  정수계획 풀이기가 없는 폰에서는 "지금 판을 최소한만 바꾸는" 탐색 계획기가 대신하며, 무작위 판 120개 중 118개에서
  같은 끌기 수를 찾는다.
* **시간 인식**: 후보마다 AI 승률과 예상 소요 시간을 같이 계산해, 남은 시간 안에 끝나기 어려우면 간단한 수를 같이 보여 준다.
* **화면 인식**: 템플릿 매칭 + 규칙 교정(세트 유효성, 타일당 2장). 망가뜨린 합성 화면 4,124타일에서 99.85%.
  **공식 앱 실제 스크린샷**: 격자 칸 검사로 타일을 찾고, 아바타 고리로 차례, 아바타 위 숫자로 남은 초를 읽는다.
  같은 타일을 빼고 읽는 시험에서 285개 중 282개(틀린 3개는 한 장뿐인 조커), 판·내 패·차례·남은 초·장수 전체 읽기는
  해상도 819~2340px에서 모두 정확.
  **실제 게임 녹화**(2인, 앱 컴퓨터 상대)를 라이브처럼 다시 돌려 검증: 게임마다 다른 판 확대 비율을 화면에서 맞추고,
  스크린샷에 없던 숫자는 규칙(판 + 손패 + 더미 = 106, 초는 1초에 1씩 감소)으로 스스로 이름표를 붙여 배웠다.
  29차례 모두 손패·판 장수가 맞게 기록됨 ([docs/COACH.md 4.2](docs/COACH.md)).

```bash
pip install -e ".[coach]"
python scripts/coach_demo.py --seed 3 --my-turns 4 --deviate --out runs/coach_demo   # 폰 없이 합성 화면으로 전체 흐름
python scripts/coach_live.py --profile profiles/rummikub_app_2340x1080.json --players 4 --turn-seconds 30 \
    --turns runs/turns.jsonl                                                          # 공식 앱 (scrcpy 미러링) + 차례 기록
python scripts/coach_replay.py --frames frames --fps 4 --players 2 --turn-seconds 60   # 화면 녹화를 라이브처럼 다시 돌리기
```

윈도우에서는 `coach_windows.bat`을 더블클릭하면 된다. 처음 한 번 패키지를 설치하고, 폰 화면을 PC에 띄우고(scrcpy,
마우스로 둘 수 있음), 인원·턴 제한을 물은 뒤 코치를 켠다. 미리 할 것: 폰의 USB 디버깅 켜기 + USB 연결,
[Python 3.10+](https://www.python.org/downloads/) 설치("Add to PATH" 체크),
[scrcpy 윈도우용](https://github.com/Genymobile/scrcpy/releases) zip을 다운로드 폴더·바탕화면·저장소 폴더 중 한 곳에 압축 풀기.

## 개발 중: 폰 하나로 쓰는 코치 (안드로이드 앱, M8)

PC 없이 **폰 화면 위에 직접** 안내를 그린다: 지금 집을 타일은 노랗게 빛나고, 화살표가 놓을 칸을 가리킨다.
한 장을 옮기면 화면에서 확인한 뒤 다음 단계를 보여 준다. 화면 공유(MediaProjection)로 게임을 읽고, 이 저장소의
Python 코치를 폰 안에서 그대로 돌린다(Chaquopy, NumPy만 사용). 터치는 표시를 통과해 게임으로 간다.

* **설치**: 폰 브라우저로 [rummikub-coach.apk](https://github.com/ngh3651/rummikub-master/releases/download/android-latest/rummikub-coach.apk)
  (`main`에 커밋될 때마다 CI가 새로 빌드해 사전 릴리스 `android-latest`에 올린다). 사용법: [docs/ANDROID.md](docs/ANDROID.md)
* **폰용 Python**: SciPy·Pillow 없이 같은 결과를 내는 NumPy 구현(`coach/vision/ndi.py`)과 정수계획 없는 재배치
  계획기(`coach/repair.py`). 실제 게임 녹화 450프레임을 폰 경로로 다시 돌리면 프레임당 중앙값 0.08초(PC).
* **검증**: CI가 APK를 빌드하고, 안드로이드 에뮬레이터에서 Python 코치 실행과 오버레이 그림(타일 테두리·화살표·
  버튼 위치의 픽셀)을 시험한다. 실기기(갤럭시 S25) 시험은 아직.
* 연습 모드(컴퓨터 상대)와 복기용. 다른 사람과의 대전에서 쓰는 것은 공정하지 않다.

## 빠른 시작

```bash
pip install -e ".[dev]"
pip install ./rust                          # (선택) Rust 코어: Rust 툴체인 필요, 20배 이상 빠름
pytest -q                                   # 규칙·솔버·백엔드 대조 테스트
python scripts/baseline_arena.py --games 2000
python scripts/train_m3.py --out runs/m4 --init-weights models/m3_v2.npz --league-prob 0.5 \
    --snapshot-every 15 --styles human75 hoarder --minutes 70     # 섞인 상대 학습 (이어서 실행 가능)
python scripts/nightly.py train --variant signal --minutes 5      # 밤 학습 변형 하나 (configs/nightly.json)
python scripts/match.py value:models/m4.npz tactician --games 400  # 1:1 대전
python scripts/ladder.py --games-2p 200 --games-4p 1200            # Elo 순위표 (docs/ladder.md)
python scripts/decision_stats.py models/m4.npz --games 120         # greedy와 결정 비교
```

Rust 코어가 없으면 자동으로 순수 Python 구현을 씁니다 (`RUMMIKUB_PURE_PYTHON=1`로 강제 가능).

```python
from rummikub.solver import solve
from rummikub.tiles import counts_from_tiles, format_counts, format_tile, parse_tiles

table = counts_from_tiles(parse_tiles("R3 R4 R5 R6  B7 K7 Y7"))
hand  = counts_from_tiles(parse_tiles("R7 B6 K6 J Y1"))
res = solve(table, hand)            # 가장 많은 타일을 내는 합법 수 + 재배치 방법
print(format_counts(res.used))      # K6 R7 B6 J
print([[format_tile(t) for t, _ in s] for s in res.arrangement])
# [['R3','R4','R5'], ['K6','R6','B6','J'], ['K7','R7','B7','Y7']]  ← R3~R6 런을 쪼개서 6 그룹을 만든다
```

## 구조

```
src/rummikub/
  tiles.py     타일 인코딩 (53종: 4색 × 1~13 + 조커)
  sets.py      그룹/런 유효성
  solver.py    정확한 배치 솔버 (최대 가중치 합법 수, 등록 30점, 배치 복원)
  belief.py    안 보이는 타일의 위치 확률
  game.py      게임 진행, 관측(내가 볼 수 있는 정보만), 점수
  agents/      기준 봇·스타일 봇 (측정용) + value.py (학습한 가치망 AI) + search.py (결정 시 탐색)
  ladder.py    Elo 순위표 (2인 전체 맞대결, 4인 조합 대전, bootstrap 구간)
  features.py  관측 → 입력 벡터 (v1 원시 타일 정보, v2 + 다음 턴 이동성)
  mlp.py       NumPy MLP + Adam (딥러닝 라이브러리 없이 CPU 학습)
  train.py     자기대국 + TD(λ) 학습 루프 (멀티프로세스, 재개 가능)
  lite.py      NumPy 없는 같은 AI (브라우저용)
  play.py      사람 vs AI 세션 (규칙 검사, 테이블 배치 유지, AI 추천)
  moves.py     "테이블 전 → 후"를 사람이 따라 할 이동 단계로 (베타의 단계별 추천)
  arena.py     대전·승률·신뢰구간 (멀티프로세스)
  coach/       실시간 코치: board(격자) · rearrange(최소 끌기 ILP) · repair(ILP 없는 최소 끌기 탐색, 폰용)
               · steps(한 장씩 안내) · tracker(화면 확인) · advisor(추천+시간) · session(상태 기계)
               · capture(adb/창 캡처) · mobile(폰 앱이 부르는 입구) · vision/(인식·교정·합성 화면, ndi = NumPy판 SciPy 연산)
rust/          같은 솔버의 Rust 이식 (PyO3, maturin)
tests/         브루트포스 대조, 규칙 테스트, Python↔Rust 대조
models/        학습된 가중치
web/           브라우저 베타 (UI, Pyodide 워커, solver-wasm = Rust 솔버 → WebAssembly)
android/       폰 화면 위 코치 앱 (Kotlin + Chaquopy, 화면 캡처·오버레이)
profiles/      공식 앱 화면 프로필(JSON)과 글자 템플릿 (사용자 스크린샷으로 보정)
docs/          로드맵, 코치 설계(COACH.md)
```

## 참고 문헌

* J. N. van Rijn, F. W. Takes, J. K. Vis. *The Complexity of Rummikub Problems*. BNAIC 2015. arXiv:1604.07553
* D. den Hertog, P. B. Hulshof. *Solving Rummikub Problems by Integer Linear Programming*. The Computer Journal 2006
* G. Tesauro. *Temporal Difference Learning and TD-Gammon*. CACM 1995
* D. Zha et al. *DouZero: Mastering DouDizhu with Self-Play Deep RL*. ICML 2021
* I. Danihelka et al. *Policy Improvement by Planning with Gumbel*. ICLR 2022
* S. Vandevelde et al. *Enhancing Computer Vision with Knowledge: a Rummikub Case Study*. arXiv:2411.18172
