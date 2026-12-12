# Rummikub Master 🀄

규칙만 알고 시작해서 **자기대국(self-play)으로 학습하는 루미큐브 AI**, 그리고 최종적으로 휴대폰 화면을
읽어 실시간으로 조언하는 **코치**를 만드는 프로젝트입니다. GPU 없이 CPU만으로 학습하는 것을 목표로 합니다.

A self-play Rummikub AI that learns from the rules alone (no hand-written strategy), trained on CPU only,
with the end goal of a real-time coach that reads the phone game screen.

## 현재 상태 (M0 + M2)

* **정확한 규칙 엔진**: 테이블을 타일 멀티셋으로 보고, 합법 여부를 동적계획법으로 정확히 판정
  (van Rijn et al. 2015 확장: 조커, 테이블 제약, 30점 등록, 임의 가중치, 실제 배치 복원)
* **브루트포스 대조 테스트**: 수천 개의 무작위 배치에서 DP 결과 = 완전탐색 결과
* **Rust 코어** (`rust/`, PyO3): Python 구현과 한 줄씩 대응하는 이식. 무작위 4,500여 건 + 실전 국면에서
  가중치·선택한 수·배치까지 **100% 동일**함을 테스트로 보장. 상한(upper bound) 가지치기까지 더해
  실전 국면 한 번 풀기 평균 0.8ms, 4코어에서 **초당 270~430판** 자기대국
* **기준 봇**: random, greedy-tiles, greedy-points, 사람 흉내 봇(casual, casual-plus) + 좌석 순환·신뢰구간이
  있는 병렬 대전 도구
* **숨은 패 확률 v0** (`belief.py`): 타일별 "다음에 뽑을 확률 / 더미에 남아 있을 확률 / 상대별 보유 확률"
  (정확한 초기하분포, 시뮬레이션 대조 테스트). 학습형 믿음 모델로 확장 예정

| 대전 (2,000판, 좌석 순환) | 결과 (95% 신뢰구간) |
|---|---|
| greedy-tiles vs random (2인) | 74.1% (72.1–76.0) : 25.9% |
| greedy-tiles vs greedy-points (2인) | 49.4% (47.2–51.5) : 50.6% |
| 4인 (tiles / points / random / random) | 56.1% / 35.5% / 3.5% / 4.9% |

로드맵과 설계 근거: [docs/ROADMAP.md](docs/ROADMAP.md)

## 빠른 시작

```bash
pip install -e ".[dev]"
pip install ./rust                          # (선택) Rust 코어: Rust 툴체인 필요, 20배 이상 빠름
pytest -q                                   # 규칙·솔버·백엔드 대조 테스트
python scripts/baseline_arena.py --games 2000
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
  agents/      기준 봇 (측정용)
  arena.py     대전·승률·신뢰구간 (멀티프로세스)
rust/          같은 솔버의 Rust 이식 (PyO3, maturin)
tests/         브루트포스 대조, 규칙 테스트, Python↔Rust 대조
docs/          로드맵
```

## 참고 문헌

* J. N. van Rijn, F. W. Takes, J. K. Vis. *The Complexity of Rummikub Problems*. BNAIC 2015. arXiv:1604.07553
* D. den Hertog, P. B. Hulshof. *Solving Rummikub Problems by Integer Linear Programming*. The Computer Journal 2006
* G. Tesauro. *Temporal Difference Learning and TD-Gammon*. CACM 1995
* D. Zha et al. *DouZero: Mastering DouDizhu with Self-Play Deep RL*. ICML 2021
* I. Danihelka et al. *Policy Improvement by Planning with Gumbel*. ICLR 2022
* S. Vandevelde et al. *Enhancing Computer Vision with Knowledge: a Rummikub Case Study*. arXiv:2411.18172
