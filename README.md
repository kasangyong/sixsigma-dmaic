# sixsigma-dmaic

제약 정제 타정 공정의 배치 수율 손실을 줄이는 6시그마 DMAIC 과제입니다. 실제 생산 데이터 1,005배치로 진행합니다.

분석만 하고 끝내지 않습니다. 개선안을 분석에 쓰지 않은 기간의 실제 배치(시간 홀드아웃 384배치)에 대어 보고, 예상한 효과와 실제 효과가 얼마나 다른지 숫자로 보고합니다. 공장에서 파일럿을 돌릴 수 없으니 홀드아웃이 그 역할을 대신합니다.

## 결과

<strong>[최종 보고서](docs/final-report.md)</strong>에 전체 흐름과 숫자가 있습니다.

<strong>[분석 대시보드](https://kasangyong.github.io/sixsigma-dmaic/)</strong>에서 DMAIC 단계별 결과를 함량별로 걸러 볼 수 있습니다. 숫자는 `reports/`의 결과 파일에서 `scripts/build_dashboard.py`로 뽑습니다.

| 항목 | 결과 |
|---|---|
| 기준선 → 목표 | 수율 손실 1.62% → 1.48% (함량 표준화) |
| 확인된 원인 | 캠페인 첫 배치가 손실을 +1.0%p 더 낸다 |
| 개선안 | 캠페인을 3배치 이상으로 계획한다. 지킨 캠페인과 안 지킨 캠페인의 배치 비교로는 −0.82%p다. 이미 배치의 89.7%가 지키고 있어서, 캠페인 병합까지 해도 공장 수준은 1.62 → 1.54%(연 34만 정, 목표 격차의 15\~54%)다 |
| 홀드아웃 검증 (384배치, 한 번 실행) | 예측 모델 **통과**, 관리도 **통과**, 예측 구간 **불통과**(너무 넓음), 개선 규칙 **판정 불가**(대조군 소멸과 판정 가드 결함) |
| 재검증 검정력 | 개선 규칙을 다시 검증하려면 짧은 캠페인이 17\~24개(보수적으로 96\~128개) 필요하다. 지금 공장 속도로는 추정 효과 기준 최대 13년이고, 결과가 어떻게 나와도 규칙을 유지한다는 결정은 같아서 따로 검증하지 않는다 |
| 홀드아웃 손실 (탐색) | 표준화 손실 1.80%로 기준선보다 높았다. 거의 5mg(캠페인 3개) 때문이고, 5mg을 빼면 두 기간이 같다 |
| 8D | 배치 82의 수율 기록 불일치. 대책으로 수율 대조 규칙을 관리 계획에 넣음 |

| 단계 | 문서 |
|---|---|
| 설계와 사전 등록 | [설계 문서](docs/design/2026-12-21-dmaic-design.md) |
| Define | [define.md](docs/phases/define.md) |
| Measure | [measure.md](docs/phases/measure.md) |
| Analyze | [analyze.md](docs/phases/analyze.md) |
| 8D 배치 82 | [8d-batch-82.md](docs/8d/8d-batch-82.md) |
| Improve | [improve.md](docs/phases/improve.md) |
| Control | [control.md](docs/phases/control.md) |
| 홀드아웃 검증 | [잠금 해제 기록](docs/phases/holdout_unlock.md) · [결과](docs/phases/holdout.md) |
| 재검증 검정력 | [power.md](docs/phases/power.md) |
| 사후 보완 분석 (용출 원인, 분산 성분 재추정) | [followup.md](docs/phases/followup.md) |

## 실행

Python 3.11. `data/raw/`에 데이터를 받은 뒤:

```
pip install -e ".[dev]"
pytest
python scripts/run_define.py      # 이어서 run_measure, run_analyze, run_8d_batch82, run_improve, run_control
python scripts/run_holdout.py     # 홀드아웃 판정 (잠금 해제 기록 필요, 한 번만)
python scripts/run_holdout_explore.py
python scripts/run_power.py       # 개선 규칙 재검증 검정력
```

홀드아웃 데이터는 `docs/phases/holdout_unlock.md`가 있어야 읽힙니다(`dmaic.io`의 잠금).

## 데이터

Žagar J., Mihelič J. "Big data collection in pharmaceutical manufacturing and its use for product quality predictions." *Scientific Data* 9, 99 (2022). [doi:10.1038/s41597-022-01203-x](https://doi.org/10.1038/s41597-022-01203-x)

- figshare collection: [10.6084/m9.figshare.c.5645578.v1](https://doi.org/10.6084/m9.figshare.c.5645578.v1)
- 받은 파일은 `data/raw/`에 둡니다: `Laboratory.csv`, `Process.csv`, `Normalization.csv`, `Process.zip`
- **데이터는 이 저장소에 포함하지 않습니다.** 데이터의 이용 조건은 원 출처를 따릅니다

## 라이선스

이 저장소의 코드와 문서는 [MIT](LICENSE)입니다. 데이터에는 적용되지 않습니다.
