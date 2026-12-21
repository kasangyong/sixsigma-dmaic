# sixsigma-dmaic

제약 정제 타정 공정의 배치 수율 손실을 줄이는 6시그마 DMAIC 과제입니다. 실제 생산 데이터 1,005배치로 진행합니다.

분석만 하고 끝내지 않습니다. 개선안을 분석에 쓰지 않은 기간의 실제 배치(시간 홀드아웃 384배치)에 대어 보고, 예상한 효과와 실제 효과가 얼마나 다른지 숫자로 보고합니다. 공장에서 파일럿을 돌릴 수 없으니 홀드아웃이 그 역할을 대신합니다.

## 현재 상태

| 단계 | 상태 |
|---|---|
| 설계와 사전 등록 | 완료 (독립 리뷰 2차 통과) |
| Define | 예정 |
| Measure | 예정 |
| Analyze | 예정 |
| Improve | 예정 |
| Control | 예정 |
| 홀드아웃 검증 | 예정 (Improve·Control에서 판정 기준을 채운 뒤 한 번만 연다) |

설계, 데이터 분할, 검증 가설은 [설계 문서](docs/design/2026-12-21-dmaic-design.md)에 있습니다.

## 데이터

Žagar J., Mihelič J. "Big data collection in pharmaceutical manufacturing and its use for product quality predictions." *Scientific Data* 9, 99 (2022). [doi:10.1038/s41597-022-01203-x](https://doi.org/10.1038/s41597-022-01203-x)

- figshare collection: [10.6084/m9.figshare.c.5645578.v1](https://doi.org/10.6084/m9.figshare.c.5645578.v1)
- 받은 파일은 `data/raw/`에 둡니다: `Laboratory.csv`, `Process.csv`, `Normalization.csv`, `Process.zip`
- **데이터는 이 저장소에 포함하지 않습니다.** 데이터의 이용 조건은 원 출처를 따릅니다

## 라이선스

이 저장소의 코드와 문서는 [MIT](LICENSE)입니다. 데이터에는 적용되지 않습니다.
