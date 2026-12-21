# 부록 A: 변수 사전과 X 허용 목록

Measure 첫 산출물(설계 5절 M-1). 모델링 전에 고정한다. 원본은 `src/dmaic/variables.py`이고, 이 파일은 `scripts/export_variables.py`가 만든다.

- **H1 예측 허용**: 역할이 X이고 시점이 타정 IPC까지인 변수
- **H2 규칙 허용**: 역할이 X이고 배치 전에 정할 수 있는 변수(계획, 원료 수입 기준, 설정값)
- 설정값 대용 변수(평균 속도, 평균 압력)는 실제 설정값이 아니라 설정값을 따라가는 요약값이다. 규칙으로 쓸 때는 '설정값을 이 범위로 둔다'로 옮긴다

H1 허용 56개, H2 허용 26개.

| 변수 | 출처 | 시점 | 사전 조작 | 역할 | 단위 | H1 | H2 | 메모 |
|---|---|---|---|---|---|---|---|---|
| `batch` | lab | 계획 | 아니오 | 식별자 | - |  |  |  |
| `code` | lab | 계획 | 아니오 | 식별자 | - |  |  | product code; 25 levels, sparse in the holdout |
| `api_code` | lab | 계획 | 아니오 | 식별자 | - |  |  | API source/grade code |
| `api_batch` | lab | 원료 | 아니오 | 식별자 | - |  |  | API lot; grouping only |
| `smcc_batch` | lab | 원료 | 아니오 | 식별자 | - |  |  | SMCC lot; grouping only |
| `lactose_batch` | lab | 원료 | 아니오 | 식별자 | - |  |  | lactose lot; grouping only |
| `starch_batch` | lab | 원료 | 아니오 | 식별자 | - |  |  | starch lot; grouping only |
| `campaign_id` | derived | 계획 | 아니오 | 식별자 | - |  |  | (code, campaign) from the time series |
| `strength_mg` | derived | 계획 | 아니오 | X | mg | O |  | registered product strength |
| `size` | lab | 계획 | 아니오 | X | tablets | O |  | registered batch size; changing it needs change control, out of scope as a rule |
| `start_ym` | derived | 계획 | 아니오 | 식별자 | yyyymm |  |  | time; not an X (the holdout lies outside its range, a model would extrapolate) |
| `campaign_pos` | derived | 계획 | 아니오 | X | - | O |  | position in the campaign; the first batch cannot be avoided, so not a rule |
| `campaign_len` | derived | 계획 | 예 | X | batches |  | O | realised campaign length as a proxy for the planned length (no plan record); reverse causation possible if poor batches end a campaign early; rule candidate only, not an H1 predictor |
| `api_water` | lab | 원료 | 예 | X | % | O | O |  |
| `api_total_impurities` | lab | 원료 | 예 | X | % | O | O |  |
| `api_l_impurity` | lab | 원료 | 예 | X | % | O | O |  |
| `api_content` | lab | 원료 | 예 | X | % | O | O |  |
| `api_ps01` | lab | 원료 | 예 | X | um | O | O | particle size d10 |
| `api_ps05` | lab | 원료 | 예 | X | um | O | O | particle size d50 |
| `api_ps09` | lab | 원료 | 예 | X | um | O | O | particle size d90 |
| `lactose_water` | lab | 원료 | 예 | X | % | O | O |  |
| `lactose_sieve0045` | lab | 원료 | 예 | X | % | O | O | residue on 0.045 mm |
| `lactose_sieve015` | lab | 원료 | 예 | X | % | O | O | residue on 0.15 mm |
| `lactose_sieve025` | lab | 원료 | 예 | X | % | O | O | residue on 0.25 mm |
| `smcc_water` | lab | 원료 | 예 | X | % | O | O |  |
| `smcc_td` | lab | 원료 | 예 | X | g/ml | O | O | tapped density |
| `smcc_bd` | lab | 원료 | 예 | X | g/ml | O | O | bulk density |
| `smcc_ps01` | lab | 원료 | 예 | X | um | O | O |  |
| `smcc_ps05` | lab | 원료 | 예 | X | um | O | O |  |
| `smcc_ps09` | lab | 원료 | 예 | X | um | O | O |  |
| `starch_ph` | lab | 원료 | 예 | X | - | O | O |  |
| `starch_water` | lab | 원료 | 예 | X | % | O | O |  |
| `tbl_speed_mean` | process | 설정값 | 예 | X | tablets/h | O | O | mean speed excl. stops; tracks the setpoint |
| `fom_mean` | process | 설정값 | 예 | X | rpm | O | O | filling device speed; tracks the setpoint |
| `main_CompForce mean` | process | 설정값 | 예 | X | kN | O | O | tracks the force target |
| `main_CompForce_median` | process | 설정값 | 예 | X | kN | O | O | tracks the force target |
| `pre_CompForce_mean` | process | 설정값 | 예 | X | kN | O | O | tracks the pre-compression target |
| `cyl_height_mean` | process | 설정값 | 예 | X | mm | O | O | cylindrical (punch gap) height setting |
| `SREL_startup_mean` | process | 시동 중 | 아니오 | X | % | O |  | force variability during start-up |
| `Startup_tbl_fill_maxDifference` | process | 시동 중 | 아니오 | X | mm | O |  |  |
| `Startup_main_CompForce_mean` | process | 시동 중 | 아니오 | X | kN | O |  |  |
| `Startup_tbl_fill_mean` | process | 시동 중 | 아니오 | X | mm | O |  |  |
| `weekend` | process | 생산 중 | 아니오 | X | yes/no | O |  | batch ran over a weekend; long or stopped batches reach the weekend, so a result, not a plan |
| `tbl_speed_change` | process | 생산 중 | 아니오 | X | count | O |  |  |
| `tbl_speed_0_duration` | process | 생산 중 | 아니오 | X | time units | O |  | time at speed 0 |
| `fom_change` | process | 생산 중 | 아니오 | X | count | O |  |  |
| `SREL_production_mean` | process | 생산 중 | 아니오 | X | % | O |  |  |
| `SREL_production_max` | process | 생산 중 | 아니오 | X | % | O |  |  |
| `main_CompForce_sd` | process | 생산 중 | 아니오 | X | kN | O |  |  |
| `tbl_fill_mean` | process | 생산 중 | 아니오 | X | mm | O |  | fill depth is moved by the weight/force control loop |
| `tbl_fill_sd` | process | 생산 중 | 아니오 | X | mm | O |  |  |
| `stiffness_mean` | process | 생산 중 | 아니오 | X | N | O |  |  |
| `stiffness_max` | process | 생산 중 | 아니오 | X | N | O |  |  |
| `stiffness_min` | process | 생산 중 | 아니오 | X | N | O |  |  |
| `ejection_mean` | process | 생산 중 | 아니오 | X | N | O |  |  |
| `ejection_max` | process | 생산 중 | 아니오 | X | N | O |  |  |
| `ejection_min` | process | 생산 중 | 아니오 | X | N | O |  |  |
| `tbl_min_thickness` | lab | 타정 IPC | 아니오 | X | mm | O |  |  |
| `tbl_max_thickness` | lab | 타정 IPC | 아니오 | X | mm | O |  |  |
| `tbl_min_weight` | lab | 타정 IPC | 아니오 | X | mg | O |  |  |
| `tbl_max_weight` | lab | 타정 IPC | 아니오 | X | mg | O |  |  |
| `tbl_rsd_weight` | lab | 타정 IPC | 아니오 | X | % | O |  |  |
| `tbl_min_hardness` | lab | 타정 IPC | 아니오 | X | N | O |  |  |
| `tbl_max_hardness` | lab | 타정 IPC | 아니오 | X | N | O |  |  |
| `tbl_av_hardness` | lab | 타정 IPC | 아니오 | 제외 | N |  |  | average outside min-max (all data 47.7%, analysis 77%) |
| `tbl_max_diameter` | lab | 타정 IPC | 아니오 | X | mm | O |  | tooling size; fixed per product |
| `tbl_tensile` | lab | 타정 IPC | 아니오 | X | MPa | O |  |  |
| `fct_min_thickness` | lab | 코팅 후 | 아니오 | 제외 | mm |  |  | after the scope |
| `fct_max_thickness` | lab | 코팅 후 | 아니오 | 제외 | mm |  |  | after the scope |
| `fct_rsd_weight` | lab | 코팅 후 | 아니오 | 제외 | % |  |  | after the scope |
| `fct_min_hardness` | lab | 코팅 후 | 아니오 | 제외 | N |  |  | after the scope |
| `fct_max_hardness` | lab | 코팅 후 | 아니오 | 제외 | N |  |  | after the scope |
| `fct_av_hardness` | lab | 코팅 후 | 아니오 | 제외 | N |  |  | average outside min-max in 34% of batches |
| `fct_max_diameter` | lab | 코팅 후 | 아니오 | 제외 | mm |  |  | after the scope |
| `fct_tensile` | lab | 코팅 후 | 아니오 | 제외 | MPa |  |  | after the scope |
| `batch_yield` | lab | 코팅 후 | 아니오 | Y | % |  |  | primary Y = 100 - batch_yield |
| `tbl_yield` | lab | 타정 IPC | 아니오 | Y 구성요소 | % |  |  |  |
| `startup_waste` | process | 시동 중 | 아니오 | Y 구성요소 | tablets |  |  |  |
| `total_waste` | process | 생산 중 | 아니오 | Y 구성요소 | tablets/100k |  |  | normalised press rejects |
| `dissolution_av` | lab | 출하 시험 | 아니오 | Y | % |  |  | secondary Y1 |
| `dissolution_min` | lab | 출하 시험 | 아니오 | Y | % |  |  | secondary Y1 |
| `impurities_total` | lab | 출하 시험 | 아니오 | Y | % |  |  | secondary Y2 |
| `impurity_o` | lab | 출하 시험 | 아니오 | 제외 | % |  |  | component of impurities_total |
| `impurity_l` | lab | 출하 시험 | 아니오 | 제외 | % |  |  | component of impurities_total |
| `resodual_solvent` | lab | 출하 시험 | 아니오 | 제외 | % |  |  | not a project Y |
| `Drug release average (%)` | process | 출하 시험 | 아니오 | 제외 | % |  |  | duplicate of lab result |
| `Drug release min (%)` | process | 출하 시험 | 아니오 | 제외 | % |  |  | duplicate of lab result |
| `Residual solvent` | process | 출하 시험 | 아니오 | 제외 | % |  |  | duplicate of lab result |
| `Total impurities` | process | 출하 시험 | 아니오 | 제외 | % |  |  | duplicate of lab result |
| `Impurity O` | process | 출하 시험 | 아니오 | 제외 | % |  |  | duplicate of lab result |
| `Impurity L` | process | 출하 시험 | 아니오 | 제외 | % |  |  | duplicate of lab result |
