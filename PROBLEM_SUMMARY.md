# 딸기 스마트팜 AI 예측 문제

## 1. 문제 주제

딸기 스마트팜 환경·생육 데이터를 이용하여 **3일 후 수확량(`yield_3day`)을 예측**하고, 수확량 개선을 위한 **환경 제어 방향을 추천**하시오.

## 2. 문제 배경

스마트팜에서는 온도, 습도, CO2, 토양수분, 토양온도, EC, pH, 일사량, 관수량, LED 보광 시간, 환기율 등 다양한 환경·제어 데이터가 축적된다.

또한 꽃 수, 열매 수, 엽면적, 병해 점수와 같은 생육 데이터도 함께 수집된다.

참가자는 이 데이터를 분석하여 딸기의 단기 수확량을 예측하고, 예측 결과와 Feature Importance를 바탕으로 수확량 개선을 위한 실무적인 환경 제어 방향을 제안해야 한다.

## 3. 제공 파일

파일명: `smartfarm_strawberry_challenge.xlsx`

### 시트 구성

| 시트명 | 설명 |
|---|---|
| `problem_statement` | 문제 설명, 목표, 평가 지표, 주의사항 |
| `train` | 학습 데이터. 목표 변수 `yield_3day` 포함 |
| `test` | 예측 대상 데이터. `yield_3day` 제외 |
| `sample_submission` | 제출 형식 예시 |
| `greenhouse_info` | 온실별 메타데이터 |
| `evaluation_guide` | 평가 기준과 배점 |
| `feature_hint` | 추천 Feature Engineering 아이디어 |

## 4. 데이터 크기

| 데이터 | 행 수 | 비고 |
|---|---:|---|
| `train` | 6,240행 | `yield_3day` 포함 |
| `test` | 1,440행 | `yield_3day` 없음 |
| `sample_submission` | 1,440행 | 제출 예시 |

## 5. 주요 컬럼

### 식별 및 시간 정보

| 컬럼 | 설명 |
|---|---|
| `id` | 행 고유 ID |
| `timestamp` | 관측 시각 |
| `greenhouse_id` | 온실 ID |
| `cultivar` | 딸기 품종 |

### 환경 센서 데이터

| 컬럼 | 설명 |
|---|---|
| `temperature` | 온실 내부 온도 |
| `humidity` | 온실 내부 습도 |
| `co2` | CO2 농도 |
| `soil_moisture` | 토양/배지 수분 |
| `soil_temp` | 토양/배지 온도 |
| `ec` | 양액 EC |
| `ph` | 양액 pH |
| `solar_radiation` | 일사량 |

### 외부 기상 데이터

| 컬럼 | 설명 |
|---|---|
| `outside_temp` | 외부 온도 |
| `outside_humidity` | 외부 습도 |
| `wind_speed` | 풍속 |
| `rainfall` | 강수량 |

### 제어 데이터

| 컬럼 | 설명 |
|---|---|
| `irrigation` | 관수량 |
| `led_time` | LED 보광 시간 |
| `ventilation` | 환기율 |

### 생육 데이터

| 컬럼 | 설명 |
|---|---|
| `flower_count` | 꽃 개수 |
| `fruit_count` | 열매 개수 |
| `leaf_area` | 엽면적 |
| `disease_score` | 병해 점수 |

### 목표 변수

| 컬럼 | 설명 |
|---|---|
| `yield_3day` | 관측 시점 기준 3일 후 예상 수확량 |

## 6. 목표

`train` 데이터를 이용해 모델을 학습하고, `test` 데이터의 각 `id`에 대해 `yield_3day`를 예측한다.

최종 제출 파일은 `sample_submission`과 같은 형식이어야 한다.

| 컬럼 | 설명 |
|---|---|
| `id` | test 데이터의 ID |
| `yield_3day` | 예측한 3일 후 수확량 |

## 7. 평가 지표

평가 지표는 **RMSE(Root Mean Squared Error)** 이다.

RMSE가 낮을수록 좋은 모델이다.

## 8. 평가 기준

| 평가 항목 | 배점 | 설명 |
|---|---:|---|
| 예측 성능 | 50점 | RMSE 기준 모델 성능 |
| 데이터 전처리 | 15점 | 결측치, 이상치, timestamp 중복, 센서 flatline 처리 |
| Feature Engineering | 15점 | 시계열 및 농업 도메인 feature 설계 |
| 검증 설계 | 10점 | 시간순 검증, 온실별 일반화 검토 |
| 의사결정 추천 및 설명 | 10점 | Feature Importance 기반 환경 제어 추천 |

## 9. 반드시 수행할 작업

1. 데이터 EDA
2. 결측치 처리
3. 이상치 처리
4. 시계열 Feature Engineering
5. 농업 도메인 Feature Engineering
6. 모델 학습
7. 검증
8. test 데이터 예측
9. Feature Importance 분석
10. 수확량 개선을 위한 간단한 의사결정 추천

## 10. 데이터 품질 이슈

`train` 데이터에는 의도적으로 다음 문제가 포함되어 있다.

| 문제 유형 | 설명 |
|---|---|
| 결측치 | `temperature`, `humidity`, `co2`, `soil_moisture`, `ec`, `ph` 일부 결측 |
| 이상치 | 습도 100 초과, 음수 일사량, 비정상 pH, 비정상 고온 |
| 센서 고장 패턴 | 특정 온실에서 `temperature`가 일정 구간 같은 값으로 반복되는 flatline 구간 |
| timestamp 문제 | 일부 timestamp 중복 |
| 행 순서 문제 | train 데이터 일부 행 순서가 시간순이 아님 |

## 11. 주의사항

- test 데이터의 미래 정보를 feature로 사용하면 안 된다.
- 목표 변수 `yield_3day`와 직접적으로 연결되는 누수 feature를 만들면 안 된다.
- lag, rolling feature를 만들 때 각 행의 `timestamp` 이후 데이터를 참조하면 안 된다.
- scaler, encoder, imputer 등 학습되는 전처리 객체는 반드시 train 데이터로만 fit해야 한다.
- test 데이터에는 train에서 fit한 전처리 객체를 transform만 해야 한다.
- 시계열 데이터이므로 무작위 KFold보다 시간순 검증을 권장한다.
- 온실별 특성이 있으므로 `greenhouse_id` 기준 차이도 함께 확인하는 것이 좋다.

## 12. 추천 Feature Engineering

| Feature | 설명 |
|---|---|
| GDD | 누적 생육도. `max(일평균온도 - 기준온도, 0)` 형태 |
| VPD | 온도와 습도로 계산하는 증기압포차 |
| DIF | 주간 평균 온도 - 야간 평균 온도 |
| 최근 24시간 평균 온도 | 온실별 rolling mean |
| 최근 24시간 평균 습도 | 고습 지속 여부 파악 |
| 최근 7일 누적 일사량 | 광합성 누적 에너지 |
| lag feature | 1시간, 6시간, 24시간 전 센서값 |
| rolling mean/std | 최근 6/24/72시간 평균과 변동성 |
| 온습도 고위험 지속시간 | 고온 또는 고습 상태의 지속 시간 |
| 관수량과 토양수분 변화량 | 관수 후 배지 반응 또는 관수 효율 |
| CO2 적정범위 이탈시간 | CO2가 600~900ppm 범위를 벗어난 시간 |
| 환경 적정도 점수 | 온도, 습도, CO2, 일사량, EC, pH가 적정 범위에 가까운 정도 |

## 13. 권장 풀이 흐름

1. 엑셀 파일의 `train`, `test`, `greenhouse_info`를 불러온다.
2. `timestamp`를 datetime으로 변환한다.
3. `greenhouse_id`, `timestamp` 기준으로 정렬한다.
4. 결측치, 이상치, 중복 timestamp, flatline 구간을 탐지한다.
5. 결측치와 이상치를 적절히 보정하거나 플래그 feature로 만든다.
6. 시간 정보 feature를 만든다.
   - hour
   - dayofweek
   - month
   - day/night 여부
7. 온실별 lag/rolling feature를 만든다.
8. GDD, VPD, DIF, 누적 일사량 등 농업 도메인 feature를 만든다.
9. train을 시간순으로 나누어 검증 세트를 구성한다.
10. 모델을 학습하고 RMSE를 계산한다.
11. test를 예측해 `sample_submission` 형식으로 저장한다.
12. Feature Importance를 확인하고 수확량 개선을 위한 환경 제어 방향을 제안한다.

## 14. 제출물 예시

최종 제출 파일은 다음 두 컬럼만 포함한다.

| id | yield_3day |
|---|---:|
| TE_00001 | 18.25 |
| TE_00002 | 17.91 |
| TE_00003 | 19.04 |

## 15. 의사결정 추천 예시

모델 해석 결과에 따라 다음과 같은 형태로 제안할 수 있다.

- 최근 24시간 평균 습도가 높고 `disease_score`가 상승하는 구간에서는 환기율을 높여 고습 지속시간을 줄인다.
- 야간 CO2가 낮거나 주간 CO2가 적정 범위보다 낮은 온실은 CO2 공급 전략을 조정한다.
- 토양수분이 낮고 관수 후 수분 상승폭이 작은 온실은 관수량 또는 관수 주기를 점검한다.
- 일사량이 낮은 기간에는 LED 보광 시간을 조정하되, 온도 상승과 습도 저하를 함께 모니터링한다.
- pH 또는 EC가 적정 범위를 벗어난 구간은 양액 조성을 점검한다.
