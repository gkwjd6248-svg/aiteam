# aiteam — 2026 스마트농업 AI 경진대회 (팀 NEXAGO)

농작업의사결정형 AI기반 딸기 재배모델 개발 해커톤용 실행 파이프라인.
config(YAML) 하나로 **알고리즘·데이터셋·모델·하이퍼파라미터**를 지정하면
학습부터 제출 파일 생성까지 수행한다.

## 구조

```
train.py                 # 통합 러너 (config 기반 단일 진입점)
configs/                 # 예시 config 4종
  example_tabular_gbm.yaml    # 정형 GBM 3종 앙상블 (1순위)
  example_tabular_nn.yaml     # 정형 MLP
  example_image.yaml          # 이미지 (timm pretrained)
  example_timeseries.yaml     # 시계열 LSTM
src/                     # 재사용 모듈
  config.py   utils.py   datasets.py   models.py
  registry.py engine.py  metrics.py
scripts/                 # 단독 실행용 백업 스크립트
data/  submissions/  notebooks/   # (데이터·제출물은 .gitignore로 제외)
```

## 사용법

```bash
pip install -r requirements.txt

# config의 값(경로·컬럼명·하이퍼파라미터)만 데이터에 맞게 바꾼 뒤 실행
python train.py --config configs/example_tabular_gbm.yaml
```

## config 핵심 키

- `task`: tabular | image | timeseries
- `algo`: gbm | nn  (gbm은 tabular 전용)
- `model`: gbm은 `lightgbm|xgboost|catboost|all`, nn은 `mlp|lstm|<timm 백본명>`
- `objective`: regression | classification
- `metric`: rmse|mae|macro_f1|accuracy|auc  (지표 방향·손실 자동 결정)
- `data` / `cv` / `hyperparams` / `train`: 데이터·검증·모델·학습 루프 설정

전체 스키마와 기본값은 [src/config.py](src/config.py) 참고.

## 실행 매뉴얼

- [CLAUDE.md](CLAUDE.md) — 해커톤 당일 실행 프로토콜
- [신경망_학습_매뉴얼.md](신경망_학습_매뉴얼.md) — 신경망 코드 템플릿 설명
