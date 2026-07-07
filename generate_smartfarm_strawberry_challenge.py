from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


OUTPUT_FILE = Path("smartfarm_strawberry_challenge.xlsx")
RANDOM_SEED = 20260707


def clip_round(values, low, high, decimals=2):
    return np.round(np.clip(values, low, high), decimals)


def suitability_score(values, optimum, tolerance):
    return np.exp(-((values - optimum) / tolerance) ** 2)


def build_greenhouse_info() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["GH_01", "Jinju", "Venlo glass", "Hydroponic substrate", 880, "2025-09-10"],
            ["GH_02", "Nonsan", "Plastic multi-span", "Soil bed", 720, "2025-09-13"],
            ["GH_03", "Damyang", "Venlo glass", "Hydroponic substrate", 960, "2025-09-08"],
            ["GH_04", "Miryang", "Plastic multi-span", "High-bed substrate", 810, "2025-09-16"],
            ["GH_05", "Pyeongtaek", "Semi-closed glass", "Hydroponic substrate", 1050, "2025-09-11"],
            ["GH_06", "Hwasun", "Plastic single-span", "Soil bed", 640, "2025-09-20"],
        ],
        columns=[
            "greenhouse_id",
            "location",
            "greenhouse_type",
            "cultivation_method",
            "area_m2",
            "planting_date",
        ],
    )


def generate_base_data(n_rows: int, start: str, include_target: bool, rng: np.random.Generator) -> pd.DataFrame:
    greenhouse_ids = np.array(["GH_01", "GH_02", "GH_03", "GH_04", "GH_05", "GH_06"])
    cultivars = {
        "GH_01": "Seolhyang",
        "GH_02": "Maehyang",
        "GH_03": "Kuemsil",
        "GH_04": "Seolhyang",
        "GH_05": "Jukhyang",
        "GH_06": "Maehyang",
    }
    gh_effect = {
        "GH_01": 0.7,
        "GH_02": -0.2,
        "GH_03": 0.3,
        "GH_04": 0.0,
        "GH_05": 0.9,
        "GH_06": -0.6,
    }
    cultivar_effect = {
        "Seolhyang": 0.4,
        "Maehyang": -0.1,
        "Kuemsil": 0.2,
        "Jukhyang": 0.5,
    }

    timestamps = pd.date_range(start=start, periods=n_rows, freq="h")
    greenhouse_id = rng.choice(greenhouse_ids, size=n_rows, p=[0.18, 0.16, 0.18, 0.16, 0.17, 0.15])
    cultivar = np.array([cultivars[gh] for gh in greenhouse_id])

    hour = timestamps.hour.to_numpy()
    day_of_year = timestamps.dayofyear.to_numpy()
    seasonal = np.sin(2 * np.pi * (day_of_year - 80) / 365)
    daylight = ((hour >= 6) & (hour <= 18)).astype(float)
    daylight_curve = np.maximum(0, np.sin(np.pi * (hour - 6) / 12))

    gh_temp_bias = np.array([gh_effect[gh] for gh in greenhouse_id])
    outside_temp = 9 + 9 * seasonal + 5 * np.sin(2 * np.pi * (hour - 7) / 24) + rng.normal(0, 2.2, n_rows)
    outside_humidity = 76 - 14 * daylight_curve - 0.45 * outside_temp + rng.normal(0, 7, n_rows)
    rainfall_prob = np.clip(0.08 + (outside_humidity - 70) / 500, 0.02, 0.22)
    rainfall = rng.gamma(1.2, 1.6, n_rows) * (rng.random(n_rows) < rainfall_prob)
    wind_speed = rng.gamma(2.0, 0.7, n_rows) + 0.25 * (rainfall > 0)

    solar_radiation = 720 * daylight_curve * np.clip(0.85 - rainfall / 12 + rng.normal(0, 0.09, n_rows), 0.08, 1.12)
    led_time = np.where((hour < 6) | (hour > 18), rng.uniform(0.5, 4.5, n_rows), rng.uniform(0, 1.2, n_rows))
    led_time = np.where(solar_radiation < 150, led_time + rng.uniform(0.2, 1.4, n_rows), led_time)

    ventilation = np.clip(
        18 + 1.2 * np.maximum(outside_temp - 10, 0) + 0.035 * solar_radiation + rng.normal(0, 6, n_rows),
        0,
        100,
    )
    temperature = (
        18.5
        + 0.23 * outside_temp
        + 3.0 * daylight_curve
        + 0.015 * solar_radiation
        - 0.045 * ventilation
        + gh_temp_bias
        + rng.normal(0, 1.2, n_rows)
    )
    humidity = 72 - 0.95 * (temperature - 18) - 0.12 * ventilation + 5 * rainfall + rng.normal(0, 5.5, n_rows)
    co2 = 620 + 310 * ((hour < 8) | (hour > 18)).astype(float) - 2.3 * ventilation + rng.normal(0, 70, n_rows)

    soil_temp = temperature - 1.2 + rng.normal(0, 0.9, n_rows)
    evap_demand = 0.018 * solar_radiation + 0.08 * np.maximum(temperature - 20, 0)
    soil_moisture_raw = 34 + 7 * rainfall - 0.35 * evap_demand + rng.normal(0, 3.0, n_rows)
    irrigation = np.clip(2.2 + 0.32 * np.maximum(38 - soil_moisture_raw, 0) + 0.002 * solar_radiation + rng.normal(0, 0.7, n_rows), 0, 9)
    soil_moisture = soil_moisture_raw + 0.9 * irrigation
    ec = 1.6 + 0.11 * irrigation - 0.012 * rainfall + rng.normal(0, 0.25, n_rows)
    ph = 6.25 - 0.08 * (ec - 1.8) + rng.normal(0, 0.22, n_rows)

    growth_day = np.arange(n_rows) / 24
    flowering_wave = 1 / (1 + np.exp(-(growth_day - 35) / 10))
    fruiting_wave = 1 / (1 + np.exp(-(growth_day - 55) / 12))
    gh_growth = np.array([gh_effect[gh] for gh in greenhouse_id])
    cultivar_growth = np.array([cultivar_effect[c] for c in cultivar])

    temp_fit = suitability_score(temperature, 21.0, 5.0)
    humidity_fit = suitability_score(humidity, 72.0, 17.0)
    co2_fit = suitability_score(co2, 780.0, 260.0)
    light_fit = suitability_score(solar_radiation + 55 * led_time, 520.0, 300.0)
    water_fit = suitability_score(soil_moisture, 43.0, 9.0)
    nutrient_fit = suitability_score(ec, 1.9, 0.65) * suitability_score(ph, 6.2, 0.65)
    env_fit = 0.20 * temp_fit + 0.16 * humidity_fit + 0.18 * co2_fit + 0.18 * light_fit + 0.16 * water_fit + 0.12 * nutrient_fit

    flower_count = rng.poisson(np.clip(9 + 29 * flowering_wave + 4 * env_fit + gh_growth + cultivar_growth, 2, 60))
    fruit_count = rng.poisson(np.clip(4 + 0.62 * flower_count * fruiting_wave + 3 * env_fit + cultivar_growth, 1, 55))
    leaf_area = 850 + 21 * flower_count + 34 * fruit_count + 170 * env_fit + rng.normal(0, 135, n_rows)

    disease_risk = (
        0.8
        + 1.8 * (humidity > 88)
        + 1.2 * (temperature > 27)
        + 0.8 * (ventilation < 15)
        + 0.7 * (rainfall > 0)
        + rng.normal(0, 0.8, n_rows)
    )
    disease_score = np.clip(disease_risk, 0, 5)

    data = pd.DataFrame(
        {
            "id": [f"{'TR' if include_target else 'TE'}_{i:05d}" for i in range(1, n_rows + 1)],
            "timestamp": timestamps,
            "greenhouse_id": greenhouse_id,
            "cultivar": cultivar,
            "temperature": clip_round(temperature, 12, 32, 2),
            "humidity": clip_round(humidity, 40, 100, 2),
            "co2": clip_round(co2, 350, 1200, 1),
            "soil_moisture": clip_round(soil_moisture, 18, 68, 2),
            "soil_temp": clip_round(soil_temp, 10, 29, 2),
            "ec": clip_round(ec, 0.8, 3.5, 2),
            "ph": clip_round(ph, 5.0, 7.5, 2),
            "solar_radiation": clip_round(solar_radiation, 0, 950, 1),
            "outside_temp": clip_round(outside_temp, -8, 34, 2),
            "outside_humidity": clip_round(outside_humidity, 28, 100, 2),
            "wind_speed": clip_round(wind_speed, 0, 9, 2),
            "rainfall": clip_round(rainfall, 0, 25, 2),
            "irrigation": clip_round(irrigation, 0, 9, 2),
            "led_time": clip_round(led_time, 0, 6, 2),
            "ventilation": clip_round(ventilation, 0, 100, 1),
            "flower_count": flower_count.astype(int),
            "fruit_count": fruit_count.astype(int),
            "leaf_area": clip_round(leaf_area, 450, 4200, 1),
            "disease_score": clip_round(disease_score, 0, 5, 2),
        }
    )

    if include_target:
        area_factor = np.array([1 + gh_effect[gh] * 0.025 for gh in greenhouse_id])
        yield_3day = (
            0.09 * data["flower_count"].to_numpy()
            + 0.34 * data["fruit_count"].to_numpy()
            + 0.0035 * data["leaf_area"].to_numpy()
            + 10.5 * env_fit
            + 0.35 * cultivar_growth
            - 2.15 * data["disease_score"].to_numpy()
            + 0.16 * data["irrigation"].to_numpy()
            + rng.normal(0, 2.2, n_rows)
        )
        data["yield_3day"] = np.round(np.clip(yield_3day * area_factor, 0, None), 2)

    return data


def inject_train_quality_issues(train: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    train = train.copy()
    n = len(train)

    for col, rate in {
        "temperature": 0.018,
        "humidity": 0.016,
        "co2": 0.015,
        "soil_moisture": 0.014,
        "ec": 0.012,
        "ph": 0.011,
    }.items():
        idx = rng.choice(n, size=max(1, int(n * rate)), replace=False)
        train.loc[idx, col] = np.nan

    for col, low, high, rate in [
        ("humidity", 103, 128, 0.006),
        ("solar_radiation", -220, -5, 0.005),
        ("ph", 2.7, 9.8, 0.006),
        ("temperature", 42, 58, 0.004),
    ]:
        idx = rng.choice(n, size=max(1, int(n * rate)), replace=False)
        if col == "ph":
            train.loc[idx, col] = np.round(rng.choice([rng.uniform(2.7, 4.2), rng.uniform(8.2, 9.8)], size=len(idx)), 2)
        else:
            train.loc[idx, col] = np.round(rng.uniform(low, high, size=len(idx)), 2)

    gh3_idx = train.index[train["greenhouse_id"] == "GH_03"].to_numpy()
    if len(gh3_idx) > 180:
        start_pos = int(len(gh3_idx) * 0.42)
        flat_idx = gh3_idx[start_pos : start_pos + 96]
        train.loc[flat_idx, "temperature"] = 21.4

    duplicate_idx = rng.choice(n, size=int(n * 0.008), replace=False)
    train.loc[duplicate_idx, "timestamp"] = train.loc[np.maximum(duplicate_idx - 1, 0), "timestamp"].to_numpy()

    shuffled = train.sample(frac=1, random_state=RANDOM_SEED + 17).reset_index(drop=True)
    return shuffled


def build_text_sheets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    problem_statement = pd.DataFrame(
        [
            ["문제명", "딸기 스마트팜 환경·생육 데이터를 이용하여 3일 후 수확량을 예측하고, 수확량 개선을 위한 환경 제어 방향을 추천하시오."],
            ["문제 배경", "스마트팜에서는 온도, 습도, CO2, 토양수분, EC, pH, 일사량, 관수, 환기 등 다양한 센서와 제어 이력이 축적됩니다. 참가자는 환경·생육 데이터를 분석하여 단기 수확량을 예측하고, 수확량 개선을 위한 실무적 제어 방향을 제안해야 합니다."],
            ["제공 데이터 설명", "train 시트는 학습용 데이터이며 환경 센서, 외기 조건, 제어 이력, 생육 지표, 병해 점수, 목표 변수 yield_3day를 포함합니다. test 시트는 예측 대상 데이터이며 yield_3day가 제공되지 않습니다. greenhouse_info는 온실 위치, 유형, 재배 방식, 면적, 정식일 정보를 제공합니다."],
            ["목표 변수", "yield_3day: 해당 관측 시점 기준 3일 후 예상 수확량 지표입니다. 단위는 가상의 kg/구역 기준으로 해석합니다."],
            ["평가 지표", "RMSE(Root Mean Squared Error)를 사용합니다. 예측값과 실제 yield_3day의 차이가 작을수록 높은 점수를 받습니다."],
            ["제출 형식", "sample_submission 시트와 동일하게 id, yield_3day 두 컬럼을 제출합니다. id 순서는 test 시트와 일치시키는 것을 권장합니다."],
            ["주의사항", "train 데이터에는 결측치, 이상치, 센서 flatline, timestamp 중복, 행 순서 섞임이 의도적으로 포함되어 있습니다. EDA를 통해 품질 문제를 식별하고 적절히 처리하십시오."],
            ["데이터 누수 금지", "test의 미래 정보나 목표 변수에 해당하는 정보를 feature로 사용하면 안 됩니다. lag/rolling feature 생성 시 각 행의 timestamp 이후 정보를 참조하지 않도록 주의하십시오."],
            ["전처리 fit 기준", "scaler, encoder, imputer 등 학습되는 전처리 객체는 반드시 train 데이터로만 fit해야 하며, test에는 transform만 적용해야 합니다."],
            ["검증 권장", "시계열 데이터이므로 무작위 KFold보다 시간순 검증 또는 온실/기간을 고려한 검증을 권장합니다. 예: 과거 기간으로 학습하고 이후 기간으로 검증."],
            ["권장 수행 절차", "EDA, 결측치 처리, 이상치 처리, 시계열 Feature Engineering, 농업 도메인 Feature Engineering, 모델 학습, 검증, 예측, Feature Importance 분석, 환경 제어 추천 순서로 접근하십시오."],
        ],
        columns=["항목", "내용"],
    )

    evaluation_guide = pd.DataFrame(
        [
            ["예측 성능", 50, "RMSE 기준 모델 성능. 검증 설계와 과적합 방지 여부를 함께 고려합니다."],
            ["데이터 전처리", 15, "결측치, 이상치, timestamp 중복, 센서 flatline 탐지 및 처리의 타당성."],
            ["Feature Engineering", 15, "GDD, VPD, DIF, lag, rolling, 누적 일사량, 관수-토양수분 반응 등 도메인 feature의 창의성과 타당성."],
            ["검증 설계", 10, "시간순 검증, 온실별 일반화 검토, train-only fit 원칙 준수."],
            ["의사결정 추천 및 설명", 10, "Feature Importance와 농업 지식을 바탕으로 환경 제어 방향을 간단하고 실행 가능하게 제안."],
        ],
        columns=["평가 항목", "배점", "세부 기준"],
    )

    feature_hint = pd.DataFrame(
        [
            ["GDD", "max((일평균온도 - 기준온도), 0)을 누적하여 생육 누적 열량을 표현합니다."],
            ["VPD", "온도와 상대습도로 증기압포차를 계산하여 증산 스트레스와 병해 위험을 추정합니다."],
            ["DIF", "주간 평균 온도 - 야간 평균 온도로 생장 균형을 표현합니다."],
            ["최근 24시간 평균 온도", "시간순 정렬 후 greenhouse_id별 rolling mean으로 단기 환경 상태를 요약합니다."],
            ["최근 24시간 평균 습도", "고습 지속 여부와 병해 위험을 반영할 수 있습니다."],
            ["최근 7일 누적 일사량", "광합성 누적 에너지와 과실 비대 가능성을 표현합니다."],
            ["lag feature", "1시간, 6시간, 24시간 전 환경·생육 값을 사용하되 미래 정보 참조를 금지합니다."],
            ["rolling mean", "최근 6/24/72시간 평균, 표준편차, 최소·최대값으로 안정성과 변동성을 표현합니다."],
            ["온습도 고위험 지속시간", "예: temperature > 27 또는 humidity > 88인 시간이 연속/누적될수록 병해 및 품질 저하 위험이 커질 수 있습니다."],
            ["관수량과 토양수분 변화량", "irrigation 이후 soil_moisture 변화량을 계산해 관수 효율 또는 배지 반응을 추정합니다."],
            ["CO2 적정범위 이탈시간", "CO2가 600~900ppm 범위를 벗어난 시간을 집계해 광합성 제한 가능성을 표현합니다."],
            ["환경 적정도 점수", "온도, 습도, CO2, 일사량, EC, pH가 작물 적정 범위에 가까운 정도를 점수화합니다."],
        ],
        columns=["추천 Feature", "설명"],
    )
    return problem_statement, evaluation_guide, feature_hint


def format_workbook(path: Path) -> None:
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    text_fill = PatternFill("solid", fgColor="EAF4EA")

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        if ws.title in {"problem_statement", "evaluation_guide", "feature_hint"}:
            ws.freeze_panes = "A2"
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                row[0].fill = text_fill

        for column_cells in ws.columns:
            column_letter = get_column_letter(column_cells[0].column)
            max_len = 0
            for cell in column_cells:
                value = cell.value
                if value is None:
                    continue
                max_len = max(max_len, min(len(str(value)), 80))
            if ws.title in {"train", "test"}:
                width = min(max(max_len + 2, 10), 22)
            else:
                width = min(max(max_len + 2, 12), 75)
            ws.column_dimensions[column_letter].width = width

        if ws.title in {"problem_statement", "evaluation_guide", "feature_hint"}:
            for row_idx in range(2, ws.max_row + 1):
                ws.row_dimensions[row_idx].height = 42

    wb.save(path)


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    greenhouse_info = build_greenhouse_info()
    train = generate_base_data(6_240, "2026-01-01 00:00:00", include_target=True, rng=rng)
    train = inject_train_quality_issues(train, rng)
    test = generate_base_data(1_440, "2026-09-18 00:00:00", include_target=False, rng=rng)
    sample_submission = pd.DataFrame({"id": test["id"], "yield_3day": 0.0})
    problem_statement, evaluation_guide, feature_hint = build_text_sheets()

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl", datetime_format="yyyy-mm-dd hh:mm:ss") as writer:
        problem_statement.to_excel(writer, sheet_name="problem_statement", index=False)
        train.to_excel(writer, sheet_name="train", index=False)
        test.to_excel(writer, sheet_name="test", index=False)
        sample_submission.to_excel(writer, sheet_name="sample_submission", index=False)
        greenhouse_info.to_excel(writer, sheet_name="greenhouse_info", index=False)
        evaluation_guide.to_excel(writer, sheet_name="evaluation_guide", index=False)
        feature_hint.to_excel(writer, sheet_name="feature_hint", index=False)

    format_workbook(OUTPUT_FILE)

    print(f"생성 완료: {OUTPUT_FILE.resolve()}")
    print("시트 설명:")
    print("- problem_statement: 문제 배경, 목표, 평가 지표, 제출 형식, 주의사항")
    print(f"- train: 학습 데이터 {len(train):,}행, yield_3day 포함")
    print(f"- test: 예측 대상 데이터 {len(test):,}행, yield_3day 제외")
    print("- sample_submission: 제출 예시 id, yield_3day")
    print("- greenhouse_info: 온실 메타데이터")
    print("- evaluation_guide: 점수 배점 및 평가 기준")
    print("- feature_hint: 추천 시계열/농업 도메인 feature")


if __name__ == "__main__":
    main()
