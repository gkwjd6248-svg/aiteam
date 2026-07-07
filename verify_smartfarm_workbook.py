from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


path = Path("smartfarm_strawberry_challenge.xlsx")
wb = load_workbook(path, read_only=False)
print("sheets:", wb.sheetnames)

train = pd.read_excel(path, sheet_name="train")
test = pd.read_excel(path, sheet_name="test")
sample = pd.read_excel(path, sheet_name="sample_submission")

print("train shape:", train.shape)
print("test shape:", test.shape)
print("sample shape:", sample.shape)
print("yield in test:", "yield_3day" in test.columns)
print("missing selected:", train[["temperature", "humidity", "co2", "soil_moisture", "ec", "ph"]].isna().sum().to_dict())
print("humidity > 100:", int((train["humidity"] > 100).sum()))
print("solar_radiation < 0:", int((train["solar_radiation"] < 0).sum()))
print("ph outside 5.0~7.5:", int(((train["ph"] < 5.0) | (train["ph"] > 7.5)).sum()))
print("temperature > 40:", int((train["temperature"] > 40).sum()))
print("duplicate timestamps:", int(train["timestamp"].duplicated().sum()))
flatline = train.sort_values(["greenhouse_id", "timestamp"])
gh3_flat = flatline[(flatline["greenhouse_id"] == "GH_03") & (flatline["temperature"] == 21.4)]
print("GH_03 temperature flatline candidates:", len(gh3_flat))

for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]
    bold_headers = all(cell.font.bold for cell in ws[1])
    print(f"{sheet_name}: max_row={ws.max_row}, max_col={ws.max_column}, bold_headers={bold_headers}")
