# Hackathon Dashboard

Streamlit dashboard for fast data exploration and lightweight ML experiment tracking during hackathons.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Demo Scenario

1. Create the demo CSV.

```bash
python demo/generate_sample_data.py
```

2. Start the dashboard.

```bash
streamlit run app.py
```

3. Open the Data Explorer page and upload `demo/sample_dataset.csv`.

4. In a second terminal, run the demo training script.

```bash
python demo/demo_training.py
```

5. Open the Experiment Tracker page, turn on Auto refresh, and watch the train/valid curves grow in real time.

If scikit-learn is installed, the demo trains a `GradientBoostingRegressor` on the sample dataset. If not, it falls back to a simulated training loop with a 0.3 second delay per iteration.

## Hackathon Checklist

1. Drop the received CSV or Excel file into Data Explorer and confirm row count, missingness, and inferred column types.
2. Pick a likely target in Target Analysis and scan the strongest feature-target patterns.
3. Add `Tracker` to the training script, run training, then watch Experiment Tracker for live train/valid curves and final artifacts.

## Use Tracker In Your Own Training Code

```python
from tracker import Tracker

tracker = Tracker("my_experiment", runs_dir="runs")
tracker.log_params({"model": "my_model", "learning_rate": 0.05})

for step in range(1, 101):
    train_loss = 1.0 / step
    valid_loss = 1.2 / step
    tracker.log({
        "step": step,
        "train_loss": train_loss,
        "valid_loss": valid_loss,
    })

tracker.log_artifact("feature_importance", {"age": 0.4, "income": 0.6})
tracker.finish("completed")
```

## Features

- Data Explorer: CSV/Excel upload, automatic profiling, and EDA charts.
- Experiment Tracker: JSONL polling, live metric curves, run comparison, and JSON artifact rendering.

## Structure

- `app.py`: Streamlit entry point.
- `tracker.py`: Lightweight experiment logger for training scripts.
- `profiling.py`: Data loading and semantic profiling helpers.
- `charts.py`: Plotly chart helpers.
- `demo/`: Sample dataset generator and demo training script.
- `runs/`: Experiment log storage.

## Limitations

- Column type inference is heuristic. Always confirm the inferred target and important ID/date columns before modeling.
- Large datasets are sampled for profiling and charting so the dashboard stays responsive.
- CSV loading tries common encodings and delimiters, but unusual files may need manual cleanup.
- Experiment logs are JSONL-based and local-file based. They are designed for hackathon use, not as a replacement for a full experiment platform.
