from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from charts import correlation_heatmap, feature_vs_target, missing_heatmap, univariate_chart
from profiling import load_table, profile_dataframe, suggest_target_columns


st.set_page_config(
    page_title="Hackathon Dashboard",
    layout="wide",
)


def render_data_explorer() -> None:
    st.title("Data Explorer")

    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if uploaded_file is None:
        st.info("Upload a CSV or Excel file to start profiling.")
        return

    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower()
    sheet_name = None

    if suffix in {".xlsx", ".xls"}:
        try:
            sheet_names = get_excel_sheets(uploaded_file.name, file_bytes)
            sheet_name = st.selectbox("Sheet", sheet_names)
        except Exception as exc:
            st.error(f"Could not inspect Excel sheets: {exc}")
            return

    try:
        df = read_uploaded_table(uploaded_file.name, file_bytes, sheet_name)
    except Exception as exc:
        st.error(f"Could not load file: {exc}")
        return

    if df.empty:
        st.warning("The uploaded file was read successfully, but it has no rows.")

    profile = get_profile(df)
    render_profile_summary(profile)

    overview_tab, target_tab = st.tabs(["Overview", "Target Analysis"])
    with overview_tab:
        render_overview(df, profile)
    with target_tab:
        render_target_analysis(df, profile)


def render_experiment_tracker() -> None:
    st.title("Experiment Tracker")

    runs_dir = Path(__file__).parent / "runs"
    runs_dir.mkdir(exist_ok=True)
    runs = scan_runs(runs_dir)

    auto_refresh = st.toggle("Auto refresh", value=False)
    if not runs:
        st.info("No runs found yet. Training logs will appear under the runs directory.")
        if auto_refresh:
            time.sleep(2)
            st.rerun()
        return

    run_rows = pd.DataFrame([run_summary_row(run) for run in runs])
    st.dataframe(run_rows, use_container_width=True, hide_index=True)

    details_tab, compare_tab = st.tabs(["Run Detail", "Compare"])
    with details_tab:
        labels = [run["label"] for run in runs]
        selected_label = st.selectbox("Run", labels)
        selected_run = runs[labels.index(selected_label)]
        render_run_detail(selected_run)

    with compare_tab:
        render_run_compare(runs)

    if auto_refresh and any(run["status"] == "running" for run in runs):
        time.sleep(2)
        st.rerun()


@st.cache_data(show_spinner="Reading table...")
def read_uploaded_table(file_name: str, file_bytes: bytes, sheet_name: str | None = None) -> pd.DataFrame:
    suffix = Path(file_name).suffix.lower()
    buffer = BytesIO(file_bytes)
    buffer.name = file_name

    if suffix in {".xlsx", ".xls"} and sheet_name:
        df = pd.read_excel(buffer, sheet_name=sheet_name)
        df.attrs["active_sheet"] = sheet_name
        return df

    return load_table(buffer)


@st.cache_data(show_spinner="Inspecting workbook...")
def get_excel_sheets(file_name: str, file_bytes: bytes) -> list[str]:
    buffer = BytesIO(file_bytes)
    buffer.name = file_name
    excel_file = pd.ExcelFile(buffer)
    return list(excel_file.sheet_names)


@st.cache_data(show_spinner="Profiling dataframe...")
def get_profile(df: pd.DataFrame) -> dict[str, Any]:
    return profile_dataframe(df)


def render_profile_summary(profile: dict[str, Any]) -> None:
    summary = profile.get("summary", {})
    columns = profile.get("columns", [])
    total_missing = sum(float(col.get("missing_ratio", 0.0)) > 0 for col in columns)
    avg_missing = sum(float(col.get("missing_ratio", 0.0)) for col in columns) / max(len(columns), 1)

    metrics = st.columns(5)
    metrics[0].metric("Rows", f"{int(summary.get('n_rows', 0)):,}")
    metrics[1].metric("Columns", f"{int(summary.get('n_cols', 0)):,}")
    metrics[2].metric("Memory", f"{float(summary.get('memory_mb', 0.0)):.2f} MB")
    metrics[3].metric("Duplicate Rows", f"{int(summary.get('duplicate_rows', 0)):,}")
    metrics[4].metric("Missing Columns", f"{total_missing:,}", f"{avg_missing:.1%} avg")

    if summary.get("sampled"):
        st.caption(f"Profiling used a {int(summary.get('profiled_rows', 0)):,}-row sample; row count is from the full dataset.")

    type_table = pd.DataFrame(columns)
    if not type_table.empty:
        display_cols = ["name", "type", "dtype", "n_unique", "missing_ratio", "sample_values"]
        type_table = type_table[display_cols].copy()
        type_table["sample_values"] = type_table["sample_values"].map(format_sample_values_for_display)
        st.dataframe(type_table[display_cols], use_container_width=True, hide_index=True)


def render_overview(df: pd.DataFrame, profile: dict[str, Any]) -> None:
    st.subheader("Dataset Overview")

    left, right = st.columns(2)
    with left:
        safe_plot("Missing Heatmap", lambda: missing_heatmap(df), use_container_width=True)
    with right:
        safe_plot("Correlation Heatmap", lambda: correlation_heatmap(df), use_container_width=True)

    st.subheader("Univariate Charts")
    chart_columns = [
        col for col in profile.get("columns", [])
        if col.get("type") in {"numeric", "categorical", "datetime"}
    ]
    if not chart_columns:
        st.info("No numeric, categorical, or datetime columns were detected for univariate charts.")
        return

    for index, col in enumerate(chart_columns):
        if index % 3 == 0:
            grid = st.columns(3)
        with grid[index % 3]:
            name = str(col.get("name"))
            col_type = str(col.get("type"))
            safe_plot(name, lambda name=name, col_type=col_type: univariate_chart(df, name, col_type), use_container_width=True)


def render_target_analysis(df: pd.DataFrame, profile: dict[str, Any]) -> None:
    candidates = suggest_target_columns(profile)
    if not candidates:
        st.info("No numeric or low-cardinality categorical target candidates were detected.")
        return

    target_col = st.selectbox("Target", candidates)
    type_by_name = {str(col.get("name")): str(col.get("type")) for col in profile.get("columns", [])}
    target_type = type_by_name.get(target_col, "text")

    st.subheader("Feature vs Target")
    features = [col for col in profile.get("columns", []) if str(col.get("name")) != target_col]
    supported_pairs = 0

    for col in features:
        feature_col = str(col.get("name"))
        feature_type = str(col.get("type"))
        if not is_supported_pair(feature_type, target_type):
            continue

        supported_pairs += 1
        safe_plot(
            f"{feature_col} vs {target_col}",
            lambda feature_col=feature_col, feature_type=feature_type: feature_vs_target(
                df,
                feature_col,
                target_col,
                feature_type,
                target_type,
            ),
            use_container_width=True,
        )

    if supported_pairs == 0:
        st.info("No supported feature and target chart pairs were found for this target.")


def safe_plot(title: str, build_fig: Any, use_container_width: bool = True) -> None:
    try:
        fig = build_fig()
        st.plotly_chart(fig, use_container_width=use_container_width)
    except Exception as exc:
        st.warning(f"{title} failed: {exc}")


def is_supported_pair(feature_type: str, target_type: str) -> bool:
    return (feature_type, target_type) in {
        ("numeric", "numeric"),
        ("categorical", "numeric"),
        ("numeric", "categorical"),
        ("categorical", "categorical"),
        ("datetime", "numeric"),
    }


def format_sample_values_for_display(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def scan_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs = []
    for run_dir in runs_dir.iterdir():
        if not run_dir.is_dir():
            continue
        events = read_events(run_dir / "events.jsonl")
        status_data = read_json(run_dir / "status.json", {})
        status = str(status_data.get("status") or "running")
        start_ts = infer_start_ts(run_dir, events)
        runs.append(
            {
                "path": run_dir,
                "name": infer_run_name(run_dir),
                "label": run_dir.name,
                "status": status,
                "start_ts": start_ts,
                "events": events,
                "last_score": infer_last_score(events),
            }
        )

    return sorted(runs, key=lambda run: run.get("start_ts") or 0.0, reverse=True)


def render_run_detail(run: dict[str, Any]) -> None:
    run_dir = Path(run["path"])
    st.subheader(run["label"])

    cols = st.columns(4)
    cols[0].metric("Status", str(run["status"]))
    cols[1].metric("Started", format_timestamp(run.get("start_ts")))
    cols[2].metric("Events", f"{len(run.get('events', [])):,}")
    cols[3].metric("Last Score", str(run.get("last_score") or "N/A"))

    params = read_json(run_dir / "params.json", {})
    st.markdown("**Hyperparameters**")
    render_flat_dict_table(params)

    events = read_events(run_dir / "events.jsonl")
    st.markdown("**Metrics**")
    render_metric_charts(events, key_prefix=f"detail_{run_dir.name}")

    st.markdown("**Artifacts**")
    render_artifacts(run_dir / "artifacts")


def render_run_compare(runs: list[dict[str, Any]]) -> None:
    labels = [run["label"] for run in runs]
    selected = st.multiselect("Runs", labels, default=labels[: min(3, len(labels))])
    selected_runs = [run for run in runs if run["label"] in selected]
    if not selected_runs:
        st.info("Select at least one run to compare.")
        return

    comparison_rows = [comparison_row(run) for run in selected_runs]
    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

    common_metrics = sorted(set.intersection(*(set(metric_fields(run["events"])) for run in selected_runs)))
    if not common_metrics:
        st.info("No common numeric metrics were found across the selected runs.")
        return

    metric = st.selectbox("Common metric", common_metrics)
    fig = go.Figure()
    for run in selected_runs:
        events_df = events_to_dataframe(run["events"])
        if events_df.empty or metric not in events_df.columns:
            continue
        x_col = infer_x_column(events_df)
        fig.add_trace(
            go.Scatter(
                x=events_df[x_col],
                y=events_df[metric],
                mode="lines+markers",
                name=run["label"],
            )
        )

    fig.update_layout(title=metric, xaxis_title="Step", yaxis_title=metric, height=460)
    st.plotly_chart(fig, use_container_width=True)


def render_metric_charts(events: list[dict[str, Any]], key_prefix: str) -> None:
    events_df = events_to_dataframe(events)
    if events_df.empty:
        st.info("No events have been logged yet.")
        return

    metrics = metric_fields(events)
    if not metrics:
        st.info("No numeric metrics were detected in events.jsonl.")
        return

    x_col = infer_x_column(events_df)
    grouped = group_metric_fields(metrics)
    for group_name, fields in grouped.items():
        fig = go.Figure()
        for field in fields:
            if field not in events_df.columns:
                continue
            fig.add_trace(
                go.Scatter(
                    x=events_df[x_col],
                    y=events_df[field],
                    mode="lines+markers",
                    name=field,
                )
            )
        fig.update_layout(title=group_name, xaxis_title=x_col, yaxis_title=group_name, height=360)
        st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_{group_name}")


def render_artifacts(artifacts_dir: Path) -> None:
    if not artifacts_dir.exists():
        st.info("No artifacts logged yet.")
        return

    artifact_paths = sorted(artifacts_dir.glob("*.json"))
    if not artifact_paths:
        st.info("No JSON artifacts found.")
        return

    for artifact_path in artifact_paths:
        artifact = read_json(artifact_path, None)
        name = artifact_path.stem
        st.markdown(f"**{name}**")
        try:
            if "feature_importance" in name:
                render_feature_importance(artifact, name)
            elif "confusion_matrix" in name:
                render_confusion_matrix(artifact, name)
            elif "predictions" in name:
                render_predictions(artifact, name)
            else:
                st.json(artifact)
        except Exception as exc:
            st.warning(f"{name} failed to render: {exc}")
            st.json(artifact)


def render_feature_importance(artifact: Any, title: str) -> None:
    df = feature_importance_dataframe(artifact)
    if df.empty:
        st.json(artifact)
        return

    df = df.sort_values("importance", ascending=True).tail(50)
    fig = go.Figure(go.Bar(x=df["importance"], y=df["feature"], orientation="h", marker_color="#2563eb"))
    fig.update_layout(title=title, xaxis_title="Importance", yaxis_title="", height=max(360, 22 * len(df)))
    st.plotly_chart(fig, use_container_width=True)


def render_confusion_matrix(artifact: Any, title: str) -> None:
    matrix, labels = confusion_matrix_values(artifact)
    if matrix is None:
        st.json(artifact)
        return

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            colorscale="Blues",
            colorbar={"title": "Count"},
            text=matrix,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual", height=460)
    st.plotly_chart(fig, use_container_width=True)


def render_predictions(artifact: Any, title: str) -> None:
    if not isinstance(artifact, dict) or "y_true" not in artifact or "y_pred" not in artifact:
        st.json(artifact)
        return

    y_true = pd.to_numeric(pd.Series(artifact["y_true"]), errors="coerce")
    y_pred = pd.to_numeric(pd.Series(artifact["y_pred"]), errors="coerce")
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    if df.empty:
        st.json(artifact)
        return

    df["residual"] = df["y_true"] - df["y_pred"]
    scatter = go.Figure()
    scatter.add_trace(go.Scattergl(x=df["y_true"], y=df["y_pred"], mode="markers", marker={"opacity": 0.55}))
    min_value = min(df["y_true"].min(), df["y_pred"].min())
    max_value = max(df["y_true"].max(), df["y_pred"].max())
    scatter.add_trace(go.Scatter(x=[min_value, max_value], y=[min_value, max_value], mode="lines", name="Ideal"))
    scatter.update_layout(title=f"{title}: Predicted vs Actual", xaxis_title="Actual", yaxis_title="Predicted", height=380)

    residual = go.Figure(go.Scattergl(x=df["y_pred"], y=df["residual"], mode="markers", marker={"opacity": 0.55}))
    residual.add_hline(y=0, line_dash="dash", line_color="#ef4444")
    residual.update_layout(title=f"{title}: Residuals", xaxis_title="Predicted", yaxis_title="Actual - Predicted", height=380)

    left, right = st.columns(2)
    left.plotly_chart(scatter, use_container_width=True)
    right.plotly_chart(residual, use_container_width=True)


def render_flat_dict_table(data: Any) -> None:
    if not isinstance(data, dict) or not data:
        st.info("No params.json found.")
        return

    rows = [{"param": key, "value": value} for key, value in flatten_dict(data).items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def run_summary_row(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": run["name"],
        "status": run["status"],
        "started": format_timestamp(run.get("start_ts")),
        "last_score": run.get("last_score") or "",
        "events": len(run.get("events", [])),
    }


def comparison_row(run: dict[str, Any]) -> dict[str, Any]:
    row = run_summary_row(run)
    params = flatten_dict(read_json(Path(run["path"]) / "params.json", {}))
    row.update({f"param.{key}": value for key, value in params.items()})
    row.update({f"metric.{key}": value for key, value in final_metrics(run["events"]).items()})
    return row


def read_events(path: Path) -> list[dict[str, Any]]:
    events = []
    if not path.exists():
        return events

    try:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    events.append(value)
    except OSError:
        return events
    return events


def read_json(path: Path, default: Any) -> Any:
    try:
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return default


def events_to_dataframe(events: list[dict[str, Any]]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame()
    df = pd.DataFrame(events)
    for column in df.columns:
        converted = pd.to_numeric(df[column], errors="coerce")
        if int(converted.notna().sum()) == int(df[column].notna().sum()):
            df[column] = converted
    df["_event_index"] = range(1, len(df) + 1)
    return df


def metric_fields(events: list[dict[str, Any]]) -> list[str]:
    df = events_to_dataframe(events)
    if df.empty:
        return []
    x_candidates = set(step_fields(df)) | {"ts", "time", "timestamp", "_event_index"}
    fields = []
    for column in df.columns:
        if column in x_candidates:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            fields.append(str(column))
    return fields


def final_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = metric_fields(events)
    for event in reversed(events):
        values = {}
        for metric in metrics:
            value = event.get(metric)
            if is_number(value):
                values[metric] = value
        if values:
            return values
    return {}


def infer_x_column(events_df: pd.DataFrame) -> str:
    candidates = step_fields(events_df)
    if candidates:
        return candidates[0]
    if "ts" in events_df.columns:
        return "ts"
    return "_event_index"


def step_fields(events_df: pd.DataFrame) -> list[str]:
    priority = ["step", "global_step", "iteration", "iter", "epoch", "batch", "round"]
    numeric_columns = [column for column in events_df.columns if pd.api.types.is_numeric_dtype(events_df[column])]
    lower_map = {str(column).lower(): str(column) for column in numeric_columns}
    ordered = [lower_map[name] for name in priority if name in lower_map]
    fuzzy = [
        str(column)
        for column in numeric_columns
        if str(column) not in ordered
        and any(token in str(column).lower() for token in ("step", "iter", "epoch", "batch", "round"))
    ]
    return ordered + fuzzy


def group_metric_fields(fields: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for field in fields:
        group = normalize_metric_name(field)
        groups.setdefault(group, []).append(field)
    return groups


def normalize_metric_name(name: str) -> str:
    value = name.lower()
    for prefix in ("train_", "training_", "valid_", "validation_", "val_", "test_"):
        if value.startswith(prefix):
            value = value[len(prefix):]
    for suffix in ("_train", "_training", "_valid", "_validation", "_val", "_test"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value or name


def infer_last_score(events: list[dict[str, Any]]) -> str | None:
    metrics = final_metrics(events)
    if not metrics:
        return None

    preferred_tokens = ("score", "metric", "acc", "accuracy", "f1", "auc", "r2", "loss", "rmse", "mae")
    for key, value in reversed(list(metrics.items())):
        if any(token in key.lower() for token in preferred_tokens):
            return f"{key}={format_number(value)}"
    key, value = next(reversed(metrics.items()))
    return f"{key}={format_number(value)}"


def infer_start_ts(run_dir: Path, events: list[dict[str, Any]]) -> float:
    if events and is_number(events[0].get("ts")):
        return float(events[0]["ts"])
    try:
        return run_dir.stat().st_ctime
    except OSError:
        return 0.0


def infer_run_name(run_dir: Path) -> str:
    parts = run_dir.name.split("_", 2)
    if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
        return parts[2]
    return run_dir.name


def flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(flatten_dict(value, full_key))
        else:
            flattened[full_key] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple)) else value
    return flattened


def feature_importance_dataframe(artifact: Any) -> pd.DataFrame:
    if isinstance(artifact, dict):
        if "feature_importance" in artifact:
            return feature_importance_dataframe(artifact["feature_importance"])
        if "features" in artifact and "importance" in artifact:
            return pd.DataFrame({"feature": artifact["features"], "importance": artifact["importance"]})
        if "feature" in artifact and "importance" in artifact:
            return pd.DataFrame([artifact])
        return pd.DataFrame(
            [{"feature": key, "importance": value} for key, value in artifact.items() if is_number(value)]
        )

    if isinstance(artifact, list):
        rows = []
        for item in artifact:
            if isinstance(item, dict):
                feature = item.get("feature") or item.get("name") or item.get("column")
                importance = item.get("importance") or item.get("value") or item.get("score")
                if feature is not None and is_number(importance):
                    rows.append({"feature": str(feature), "importance": float(importance)})
            elif isinstance(item, (list, tuple)) and len(item) >= 2 and is_number(item[1]):
                rows.append({"feature": str(item[0]), "importance": float(item[1])})
        return pd.DataFrame(rows)

    return pd.DataFrame(columns=["feature", "importance"])


def confusion_matrix_values(artifact: Any) -> tuple[Any, list[str]]:
    labels = None
    matrix = artifact
    if isinstance(artifact, dict):
        labels = artifact.get("labels") or artifact.get("classes")
        matrix = artifact.get("confusion_matrix") or artifact.get("matrix") or artifact.get("values")

    if matrix is None:
        return None, []

    array = np.asarray(matrix)
    if array.ndim != 2:
        return None, []
    label_values = [str(label) for label in labels] if labels else [str(index) for index in range(array.shape[0])]
    return array, label_values


def format_timestamp(value: Any) -> str:
    if not is_number(value) or float(value) <= 0:
        return "N/A"
    return pd.to_datetime(float(value), unit="s").strftime("%Y-%m-%d %H:%M:%S")


def format_number(value: Any) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    try:
        return f"{float(value):.5g}"
    except (TypeError, ValueError):
        return str(value)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value)


def main() -> None:
    st.sidebar.title("Hackathon Dashboard")
    page = st.sidebar.radio(
        "Page",
        ["Data Explorer", "Experiment Tracker"],
    )

    if page == "Data Explorer":
        render_data_explorer()
    else:
        render_experiment_tracker()


if __name__ == "__main__":
    main()
