"""Data loading and profiling helpers for arbitrary tabular datasets."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype, is_string_dtype


MAX_PROFILE_ROWS = 100_000
CSV_ENCODINGS = ("utf-8", "utf-8-sig", "cp949")
CSV_SEPARATORS = (None, ",", "\t", ";", "|")


def load_table(file: Any) -> pd.DataFrame:
    """Load a CSV or Excel file into a DataFrame.

    Excel files are read from the first sheet. The discovered sheet names are
    attached to ``df.attrs["sheet_names"]`` so callers still receive a
    DataFrame while retaining workbook metadata.
    """

    name = _get_file_name(file).lower()
    suffix = Path(name).suffix

    if suffix == ".csv":
        return _load_csv(file)
    if suffix in {".xlsx", ".xls"}:
        return _load_excel(file)

    raise ValueError("Unsupported file type. Please upload a CSV or Excel file.")


def classify_column(series: pd.Series) -> str:
    """Infer a semantic column type from a pandas Series."""

    try:
        non_null = series.dropna()
        if non_null.empty:
            return "constant"

        n_total = len(series)
        n_unique = int(non_null.nunique(dropna=True))
        unique_ratio = n_unique / max(len(non_null), 1)

        if n_unique <= 1:
            return "constant"

        if not is_numeric_dtype(non_null) and _datetime_success_ratio(non_null) >= 0.90:
            return "datetime"

        if unique_ratio >= 0.95 and _looks_like_id_dtype(non_null):
            return "id"

        if is_numeric_dtype(non_null):
            if is_integer_dtype(non_null) and n_unique <= 10:
                return "categorical"
            return "numeric"

        if n_unique <= 30 or (n_unique / max(n_total, 1)) <= 0.05:
            return "categorical"

        return "text"
    except Exception:
        return "text"


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Build a robust summary and per-column profile for a DataFrame."""

    n_rows = int(len(df))
    n_cols = int(len(df.columns))
    work_df = df.sample(n=MAX_PROFILE_ROWS, random_state=42) if n_rows > MAX_PROFILE_ROWS else df

    columns = []
    for column in df.columns:
        try:
            full_series = df[column]
            sample_series = work_df[column]
            col_type = classify_column(sample_series)
            non_null_sample = sample_series.dropna()

            columns.append(
                {
                    "name": str(column),
                    "type": col_type,
                    "dtype": str(full_series.dtype),
                    "n_unique": _safe_nunique(sample_series),
                    "missing_ratio": _safe_missing_ratio(full_series),
                    "sample_values": _sample_values(non_null_sample),
                }
            )
        except Exception as exc:
            columns.append(
                {
                    "name": str(column),
                    "type": "text",
                    "dtype": "unknown",
                    "n_unique": 0,
                    "missing_ratio": 0.0,
                    "sample_values": [],
                    "error": str(exc),
                }
            )

    return {
        "summary": {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "memory_mb": _safe_memory_mb(df),
            "duplicate_rows": _safe_duplicate_rows(df),
            "profiled_rows": int(len(work_df)),
            "sampled": n_rows > MAX_PROFILE_ROWS,
        },
        "columns": columns,
    }


def suggest_target_columns(profile: dict[str, Any]) -> list[str]:
    """Suggest plausible supervised-learning target columns."""

    candidates = []
    for column in profile.get("columns", []):
        col_type = column.get("type")
        n_unique = column.get("n_unique", 0)
        name = column.get("name")

        if not name:
            continue
        if col_type == "numeric":
            candidates.append(str(name))
        elif col_type == "categorical" and _to_int(n_unique) <= 20:
            candidates.append(str(name))

    return candidates


def _load_csv(file: Any) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in CSV_ENCODINGS:
        for sep in CSV_SEPARATORS:
            try:
                _rewind(file)
                read_kwargs = {"encoding": encoding}
                if sep is None:
                    read_kwargs.update({"sep": None, "engine": "python"})
                else:
                    read_kwargs["sep"] = sep
                return pd.read_csv(file, **read_kwargs)
            except Exception as exc:
                last_error = exc

    raise ValueError(f"Could not read CSV file: {last_error}")


def _load_excel(file: Any) -> pd.DataFrame:
    _rewind(file)
    excel_file = pd.ExcelFile(file)
    sheet_names = list(excel_file.sheet_names)
    if not sheet_names:
        raise ValueError("Excel workbook has no sheets.")

    df = pd.read_excel(excel_file, sheet_name=sheet_names[0])
    df.attrs["sheet_names"] = sheet_names
    df.attrs["active_sheet"] = sheet_names[0]
    return df


def _get_file_name(file: Any) -> str:
    if isinstance(file, (str, Path)):
        return str(file)
    return str(getattr(file, "name", ""))


def _rewind(file: Any) -> None:
    if hasattr(file, "seek"):
        file.seek(0)


def _looks_like_id_dtype(series: pd.Series) -> bool:
    return is_integer_dtype(series) or is_string_dtype(series) or series.dtype == object


def _datetime_success_ratio(series: pd.Series) -> float:
    if series.empty:
        return 0.0

    try:
        sample = series.astype("string").str.strip()
        sample = sample[sample.ne("")]
        if sample.empty:
            return 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce")
        return float(parsed.notna().mean())
    except Exception:
        return 0.0


def _safe_nunique(series: pd.Series) -> int:
    try:
        return int(series.dropna().nunique(dropna=True))
    except Exception:
        return 0


def _safe_missing_ratio(series: pd.Series) -> float:
    try:
        if len(series) == 0:
            return 0.0
        return float(series.isna().mean())
    except Exception:
        return 0.0


def _sample_values(series: pd.Series, limit: int = 5) -> list[Any]:
    values: list[Any] = []
    try:
        for value in series.drop_duplicates().head(limit).tolist():
            values.append(_json_safe_value(value))
    except Exception:
        return []
    return values


def _json_safe_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return value


def _safe_memory_mb(df: pd.DataFrame) -> float:
    try:
        return round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4)
    except Exception:
        return 0.0


def _safe_duplicate_rows(df: pd.DataFrame) -> int:
    try:
        return int(df.duplicated().sum())
    except Exception:
        return 0


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0
