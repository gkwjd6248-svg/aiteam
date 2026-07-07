from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


N_ROWS = 800
RANDOM_SEED = 42


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    demo_dir = Path(__file__).resolve().parent
    output_path = demo_dir / "sample_dataset.csv"

    dates = pd.date_range("2025-01-01", periods=N_ROWS, freq="D")
    region = rng.choice(["North", "South", "East", "West"], size=N_ROWS, p=[0.28, 0.24, 0.26, 0.22])
    segment = rng.choice(["SMB", "Midmarket", "Enterprise"], size=N_ROWS, p=[0.45, 0.35, 0.20])
    channel = rng.choice(["Search", "Social", "Partner", "Direct"], size=N_ROWS)

    marketing_spend = rng.gamma(shape=6.0, scale=180.0, size=N_ROWS)
    active_users = rng.normal(loc=1100, scale=240, size=N_ROWS).clip(120)
    support_tickets = rng.poisson(lam=18, size=N_ROWS)
    discount_rate = rng.beta(a=2.0, b=8.0, size=N_ROWS)
    seasonality = np.sin(np.linspace(0, 8 * np.pi, N_ROWS))

    region_effect = pd.Series(region).map({"North": 120, "South": -40, "East": 70, "West": 15}).to_numpy()
    segment_effect = pd.Series(segment).map({"SMB": -80, "Midmarket": 40, "Enterprise": 180}).to_numpy()
    noise = rng.normal(0, 140, size=N_ROWS)

    revenue = (
        950
        + 0.82 * marketing_spend
        + 1.45 * active_users
        - 19.0 * support_tickets
        - 520 * discount_rate
        + 95 * seasonality
        + region_effect
        + segment_effect
        + noise
    )

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{idx:05d}" for idx in range(1, N_ROWS + 1)],
            "date": dates,
            "region": region,
            "segment": segment,
            "channel": channel,
            "marketing_spend": marketing_spend.round(2),
            "active_users": active_users.round(0).astype(int),
            "support_tickets": support_tickets,
            "discount_rate": discount_rate.round(4),
            "revenue_target": revenue.round(2),
        }
    )

    for column, ratio in {
        "region": 0.04,
        "marketing_spend": 0.06,
        "active_users": 0.03,
        "discount_rate": 0.05,
    }.items():
        mask = rng.random(N_ROWS) < ratio
        df.loc[mask, column] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Wrote {len(df):,} rows to {output_path}")


if __name__ == "__main__":
    main()
