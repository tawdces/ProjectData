"""Descriptive insights beyond the matched comparisons and models.

* ``weekend_by_period`` - where in the day the weekend drop happens.
* ``vehicle_mix_by_hour`` / ``evening_vehicle_mix`` - how the detected
  class mix shifts through the day, and after dark.
* ``camera_rankings`` / ``rank_stability`` - which cameras are busiest, and
  whether that ordering holds from day to day.

Every summary averages within cameras first so heavily sampled cameras do
not dominate, and drops the sparsely sampled 21:00 hour.
"""
import itertools

import numpy as np
import pandas as pd

LAST_FULL_HOUR = 20
CLASSES = ["car", "motorcycle", "bus", "truck"]
PERIODS = {
    "morning": range(6, 9),    # 06:00-08:59
    "late_morning": range(9, 10),
    "midday": range(10, 15),   # 10:00-14:59
    "evening": range(15, 19),  # 15:00-18:59
    "night": range(19, 21),    # 19:00-20:59
}
EVENING_START = 19


def _sampled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["hour"] <= LAST_FULL_HOUR]


def weekend_by_period(frame: pd.DataFrame, bootstrap_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Weekend vs. workday mean detections per period, matched within camera and hour.

    Each camera contributes its mean over the period's hours for each day type;
    the percentage change compares the camera-averaged means, and the interval
    resamples cameras.
    """
    columns = [
        "period", "hours", "workday_mean", "weekend_mean", "pct_change", "ci95_low", "ci95_high", "cameras",
    ]
    rows = _sampled(frame)
    cell = rows.groupby(["camera_id", "hour", "is_weekend"])["vehicle_count"].mean().unstack()
    if not {True, False}.issubset(cell.columns):
        return pd.DataFrame(columns=columns)
    cell = cell.dropna(subset=[True, False])
    rng = np.random.default_rng(seed)
    output = []
    for period, hours in PERIODS.items():
        subset = cell.loc[cell.index.get_level_values("hour").isin(hours)]
        if subset.empty:
            continue
        per_camera = subset.groupby(level="camera_id").mean()
        workday, weekend = per_camera[False].to_numpy(), per_camera[True].to_numpy()
        draws = rng.integers(0, len(per_camera), size=(bootstrap_samples, len(per_camera)))
        boot = (weekend[draws].mean(axis=1) / workday[draws].mean(axis=1) - 1) * 100
        low, high = np.quantile(boot, [0.025, 0.975])
        output.append(
            {
                "period": period,
                "hours": f"{hours.start:02d}:00-{hours.stop - 1:02d}:59",
                "workday_mean": float(workday.mean()),
                "weekend_mean": float(weekend.mean()),
                "pct_change": float((weekend.mean() / workday.mean() - 1) * 100),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "cameras": int(len(per_camera)),
            }
        )
    return pd.DataFrame(output, columns=columns)


def _class_shares(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    classes = [c for c in CLASSES if c in rows]
    totals = rows.groupby(["camera_id", *keys])[classes].sum()
    denominator = totals.sum(axis=1).replace(0, np.nan)
    return totals.div(denominator, axis=0) * 100


def vehicle_mix_by_hour(frame: pd.DataFrame) -> pd.DataFrame:
    """Camera-averaged share (%) of each detected class by hour."""
    classes = [c for c in CLASSES if c in frame]
    if not classes:
        return pd.DataFrame(columns=["hour"])
    shares = _class_shares(_sampled(frame), ["hour"])
    return shares.groupby(level="hour").mean().reset_index()


def evening_vehicle_mix(frame: pd.DataFrame) -> pd.DataFrame:
    """Class shares before 19:00 vs. 19:00-20:59, and how many cameras show a drop."""
    columns = ["vehicle_class", "day_share_pct", "evening_share_pct", "change_pp", "cameras_lower_in_evening", "cameras"]
    classes = [c for c in CLASSES if c in frame]
    if not classes:
        return pd.DataFrame(columns=columns)
    rows = _sampled(frame).assign(evening=lambda d: d["hour"] >= EVENING_START)
    shares = _class_shares(rows, ["evening"]).unstack("evening")
    output = []
    for name in classes:
        if (name, True) not in shares or (name, False) not in shares:
            continue
        paired = shares[[(name, False), (name, True)]].dropna()
        day, evening = paired[(name, False)], paired[(name, True)]
        output.append(
            {
                "vehicle_class": name,
                "day_share_pct": float(day.mean()),
                "evening_share_pct": float(evening.mean()),
                "change_pp": float(evening.mean() - day.mean()),
                "cameras_lower_in_evening": int((evening < day).sum()),
                "cameras": int(len(paired)),
            }
        )
    return pd.DataFrame(output, columns=columns)


def camera_rankings(frame: pd.DataFrame) -> pd.DataFrame:
    """All cameras ranked by mean detections, with the share of moderate/high frames."""
    rows = _sampled(frame)
    aggregations = {"mean_vehicle_count": ("vehicle_count", "mean"), "images": ("vehicle_count", "size")}
    if "congestion_level" in rows:
        aggregations["busy_share_pct"] = ("congestion_level", lambda s: float((s != "low").mean() * 100))
    for column in ("location_en", "location"):
        if column in rows:
            aggregations["location"] = (column, "first")
            break
    table = rows.groupby("camera_id").agg(**aggregations).sort_values("mean_vehicle_count", ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))
    if "location" in table:
        table["location"] = table["location"].astype(str).str.split().str.join(" ")
    return table.reset_index()


def rank_stability(frame: pd.DataFrame) -> dict:
    """Spearman correlation of camera mean detections between every pair of dates."""
    rows = _sampled(frame).assign(date=lambda d: d["timestamp"].dt.strftime("%Y-%m-%d"))
    by_date = rows.groupby(["date", "camera_id"])["vehicle_count"].mean().unstack("date")
    ranks = by_date.rank()
    pairs = [
        ranks[a].corr(ranks[b])
        for a, b in itertools.combinations(ranks.columns, 2)
        if ranks[[a, b]].dropna().shape[0] >= 3
    ]
    if not pairs:
        return {"mean_spearman": np.nan, "min_spearman": np.nan, "date_pairs": 0, "cameras": int(len(by_date))}
    return {
        "mean_spearman": float(np.mean(pairs)),
        "min_spearman": float(np.min(pairs)),
        "date_pairs": len(pairs),
        "cameras": int(len(by_date)),
    }
