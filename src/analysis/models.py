"""Exploratory statistical models for the camera detections.

Three pieces, each written so it degrades to an empty table (plus a reason)
when the data cannot support it:

* ``count_regression`` - negative binomial model of detections per
  camera/date/hour cell, with image count as exposure.
* ``cluster_validation`` / ``cluster_profiles`` - silhouette and resampling
  stability for the K-means camera clusters, and a profile of each cluster.
* ``spatial_autocorrelation`` / ``local_hotspots`` - permutation-based
  Moran's I on camera locations.

With a short collection window the number of distinct dates, not images,
limits what these models can say; every output records how many dates it used.
"""
import warnings

import numpy as np
import pandas as pd

LAST_FULL_HOUR = 20  # the 21:00 hour is sparsely sampled, as in the matched comparisons
MORNING_HOURS = range(6, 11)   # 06:00-10:59
EVENING_HOURS = range(15, 21)  # 15:00-20:59

EFFECT_COLUMNS = [
    "model", "term", "description", "rate_ratio", "pct_change", "ci95_low", "ci95_high",
    "p_value", "lodo_rate_ratio_min", "lodo_rate_ratio_max", "cells", "cameras", "dates",
    "nb_alpha", "pearson_dispersion", "poisson_pearson_dispersion",
]
LODO_COLUMNS = ["model", "dropped_date", "term", "rate_ratio"]

RAIN_SPECS = {
    "any_rain": (0.0, "Hourly precipitation > 0 mm"),
    "heavy_rain": (1.0, "Hourly precipitation >= 1 mm"),
}


# --------------------------------------------------------------------------
# Count regression
# --------------------------------------------------------------------------

def camera_hour_cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate images to one row per camera, date, and hour.

    ``detections`` is the summed vehicle count and ``images`` the number of
    images in the cell (the exposure). Weather is hourly, so precipitation is
    constant within a cell; the maximum is used defensively.
    """
    rows = frame.loc[frame["hour"] <= LAST_FULL_HOUR].copy()
    rows["date"] = rows["timestamp"].dt.strftime("%Y-%m-%d")
    aggregations = {
        "detections": ("vehicle_count", "sum"),
        "images": ("vehicle_count", "size"),
        "weekend": ("is_weekend", "first"),
        "holiday": ("is_holiday", "first"),
    }
    if "precipitation_mm" in rows:
        aggregations["precipitation_mm"] = ("precipitation_mm", "max")
    cells = rows.groupby(["camera_id", "date", "hour"], as_index=False).agg(**aggregations)
    cells["camera_id"] = cells["camera_id"].astype(str)
    cells["weekend"] = cells["weekend"].fillna(False).astype(int)
    cells["holiday"] = cells["holiday"].fillna(False).astype(int)
    cells["detections"] = cells["detections"].round().astype(int)
    return cells


def count_regression(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """Negative binomial regression of detections with a log(images) offset.

    log E[detections] = log(images) + camera + hour + rain + weekend [+ holiday]

    Confidence intervals are cluster-robust by camera. Because the sample may
    cover only a few dates, every model is refit leaving out one date at a time
    and the range of rate ratios is reported alongside the interval.

    Returns (effects, leave_one_date_out, skip_reason).
    """
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError as exc:
        raise RuntimeError("statsmodels is required for the count regression; install requirements.") from exc

    empty = pd.DataFrame(columns=EFFECT_COLUMNS), pd.DataFrame(columns=LODO_COLUMNS)
    cells = camera_hour_cells(frame)
    if cells.empty:
        return (*empty, "no camera/hour cells at or before 20:00")
    if cells["camera_id"].nunique() < 2 or cells["date"].nunique() < 2:
        return (*empty, "needs at least two cameras and two dates")

    specs = {}
    if "precipitation_mm" in cells:
        weather = cells.dropna(subset=["precipitation_mm"])
        for name, (threshold, description) in RAIN_SPECS.items():
            spec_cells = weather.assign(rain=weather["precipitation_mm"].gt(threshold).astype(int))
            specs[name] = (spec_cells, description)
    else:
        specs["no_weather"] = (cells, "No precipitation data")

    effect_rows, lodo_rows, reasons = [], [], []
    for model_name, (data, rain_description) in specs.items():
        terms = [t for t in ("rain", "weekend", "holiday") if t in data and data[t].nunique() > 1]
        if not terms:
            reasons.append(f"{model_name}: no varying rain/weekend/holiday indicator")
            continue
        formula = "detections ~ C(camera_id) + C(hour) + " + " + ".join(terms)
        offset = np.log(data["images"].to_numpy(dtype=float))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                nb = smf.negativebinomial(formula, data, offset=offset).fit(
                    method="newton", maxiter=200, disp=0
                )
            if not nb.mle_retvals.get("converged", False):
                raise ValueError("negative binomial fit did not converge")
            alpha = float(nb.params["alpha"])
            glm = _fit_nb_glm(smf, sm, formula, data, alpha, cluster=True)
            poisson = smf.glm(formula, data, offset=offset, family=sm.families.Poisson()).fit()
        except (ValueError, np.linalg.LinAlgError) as exc:
            reasons.append(f"{model_name}: {exc}")
            continue

        lodo = _leave_one_date_out(smf, sm, data, terms, alpha)
        for row in lodo:
            lodo_rows.append({"model": model_name, **row})
        lodo_frame = pd.DataFrame(lodo, columns=["dropped_date", "term", "rate_ratio"])
        conf = glm.conf_int()
        for term in terms:
            ratio = float(np.exp(glm.params[term]))
            term_lodo = lodo_frame.loc[lodo_frame["term"] == term, "rate_ratio"]
            effect_rows.append(
                {
                    "model": model_name,
                    "term": term,
                    "description": rain_description if term == "rain" else _TERM_DESCRIPTIONS[term],
                    "rate_ratio": ratio,
                    "pct_change": (ratio - 1) * 100,
                    "ci95_low": float(np.exp(conf.loc[term, 0])),
                    "ci95_high": float(np.exp(conf.loc[term, 1])),
                    "p_value": float(glm.pvalues[term]),
                    "lodo_rate_ratio_min": float(term_lodo.min()) if not term_lodo.empty else np.nan,
                    "lodo_rate_ratio_max": float(term_lodo.max()) if not term_lodo.empty else np.nan,
                    "cells": int(len(data)),
                    "cameras": int(data["camera_id"].nunique()),
                    "dates": int(data["date"].nunique()),
                    "nb_alpha": alpha,
                    "pearson_dispersion": float(glm.pearson_chi2 / glm.df_resid),
                    "poisson_pearson_dispersion": float(poisson.pearson_chi2 / poisson.df_resid),
                }
            )
    effects = pd.DataFrame(effect_rows, columns=EFFECT_COLUMNS)
    reason = "; ".join(reasons) if effects.empty and reasons else None
    return effects, pd.DataFrame(lodo_rows, columns=LODO_COLUMNS), reason


_TERM_DESCRIPTIONS = {
    "weekend": "Saturday or Sunday vs. weekday",
    "holiday": "Public holiday vs. other days",
}


def _fit_nb_glm(smf, sm, formula, data, alpha, cluster):
    offset = np.log(data["images"].to_numpy(dtype=float))
    model = smf.glm(formula, data, offset=offset, family=sm.families.NegativeBinomial(alpha=alpha))
    if cluster:
        groups = pd.factorize(data["camera_id"])[0]
        return model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    return model.fit()


def _leave_one_date_out(smf, sm, data, terms, alpha):
    """Refit the model once per date, with that date removed (alpha held fixed)."""
    rows = []
    for date in sorted(data["date"].unique()):
        subset = data.loc[data["date"] != date]
        kept = [t for t in terms if subset[t].nunique() > 1]
        if not kept or subset["camera_id"].nunique() < 2:
            continue
        formula = "detections ~ C(camera_id) + C(hour) + " + " + ".join(kept)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = _fit_nb_glm(smf, sm, formula, subset, alpha, cluster=False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        for term in kept:
            rows.append({"dropped_date": date, "term": term, "rate_ratio": float(np.exp(fit.params[term]))})
    return rows


# --------------------------------------------------------------------------
# Camera clusters
# --------------------------------------------------------------------------

def hourly_profiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Camera x hour (0-23) matrix of mean detections, gaps filled with the hour mean."""
    hourly = frame.groupby(["camera_id", "hour"])["vehicle_count"].mean()
    return _fill_profiles(hourly.unstack("hour"))


def _fill_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    profiles = profiles.reindex(columns=range(24))
    profiles = profiles.apply(lambda col: col.fillna(col.mean()), axis=0)
    return profiles.fillna(0)


def shape_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """Each camera's 06:00-20:59 profile divided by its own mean.

    This removes the overall traffic level so clustering groups cameras by
    the timing of their traffic only. Unsampled hours are excluded: they hold
    filled network means, which after division would encode the level again.
    """
    daytime = profiles[[h for h in range(6, LAST_FULL_HOUR + 1) if h in profiles.columns]]
    level = daytime.mean(axis=1).replace(0, np.nan)
    return daytime.div(level, axis=0).fillna(1.0)


def _features(profiles, transform, standardize):
    from sklearn.preprocessing import StandardScaler

    features = transform(profiles) if transform else profiles
    return StandardScaler().fit_transform(features) if standardize else features.to_numpy(float)


def fit_clusters(
    profiles: pd.DataFrame, k: int, seed: int = 42, transform=None, standardize: bool = True
) -> np.ndarray:
    from sklearn.cluster import KMeans

    features = _features(profiles, transform, standardize)
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(features)


def cluster_validation(
    frame: pd.DataFrame,
    profiles: pd.DataFrame,
    chosen_k: int | None,
    k_values=range(2, 9),
    resamples: int = 50,
    seed: int = 42,
    transform=None,
    standardize: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Silhouette and resampling stability of K-means across cluster counts.

    Two resampling schemes are compared with the full-data clustering using the
    adjusted Rand index (1 = identical grouping, ~0 = chance):

    * date bootstrap - resample whole dates with replacement and rebuild each
      camera's hourly profile, so day-to-day variation is reflected;
    * camera subsample - recluster a random 80% of cameras.

    ``transform`` (e.g. ``shape_profiles``) is applied to the full and to every
    resampled profile matrix; ``chosen_k=None`` picks the best-silhouette k.

    Returns (validation table by k, per-camera silhouette/stability for chosen_k).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    columns = [
        "k", "silhouette", "inertia", "date_bootstrap_ari_mean", "date_bootstrap_ari_p05",
        "camera_subsample_ari_mean", "camera_subsample_ari_p05", "resamples", "dates", "chosen",
    ]
    camera_columns = ["camera_id", "silhouette", "date_bootstrap_stability"]
    n = len(profiles)
    k_values = [k for k in k_values if 2 <= k <= n - 1]
    if not k_values:
        return pd.DataFrame(columns=columns), pd.DataFrame(columns=camera_columns)

    scaled = _features(profiles, transform, standardize)
    if chosen_k is None:  # pick the cluster count with the best silhouette
        chosen_k = max(
            k_values,
            key=lambda k: np.nan_to_num(
                _silhouette(scaled, KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(scaled)),
                nan=-np.inf,
            ),
        )
    sums, counts, dates = _date_profile_parts(frame, profiles.index)
    rng = np.random.default_rng(seed)
    date_draws = [rng.integers(0, len(dates), len(dates)) for _ in range(resamples)] if len(dates) >= 2 else []
    subsample_size = max(int(round(0.8 * n)), 3)
    camera_draws = [np.sort(rng.choice(n, subsample_size, replace=False)) for _ in range(resamples)]

    rows, camera_table = [], pd.DataFrame(columns=camera_columns)
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(scaled)
        labels = model.labels_
        reference_same = labels[:, None] == labels[None, :]
        date_ari, agreement = [], []
        for draw in date_draws:
            weights = np.bincount(draw, minlength=len(dates))
            boot = _weighted_profiles(sums, counts, weights, profiles.index)
            if len(boot) <= k:
                continue
            boot_labels = fit_clusters(boot, k, seed, transform, standardize)
            positions = profiles.index.get_indexer(boot.index)
            date_ari.append(adjusted_rand_score(labels[positions], boot_labels))
            if k == chosen_k:
                same = boot_labels[:, None] == boot_labels[None, :]
                match = (same == reference_same[np.ix_(positions, positions)]).astype(float)
                np.fill_diagonal(match, np.nan)
                agreement.append(pd.Series(np.nanmean(match, axis=1), index=boot.index))
        subsample_ari = []
        if subsample_size > k:
            for draw in camera_draws:
                sub_labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(scaled[draw])
                subsample_ari.append(adjusted_rand_score(labels[draw], sub_labels))
        rows.append(
            {
                "k": k,
                "silhouette": _silhouette(scaled, labels),
                "inertia": float(model.inertia_),
                "date_bootstrap_ari_mean": _mean(date_ari),
                "date_bootstrap_ari_p05": _quantile(date_ari, 0.05),
                "camera_subsample_ari_mean": _mean(subsample_ari),
                "camera_subsample_ari_p05": _quantile(subsample_ari, 0.05),
                "resamples": resamples,
                "dates": len(dates),
                "chosen": k == chosen_k,
            }
        )
        if k == chosen_k:
            stability = (
                pd.concat(agreement, axis=1).mean(axis=1).reindex(profiles.index)
                if agreement else pd.Series(np.nan, index=profiles.index)
            )
            camera_table = pd.DataFrame(
                {
                    "camera_id": profiles.index,
                    "silhouette": _silhouette(scaled, labels, per_sample=True),
                    "date_bootstrap_stability": stability.to_numpy(),
                }
            )
    return pd.DataFrame(rows, columns=columns), camera_table


def _silhouette(features, labels, per_sample=False):
    """Silhouette, or NaN when K-means collapsed to one group (e.g. identical profiles)."""
    from sklearn.metrics import silhouette_samples, silhouette_score

    if not 2 <= len(np.unique(labels)) <= len(labels) - 1:
        return np.full(len(labels), np.nan) if per_sample else np.nan
    return silhouette_samples(features, labels) if per_sample else float(silhouette_score(features, labels))


def _date_profile_parts(frame, cameras):
    """Per-date camera x hour sums and counts, for fast date-bootstrap profiles."""
    rows = frame.assign(date=frame["timestamp"].dt.strftime("%Y-%m-%d"))
    grouped = rows.groupby(["date", "camera_id", "hour"])["vehicle_count"].agg(["sum", "size"])
    dates = sorted(rows["date"].unique())
    full_index = pd.MultiIndex.from_product([dates, cameras, range(24)], names=["date", "camera_id", "hour"])
    grouped = grouped.reindex(full_index, fill_value=0)
    shape = (len(dates), len(cameras), 24)
    return grouped["sum"].to_numpy(float).reshape(shape), grouped["size"].to_numpy(float).reshape(shape), dates


def _weighted_profiles(sums, counts, weights, cameras):
    total = np.tensordot(weights, sums, axes=1)
    images = np.tensordot(weights, counts, axes=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(images > 0, total / images, np.nan)
    profiles = pd.DataFrame(means, index=cameras, columns=range(24))
    profiles = profiles.loc[images.sum(axis=1) > 0]
    return _fill_profiles(profiles)


def _mean(values):
    return float(np.mean(values)) if values else np.nan


def _quantile(values, q):
    return float(np.quantile(values, q)) if values else np.nan


def cluster_profiles(frame: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    """Describe each cluster by size, level, peak hours, weekend drop, and examples."""
    columns = [
        "cluster", "cameras", "mean_vehicle_count", "peak_hour", "peak_mean_vehicle_count",
        "am_peak_hour", "pm_peak_hour", "weekend_to_workday_ratio", "evening_to_afternoon_ratio",
        "mean_silhouette",
        "mean_date_bootstrap_stability", "example_locations",
    ]
    if clusters.empty:
        return pd.DataFrame(columns=columns)
    rows = frame.merge(clusters[["camera_id", "cluster"]], on="camera_id", how="inner")
    rows = rows.loc[rows["hour"] <= LAST_FULL_HOUR]
    location_column = next((c for c in ("location_en", "location") if c in rows), None)
    output = []
    for cluster, data in rows.groupby("cluster"):
        # Average camera-level means so heavily sampled cameras do not dominate.
        camera_hour = data.groupby(["camera_id", "hour"])["vehicle_count"].mean()
        profile = camera_hour.groupby(level="hour").mean()
        am = profile.loc[profile.index.isin(MORNING_HOURS)]
        pm = profile.loc[profile.index.isin(EVENING_HOURS)]
        by_camera = camera_hour.unstack("hour")
        late = by_camera[[h for h in (19, 20) if h in by_camera]].mean(axis=1)
        afternoon = by_camera[[h for h in (15, 16, 17) if h in by_camera]].mean(axis=1)
        evening_ratio = float((late / afternoon.replace(0, np.nan)).mean())
        camera_day = data.groupby(["camera_id", "is_weekend"])["vehicle_count"].mean().unstack()
        ratio = (
            float((camera_day[True] / camera_day[False]).mean())
            if {True, False}.issubset(camera_day.columns) else np.nan
        )
        members = clusters.loc[clusters["cluster"] == cluster]
        examples = ""
        if location_column:
            names = data.groupby("camera_id")[location_column].first().dropna().astype(str)
            examples = "; ".join(names.head(3).str.strip())
        output.append(
            {
                "cluster": cluster,
                "cameras": int(members["camera_id"].nunique()),
                "mean_vehicle_count": float(camera_hour.groupby(level="camera_id").mean().mean()),
                "peak_hour": int(profile.idxmax()),
                "peak_mean_vehicle_count": float(profile.max()),
                "am_peak_hour": int(am.idxmax()) if not am.empty else np.nan,
                "pm_peak_hour": int(pm.idxmax()) if not pm.empty else np.nan,
                "weekend_to_workday_ratio": ratio,
                "evening_to_afternoon_ratio": evening_ratio,
                "mean_silhouette": float(members["silhouette"].mean()) if "silhouette" in members else np.nan,
                "mean_date_bootstrap_stability": (
                    float(members["date_bootstrap_stability"].mean())
                    if "date_bootstrap_stability" in members else np.nan
                ),
                "example_locations": examples,
            }
        )
    return pd.DataFrame(output, columns=columns)


# --------------------------------------------------------------------------
# Spatial autocorrelation
# --------------------------------------------------------------------------

def knn_weights(latitude, longitude, k: int) -> np.ndarray:
    """Row-standardized k-nearest-neighbour weights from great-circle distance."""
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
    distance = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    np.fill_diagonal(distance, np.inf)
    nearest = np.argsort(distance, axis=1)[:, :k]
    weights = np.zeros_like(distance)
    np.put_along_axis(weights, nearest, 1.0 / k, axis=1)
    return weights


def camera_level_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per camera with location, mean detections, and Traffy features."""
    traffy = [c for c in frame.columns if c.startswith("traffy_")]
    if not {"latitude", "longitude"}.issubset(frame.columns):
        return pd.DataFrame()
    return (
        frame.groupby("camera_id")
        .agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            mean_vehicle_count=("vehicle_count", "mean"),
            **{c: (c, "first") for c in traffy},
        )
        .dropna(subset=["latitude", "longitude"])
        .reset_index()
    )


def spatial_variables(cameras: pd.DataFrame) -> list[str]:
    preferred = ["mean_vehicle_count"]
    preferred += [c for c in cameras.columns if c.startswith("traffy_total_")]
    preferred += [c for c in cameras.columns if c.startswith("traffy_traffic_")]
    return [c for c in preferred if c in cameras and cameras[c].notna().all() and cameras[c].nunique() > 1]


def spatial_autocorrelation(
    cameras: pd.DataFrame, k: int = 5, permutations: int = 999, seed: int = 42
) -> pd.DataFrame:
    """Global Moran's I with a one-sided permutation p-value for clustering."""
    columns = ["variable", "morans_i", "expected_i", "p_value", "permutations", "neighbors", "cameras"]
    n = len(cameras)
    if n <= k + 1:
        return pd.DataFrame(columns=columns)
    weights = knn_weights(cameras["latitude"], cameras["longitude"], k)
    rng = np.random.default_rng(seed)
    rows = []
    for variable in spatial_variables(cameras):
        z = _standardize(cameras[variable])
        observed = _morans_i(z, weights)
        shuffled = np.array([_morans_i(rng.permutation(z), weights) for _ in range(permutations)])
        rows.append(
            {
                "variable": variable,
                "morans_i": observed,
                "expected_i": -1 / (n - 1),
                "p_value": (np.sum(shuffled >= observed) + 1) / (permutations + 1),
                "permutations": permutations,
                "neighbors": k,
                "cameras": n,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def local_hotspots(
    cameras: pd.DataFrame, k: int = 5, permutations: int = 999, seed: int = 42, alpha: float = 0.05
) -> pd.DataFrame:
    """Local Moran's I per camera with conditional-permutation p-values.

    Quadrants: HH = high value among high neighbours (hotspot), LL = cold spot,
    HL/LH = spatial outliers. ``q_value`` applies Benjamini-Hochberg across
    cameras for each variable; with ~100 cameras several p < 0.05 are expected
    by chance alone.
    """
    if len(cameras) <= k + 1:
        return pd.DataFrame()
    from scipy.stats import false_discovery_control

    weights = knn_weights(cameras["latitude"], cameras["longitude"], k)
    rng = np.random.default_rng(seed)
    n = len(cameras)
    output = cameras[["camera_id", "latitude", "longitude"]].copy()
    for variable in spatial_variables(cameras):
        z = _standardize(cameras[variable])
        lag = weights @ z
        local_i = z * lag
        p_values = np.empty(n)
        for i in range(n):
            # Conditional permutation: hold camera i fixed, draw k neighbours from the rest.
            others = np.delete(z, i)
            picks = rng.random((permutations, n - 1)).argpartition(k, axis=1)[:, :k]
            simulated = z[i] * others[picks].mean(axis=1)
            extreme = min(np.sum(simulated >= local_i[i]), np.sum(simulated <= local_i[i]))
            p_values[i] = (extreme + 1) / (permutations + 1)
        quadrant = np.select(
            [(z > 0) & (lag > 0), (z < 0) & (lag < 0), (z > 0) & (lag < 0)], ["HH", "LL", "HL"], "LH"
        )
        output[variable] = cameras[variable].to_numpy()
        output[f"{variable}_local_i"] = local_i
        output[f"{variable}_p_value"] = p_values
        output[f"{variable}_q_value"] = false_discovery_control(p_values)
        output[f"{variable}_cluster"] = np.where(p_values < alpha, quadrant, "not significant")
    return output


def _standardize(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    std = array.std()
    return (array - array.mean()) / std if std > 0 else np.zeros_like(array)


def _morans_i(z: np.ndarray, weights: np.ndarray) -> float:
    # Row-standardized weights: S0 == n, so I = z'Wz / z'z.
    return float(z @ weights @ z / (z @ z))
