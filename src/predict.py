import os
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
import time

# Cache for monitor profiles and models to avoid querying ClickHouse/MLflow too frequently
# Structure: { (team_id, monitor_id): (profile_map, global_stats, cached_time) }
_profile_cache = {}
# Structure: { (team_id, monitor_id): (model, cached_time) }
_model_cache = {}
CACHE_TTL = 300  # Cache profiles and models for 5 minutes

# Tunable anomaly classification parameters (configurable via environment variables)
ANOMALY_CONTAMINATION = float(os.getenv("ANOMALY_CONTAMINATION", "0.005"))
ANOMALY_SIGMA_MULTIPLIER = float(os.getenv("ANOMALY_SIGMA_MULTIPLIER", "3.5"))
ANOMALY_MIN_RATIO = float(os.getenv("ANOMALY_MIN_RATIO", "1.75"))
ANOMALY_MIN_DELTA_MS = float(os.getenv("ANOMALY_MIN_DELTA_MS", "150.0"))
ANOMALY_MIN_RESPONSE_MS = float(os.getenv("ANOMALY_MIN_RESPONSE_MS", "250.0"))
ANOMALY_EXTREME_UPPER_MULTIPLIER = float(os.getenv("ANOMALY_EXTREME_UPPER_MULTIPLIER", "1.5"))
ANOMALY_EXTREME_BASELINE_MULTIPLIER = float(os.getenv("ANOMALY_EXTREME_BASELINE_MULTIPLIER", "3.0"))
MIN_BUCKET_SAMPLES = int(os.getenv("ANOMALY_MIN_BUCKET_SAMPLES", "10"))

def _model_registry_name(monitor_id: int, team_id: Optional[int] = None) -> str:
    if team_id is not None:
        return f"forecaster_team_{team_id}_monitor_{monitor_id}"
    return f"forecaster_monitor_{monitor_id}"

def _robust_std(values) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    return float(1.4826 * mad)

def get_monitor_profile(monitor_id: int, team_id: Optional[int] = None):
    now = time.time()
    cache_key = (team_id, monitor_id)
    if cache_key in _profile_cache:
        profile_map, global_stats, cached_time = _profile_cache[cache_key]
        if now - cached_time < CACHE_TTL:
            return profile_map, global_stats

    # Fetch fresh profile from ClickHouse
    try:
        from data import get_clickhouse_client, get_monitor_data
        client = get_clickhouse_client()
        df = get_monitor_data(client, monitor_id, team_id=team_id)
    except Exception as e:
        print(f"Failed to fetch historical data for stats profile of team {team_id} monitor {monitor_id}: {e}")
        df = pd.DataFrame()

    if not df.empty and len(df) >= 5:
        # Feature engineering: extract hour of day and day of week
        df['hour'] = df['created_at'].dt.hour
        df['day_of_week'] = df['created_at'].dt.dayofweek

        # Calculate robust profile grouped by day of week and hour of day
        profile_map = {}
        for (dow, hour), group in df.groupby(['day_of_week', 'hour']):
            vals = group['response_time'].dropna().to_numpy(dtype=float)
            if vals.size == 0:
                continue
            med = float(np.median(vals))
            std = _robust_std(vals)
            if pd.isna(std) or std == 0:
                std = 0.1 * med if med > 0 else 50.0
            profile_map[(int(dow), int(hour))] = {
                'mean': med,
                'std': std,
                'p95': float(np.percentile(vals, 95)),
                'p99': float(np.percentile(vals, 99)),
                'count': int(vals.size),
            }

        all_vals = df['response_time'].dropna().to_numpy(dtype=float)
        global_mean = float(np.median(all_vals))
        global_std = _robust_std(all_vals)
        if pd.isna(global_std) or global_std == 0:
            global_std = 0.1 * global_mean if global_mean > 0 else 50.0
        global_stats = {
            'mean': global_mean,
            'std': global_std,
            'p95': float(np.percentile(all_vals, 95)),
            'p99': float(np.percentile(all_vals, 99)),
            'count': int(all_vals.size),
        }
    elif not df.empty:
        profile_map = {}
        all_vals = df['response_time'].dropna().to_numpy(dtype=float)
        if all_vals.size > 0:
            global_mean = float(np.median(all_vals))
            global_std = _robust_std(all_vals)
            if pd.isna(global_std) or global_std == 0:
                global_std = 0.1 * global_mean if global_mean > 0 else 0.0
            global_stats = {
                'mean': global_mean,
                'std': global_std,
                'p95': float(np.percentile(all_vals, 95)),
                'p99': float(np.percentile(all_vals, 99)),
                'count': int(all_vals.size),
            }
        else:
            global_stats = {'mean': 0.0, 'std': 0.0, 'p95': 0.0, 'p99': 0.0, 'count': 0}
    else:
        profile_map = {}
        global_stats = {
            'mean': 0.0,
            'std': 0.0,
            'p95': 0.0,
            'p99': 0.0,
            'count': 0,
        }

    _profile_cache[cache_key] = (profile_map, global_stats, now)
    return profile_map, global_stats

def _get_or_load_model(monitor_id: int, team_id: Optional[int] = None):
    now = time.time()
    cache_key = (team_id, monitor_id)
    if cache_key in _model_cache:
        cached_model, cached_time = _model_cache[cache_key]
        if now - cached_time < CACHE_TTL:
            return cached_model

    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    model_name = _model_registry_name(monitor_id, team_id=team_id)

    model = None
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        versions = client.search_model_versions(f"name='{model_name}'")
        if len(versions) > 0:
            latest_version = max(versions, key=lambda v: int(v.version))
            model_uri = f"models:/{model_name}/{latest_version.version}"
        else:
            model_uri = f"models:/{model_name}/latest"
        model = mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        print(f"Failed to load MLflow model {model_name}: {e}")
        # Fallback: train an in-memory IsolationForest directly from ClickHouse history if enough samples exist
        try:
            from sklearn.ensemble import IsolationForest
            from data import get_clickhouse_client, get_monitor_data
            ch_client = get_clickhouse_client()
            df_hist = get_monitor_data(ch_client, monitor_id, team_id=team_id)
            if not df_hist.empty and len(df_hist) >= 50:
                df_hist['hour'] = df_hist['created_at'].dt.hour
                df_hist['day_of_week'] = df_hist['created_at'].dt.dayofweek
                hist_features = [
                    'response_time',
                    'dns_lookup',
                    'tcp_connection',
                    'tls_handshake',
                    'server_processing',
                    'content_transfer',
                    'hour',
                    'day_of_week'
                ]
                X_hist = df_hist[hist_features].fillna(0)
                fallback_model = IsolationForest(
                    n_estimators=100,
                    contamination=ANOMALY_CONTAMINATION,
                    random_state=42,
                )
                fallback_model.fit(X_hist)
                model = fallback_model
                print(f"Trained in-memory fallback IsolationForest for team {team_id} monitor {monitor_id} ({len(df_hist)} samples)")
        except Exception as fallback_err:
            print(f"Fallback training failed for team {team_id} monitor {monitor_id}: {fallback_err}")

    _model_cache[cache_key] = (model, now)
    return model

def _parse_timestamp(ts, fallback: datetime) -> datetime:
    if ts:
        try:
            dt = pd.to_datetime(ts)
            if not pd.isna(dt):
                return dt
        except Exception:
            pass
    return fallback

def predict_anomalies_for_monitor(
    monitor_id: int,
    timings: list[dict],
    team_id: Optional[int] = None,
    predictions: Optional[list[float]] = None,
    upper_bounds: Optional[list[float]] = None,
) -> list[bool]:
    """
    Predicts if the given list of timings are anomalies using the trained model for the monitor,
    gated by robust upper-tail latency bounds and practical significance thresholds.
    Each timing dict should contain the response_time and granular timing phases.
    Returns a list of booleans where True means anomaly.
    """
    if not timings:
        return []

    if predictions is None or upper_bounds is None:
        predictions, upper_bounds, _ = _calculate_bounds(
            monitor_id, [t.get('created_at') for t in timings], team_id=team_id
        )

    model = _get_or_load_model(monitor_id, team_id=team_id)
    if model is None:
        # Without a trained IsolationForest model, fall back to robust statistical
        # extreme-spike detection only when an actual historical baseline exists.
        _, global_stats = get_monitor_profile(monitor_id, team_id=team_id)
        if global_stats.get('count', 0) < 5:
            return [False] * len(timings)
        fallback_anomalies = []
        for idx, t in enumerate(timings):
            rt = float(t.get('response_time', 0.0) or 0.0)
            expected = float(predictions[idx])
            upper = float(upper_bounds[idx])
            is_extreme_spike = (
                rt >= ANOMALY_MIN_RESPONSE_MS
                and upper > 0
                and expected > 0
                and rt >= upper * ANOMALY_EXTREME_UPPER_MULTIPLIER
                and rt >= expected * ANOMALY_EXTREME_BASELINE_MULTIPLIER
            )
            fallback_anomalies.append(is_extreme_spike)
        return fallback_anomalies

    df = pd.DataFrame(timings)
    now = datetime.utcnow()
    hours = []
    days = []
    for t in timings:
        dt = _parse_timestamp(t.get('created_at'), now)
        hours.append(dt.hour)
        days.append(dt.weekday())
    df['hour'] = hours
    df['day_of_week'] = days

    features = [
        'response_time',
        'dns_lookup',
        'tcp_connection',
        'tls_handshake',
        'server_processing',
        'content_transfer',
        'hour',
        'day_of_week'
    ]

    # Ensure all required features are present
    for feature in features:
        if feature not in df.columns:
            df[feature] = 0.0

    X = df[features].fillna(0)

    # model.predict returns 1 for inliers, -1 for outliers/anomalies
    try:
        raw_predictions = model.predict(X)
    except Exception as e:
        print(f"Failed to predict using model for monitor {monitor_id}: {e}")
        return [False] * len(timings)

    anomalies = []
    for idx, t in enumerate(timings):
        rt = float(t.get('response_time', 0.0) or 0.0)
        expected = float(predictions[idx])
        upper = float(upper_bounds[idx])

        # 1. Never flag fast responses or minor jitter below the robust upper bound / minimum latency floor.
        if rt <= upper or rt < ANOMALY_MIN_RESPONSE_MS:
            anomalies.append(False)
            continue

        # 2. Classify as anomaly when the IsolationForest confirms it as an outlier,
        #    or when latency is an indisputable extreme spike well above both upper bound and baseline.
        is_ml_outlier = bool(raw_predictions[idx] == -1)
        is_extreme_spike = (
            rt >= upper * ANOMALY_EXTREME_UPPER_MULTIPLIER
            and rt >= expected * ANOMALY_EXTREME_BASELINE_MULTIPLIER
        )
        anomalies.append(is_ml_outlier or is_extreme_spike)

    return anomalies

def predict_timings_for_monitor(monitor_id: int, timings: list[dict], team_id: Optional[int] = None) -> tuple[list[bool], list[float], list[float], list[float]]:
    """
    Predicts anomalies and calculates expected response times + upper/lower confidence bounds.
    Returns (anomalies, predictions, upper_bounds, lower_bounds).
    """
    predictions, upper_bounds, lower_bounds = _calculate_bounds(
        monitor_id, [t.get('created_at') for t in timings], team_id=team_id
    )
    anomalies = predict_anomalies_for_monitor(
        monitor_id,
        timings,
        team_id=team_id,
        predictions=predictions,
        upper_bounds=upper_bounds,
    )

    return anomalies, predictions, upper_bounds, lower_bounds

def _calculate_bounds(monitor_id: int, timestamps: list[str], team_id: Optional[int] = None) -> tuple[list[float], list[float], list[float]]:
    profile_map, global_stats = get_monitor_profile(monitor_id, team_id=team_id)

    predictions = []
    upper_bounds = []
    lower_bounds = []

    now = datetime.utcnow()
    for ts in timestamps:
        dt = _parse_timestamp(ts, now)
        key = (dt.weekday(), dt.hour)

        bucket = profile_map.get(key)
        if bucket and bucket.get('count', 0) >= MIN_BUCKET_SAMPLES:
            stats = bucket
        else:
            stats = global_stats

        mean = float(stats['mean'])
        std = float(stats['std'])
        if pd.isna(std) or std == 0:
            std = 0.1 * mean if mean > 0 else 50.0
        p95 = float(stats.get('p95', 0.0))
        p99 = float(stats.get('p99', 0.0))

        stat_upper = mean + ANOMALY_SIGMA_MULTIPLIER * std
        pct_upper = max(p99, p95 * 1.25) if p99 > 0 else stat_upper
        practical_upper = max(mean * ANOMALY_MIN_RATIO, mean + ANOMALY_MIN_DELTA_MS)

        upper = max(stat_upper, pct_upper, practical_upper)
        lower = max(0.0, mean - ANOMALY_SIGMA_MULTIPLIER * std)

        predictions.append(mean)
        upper_bounds.append(float(upper))
        lower_bounds.append(float(lower))

    return predictions, upper_bounds, lower_bounds

def forecast_for_monitor(monitor_id: int, timestamps: list[str], team_id: Optional[int] = None) -> tuple[list[float], list[float], list[float]]:
    """
    Returns (predictions, upper_bounds, lower_bounds) for the given timestamps without running anomaly detection.
    """
    return _calculate_bounds(monitor_id, timestamps, team_id=team_id)

if __name__ == "__main__":
    # Test script locally
    print(predict_timings_for_monitor(1, [{"response_time": 100.0}]))

