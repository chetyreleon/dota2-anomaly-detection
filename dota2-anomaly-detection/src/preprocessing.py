"""Match-level splitting, feature engineering and train-only scaling."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = [
    "kills", "deaths", "assists", "gold_per_min", "xp_per_min",
    "hero_damage", "tower_damage", "net_worth",
]
DATA_COLUMNS = [
    "match_id", "hero_id", "rank_tier", "team_number", "kills", "deaths",
    "assists", "gold_per_min", "xp_per_min", "net_worth", "gold_spent",
    "hero_damage", "tower_damage", "hero_healing", "last_hits", "denies",
    "leaver_status", "duration", "win",
]
RELATIVE_FEATURES = ["gold_per_min", "xp_per_min", "hero_damage", "net_worth", "deaths"]
CANDIDATE_FEATURES = FEATURES + ["kda", "deaths_per_min", "kill_participation"] + [
    f"relative_{feature}" for feature in RELATIVE_FEATURES
]
FEATURES_V2 = [
    "gold_per_min", "hero_damage", "tower_damage", "kda",
    "deaths_per_min", "kill_participation", "relative_gold_per_min",
    "relative_hero_damage", "relative_deaths",
]


def validate_dataset(df):
    """Reject incomplete matches and missing model inputs; rank may be unknown."""
    missing = set(DATA_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or df[["match_id", "team_number"]].isna().any().any():
        raise ValueError("Dataset must contain complete identified matches.")
    needed = [c for c in DATA_COLUMNS if c != "rank_tier"]
    values = df[needed].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values in required columns.")
    if (values < 0).any().any() or (values["duration"] <= 0).any():
        raise ValueError("Invalid negative values or nonpositive duration.")
    if not df["team_number"].isin([0, 1]).all():
        raise ValueError("Expected teams 0 and 1.")
    if not df.groupby("match_id").size().eq(10).all():
        raise ValueError("Each match must contain ten player rows.")
    if not df.groupby(["match_id", "team_number"]).size().eq(5).all():
        raise ValueError("Each team must have five player rows.")
    if not df.groupby("match_id")["duration"].nunique().eq(1).all():
        raise ValueError("Duration must be consistent within a match.")


def load_dataset(path=ROOT / "data" / "dota_dataset.csv"):
    df = pd.read_csv(path)
    validate_dataset(df)
    df.index.name = "row_id"
    return df


def split_matches(df, test_size=0.2, seed=SEED):
    """Split entire matches so teammates/opponents cannot cross partitions."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["match_id"]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    assert set(train["match_id"]).isdisjoint(test["match_id"])
    return train, test


def engineer_features(df):
    """Compute post-match features relative to the player's own team."""
    result = df.copy()
    result["kda"] = (result["kills"] + result["assists"]) / result["deaths"].clip(lower=1)
    result["deaths_per_min"] = result["deaths"] / (result["duration"] / 60)
    teams = result.groupby(["match_id", "team_number"])
    team_kills = teams["kills"].transform("sum")
    result["kill_participation"] = (result["kills"] + result["assists"]) / team_kills.clip(lower=1)
    for feature in RELATIVE_FEATURES:
        team_mean = teams[feature].transform("mean")
        result[f"relative_{feature}"] = result[feature] / team_mean.clip(lower=1e-8)
    return result


def scale_features(train, test, features):
    """Fit the scaler only on train; retain feature names and row indices."""
    scaler = StandardScaler()
    train_x = pd.DataFrame(scaler.fit_transform(train[features]), columns=features, index=train.index)
    test_x = pd.DataFrame(scaler.transform(test[features]), columns=features, index=test.index)
    return train_x, test_x, scaler


def negative_transform(scaled, high_is_bad=("deaths",)):
    """Keep adverse deviations from the training mean, not negative numbers."""
    result = (-scaled).clip(lower=0)
    for feature in high_is_bad:
        result[feature] = scaled[feature].clip(lower=0)
    return result
