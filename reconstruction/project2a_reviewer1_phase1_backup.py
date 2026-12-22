"""
Project 2A - Reviewer 1 Validation
Phase 1: Leakage-safe historical CDM feature construction
Python: 3.8
Purpose: Reconstruct historical CDM features for subsequent snapshot-versus-history model comparisons.
This is a reconstructed analysis, not a verified reproduction of the lost original Jupyter Notebook.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "project2a_reviewer1_results"
OUT.mkdir(parents=True, exist_ok=True)
CUTOFF_DAYS = 2.0
RANDOM_SEED = 42
TRAIN_FILE = BASE / "train_data.csv"
TEST_FILE = BASE / "test_data.csv"
PRIVATE_FILE = BASE / "test_data_private.csv"

print("Loading original ESA datasets...")
train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)
private = pd.read_csv(PRIVATE_FILE)
print("Training rows:", len(train))
print("Public test rows:", len(test))
print("Private test rows:", len(private))

def make_train_events(df):
    final_idx = df.groupby("event_id")["time_to_tca"].idxmin()
    final = df.loc[final_idx, ["event_id", "risk"]].rename(columns={"risk": "target_final_risk"})
    eligible = df.loc[df["time_to_tca"] >= CUTOFF_DAYS].copy()
    snapshot_idx = eligible.groupby("event_id")["time_to_tca"].idxmin()
    snapshot = eligible.loc[snapshot_idx].copy()
    events = snapshot.merge(final, on="event_id", validate="one_to_one")
    return events

def make_test_events(public_df, private_df):
    snapshot_idx = public_df.groupby("event_id")["time_to_tca"].idxmin()
    snapshot = public_df.loc[snapshot_idx].copy()
    targets = (private_df[["event_id", "true_risk"]].drop_duplicates("event_id")
               .rename(columns={"true_risk": "target_final_risk"}))
    events = snapshot.merge(targets, on="event_id", validate="one_to_one")
    return events

train_events = make_train_events(train)
test_events = make_test_events(test, private)
print("Eligible training events:", len(train_events))
print("Official test events:", len(test_events))

HISTORY_COLUMNS = ["risk", "miss_distance", "mahalanobis_distance", "max_risk_scaling"]

def build_history_features(source_df, snapshot_df):
    snapshot_times = snapshot_df[["event_id", "time_to_tca"]].rename(columns={"time_to_tca": "snapshot_time"})
    history = source_df.merge(snapshot_times, on="event_id", how="inner", validate="many_to_one")
    # Larger time_to_tca means an earlier CDM. Keep only information available at the snapshot.
    history = history.loc[history["time_to_tca"] >= history["snapshot_time"]].copy()
    # Order from earliest CDM to latest eligible CDM.
    history = history.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    grouped = history.groupby("event_id", sort=False)
    result = pd.DataFrame(index=grouped.size().index)
    result["history_count"] = grouped.size()
    for column in HISTORY_COLUMNS:
        values = pd.to_numeric(history[column], errors="coerce")
        history[column + "_numeric"] = values
        group = history.groupby("event_id")[column + "_numeric"]
        result[column + "_hist_first"] = group.first()
        result[column + "_hist_last"] = group.last()
        result[column + "_hist_mean"] = group.mean()
        result[column + "_hist_std"] = group.std()
        result[column + "_hist_min"] = group.min()
        result[column + "_hist_max"] = group.max()
        result[column + "_hist_delta"] = result[column + "_hist_last"] - result[column + "_hist_first"]
    result = result.reset_index()
    violations = int((history["time_to_tca"] < history["snapshot_time"]).sum())
    return result, violations

print("Constructing training history features...")
train_history, train_violations = build_history_features(train, train_events)
print("Constructing official-test history features...")
test_history, test_violations = build_history_features(test, test_events)
train_combined = train_events.merge(train_history, on="event_id", how="left", validate="one_to_one")
test_combined = test_events.merge(test_history, on="event_id", how="left", validate="one_to_one")

assert train_events["event_id"].is_unique
assert test_events["event_id"].is_unique
assert train_violations == 0
assert test_violations == 0
assert len(train_combined) == len(train_events)
assert len(test_combined) == len(test_events)
assert (train_combined["time_to_tca"] >= CUTOFF_DAYS).all()
print("Leakage checks passed.")

train_combined.to_csv(OUT / "train_history_features.csv", index=False)
test_combined.to_csv(OUT / "test_history_features.csv", index=False)
summary = {
    "analysis": "Reconstructed historical CDM features",
    "cutoff_days": CUTOFF_DAYS,
    "random_seed": RANDOM_SEED,
    "training_rows": int(len(train)),
    "public_test_rows": int(len(test)),
    "private_test_rows": int(len(private)),
    "eligible_training_events": int(len(train_events)),
    "official_test_events": int(len(test_events)),
    "history_feature_columns": HISTORY_COLUMNS,
    "train_history_violations": train_violations,
    "test_history_violations": test_violations,
    "mean_train_history_count": float(train_combined["history_count"].mean()),
    "mean_test_history_count": float(test_combined["history_count"].mean())
}
with open(OUT / "history_feature_audit.json", "w") as file:
    json.dump(summary, file, indent=2)
print("\nPHASE 1 COMPLETED SUCCESSFULLY")
print(json.dumps(summary, indent=2))
