"""Shared loading code, used by every other script."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODEL_FILE = ROOT / "models" / "model.joblib"
WALLETS_FILE = ROOT / "models" / "wallets.parquet"

ADDRESS, TIME, LABEL = "address", "Time step", "class"
ILLICIT, LICIT, UNKNOWN = 1, 2, 3

# The only place that says what a valid ID looks like: 1-64 letters, digits or _
ID_PATTERN = r"^[A-Za-z0-9_]{1,64}$"

LAST_FIT_STEP = 28    # steps 1-28: train the candidate models
LAST_TRAIN_STEP = 34  # steps 29-34: validation. Steps 35-49: final test only

# Block numbers work like dates, so a model could memorise bad time periods
# instead of learning bad behaviour. Durations (lifetime_in_blocks) are kept.
DATE_LIKE = ["first_block_appeared_in", "last_block_appeared_in",
             "first_sent_block", "first_received_block"]


def load_data(folder=DATA):
    paths = [Path(folder) / f for f in ("wallets_features.csv", "wallets_classes.csv")]
    for p in paths:
        if not p.exists():
            raise SystemExit(f"Missing file: {p}\nDownload it, or run: python make_fake_data.py")
    features, classes = (pd.read_csv(p) for p in paths)

    for name, table, needed in (
        ("wallets_features.csv", features, [ADDRESS, TIME]),
        ("wallets_classes.csv", classes, [ADDRESS, LABEL]),
    ):
        missing = [c for c in needed if c not in table.columns]
        if missing:
            raise SystemExit(
                f"{name} has no column {missing}. It has: {list(table.columns)}\n"
                "Fix the names at the top of common.py."
            )

    classes = classes[[ADDRESS, LABEL]].drop_duplicates(ADDRESS)
    features = features.drop(columns=[LABEL], errors="ignore").drop_duplicates()
    return features.merge(classes, on=ADDRESS)


def feature_columns(df):
    """Every numeric column except the time step, the label and the date-like ones."""
    skip = [TIME, LABEL, *DATE_LIKE]
    return [c for c in df.select_dtypes("number").columns if c not in skip]


def one_row_per_wallet(df):
    """Keep each wallet once, at its last time step.

    The features are lifetime totals: every row of a wallet has the same values,
    even its earliest row. They are only fully known at the wallet's last step,
    so using them any earlier would leak the future into training.
    """
    return df.sort_values(TIME, kind="stable").drop_duplicates(ADDRESS, keep="last")


def split_by_time(wallets):
    """Split labelled wallets into fit, validation and test, oldest to newest."""
    known = wallets[wallets[LABEL] != UNKNOWN]
    step = known[TIME]
    fit = known[step <= LAST_FIT_STEP]
    val = known[(step > LAST_FIT_STEP) & (step <= LAST_TRAIN_STEP)]
    test = known[step > LAST_TRAIN_STEP]
    return fit, val, test


def is_illicit(df):
    """The target: 1 = illicit, 0 = licit."""
    return (df[LABEL] == ILLICIT).astype(int)
