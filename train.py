"""Step 3: train the chosen model on steps 1-34, test it on 35-49, save it."""
import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score
from xgboost import XGBClassifier

from common import (ADDRESS, MODEL_FILE, TIME, WALLETS_FILE, feature_columns,
                    is_illicit, load_data, one_row_per_wallet, split_by_time)

# Chosen by compare.py on validation data. Never adjust these using test results.
MAX_DEPTH = 4
N_TREES = 100
THRESHOLD = 0.799

wallets = one_row_per_wallet(load_data())
cols = feature_columns(wallets)
fake_data = bool(wallets[ADDRESS].str.startswith("fake_wallet_").any())
if fake_data:
    print("*** FAKE DATA: these results mean nothing ***\n")

# The choices are made, so validation wallets can now be used for training too
fit, val, test = split_by_time(wallets)
train = pd.concat([fit, val])
assert not set(train[ADDRESS]) & set(test[ADDRESS]), "a wallet is in both train and test"
y_train, y_test = is_illicit(train), is_illicit(test)

model = XGBClassifier(
    max_depth=MAX_DEPTH, n_estimators=N_TREES, learning_rate=0.05,
    min_child_weight=20, subsample=0.8, colsample_bytree=0.5,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),  # illicit is rare
    random_state=42,
)
model.fit(train[cols], y_train)


COUNTS = {"wallets": int, "illicit": int, "flagged": int}  # print as whole numbers


def results(y, scores):
    flagged = scores >= THRESHOLD
    return {
        "wallets": len(y),
        "illicit": int(y.sum()),
        "flagged": int(flagged.sum()),
        "precision": precision_score(y, flagged, zero_division=0),
        "recall": recall_score(y, flagged, zero_division=0),
        "pr_auc": average_precision_score(y, scores),
        "random_pr_auc": y.mean(),  # what random guessing would get
    }


scores = pd.Series(model.predict_proba(test[cols])[:, 1], index=test.index)
rows = {"train": results(y_train, model.predict_proba(train[cols])[:, 1]),
        "test": results(y_test, scores)}
print(pd.DataFrame(rows).T.astype(COUNTS).round(3).to_string())

print("\nTest results per time step:")
by_step = {step: results(y_test[group.index], scores[group.index])
           for step, group in test.groupby(TIME)}
print(pd.DataFrame(by_step).T.astype(COUNTS).round(3).to_string())

print("\nTop features:")
print(pd.Series(model.feature_importances_, index=cols).nlargest(10).round(3).to_string())

# Save the model, plus one row for each wallet so the API can look it up
MODEL_FILE.parent.mkdir(exist_ok=True)
joblib.dump({"model": model, "columns": cols, "threshold": THRESHOLD,
             "fake_data": fake_data}, MODEL_FILE)
lookup = wallets[[ADDRESS, *cols]].assign(seen_in_training=wallets[ADDRESS].isin(train[ADDRESS]))
lookup.to_parquet(WALLETS_FILE, index=False)
print("\nSaved to models/")
