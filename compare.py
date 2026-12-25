"""Step 2: compare models and choose a threshold, using validation data only."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from common import feature_columns, is_illicit, load_data, one_row_per_wallet, split_by_time

# The test set is thrown away here on purpose: "_" means "not used"
fit, val, _ = split_by_time(one_row_per_wallet(load_data()))
cols = feature_columns(fit)
y_fit, y_val = is_illicit(fit), is_illicit(val)
weight = (y_fit == 0).sum() / (y_fit == 1).sum()  # illicit is rare, so count it more
print(f"Fit wallets: {len(fit)} | Validation wallets: {len(val)}")
print(f"Random guessing would get PR-AUC {y_val.mean():.3f}\n")


def logistic(C):
    # log1p shrinks huge values; scaling puts all features on the same range
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=1000))


def forest(leaf):
    return RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=leaf,
                                  class_weight="balanced", n_jobs=-1, random_state=42)


def xgb(depth, trees):
    return XGBClassifier(max_depth=depth, n_estimators=trees, learning_rate=0.05,
                         min_child_weight=20, subsample=0.8, colsample_bytree=0.5,
                         scale_pos_weight=weight, random_state=42)


candidates = {f"logistic regression C={C}": logistic(C) for C in (0.01, 0.1, 1)}
candidates |= {f"random forest leaf={n}": forest(n) for n in (20, 100)}
candidates |= {f"xgboost depth={d} trees={n}": xgb(d, n) for d in (4, 6) for n in (50, 100, 300)}

print(f"{'model':32} {'fit PR-AUC':>10} {'val PR-AUC':>10}")
best_name, best_auc, best_scores = None, 0, None
for name, model in candidates.items():
    model.fit(fit[cols], y_fit)
    fit_auc = average_precision_score(y_fit, model.predict_proba(fit[cols])[:, 1])
    scores = model.predict_proba(val[cols])[:, 1]
    auc = average_precision_score(y_val, scores)
    print(f"{name:32} {fit_auc:10.3f} {auc:10.3f}")
    if auc > best_auc:
        best_name, best_auc, best_scores = name, auc, scores

# Threshold: the one with the best F1, which balances precision and recall
precision, recall, thresholds = precision_recall_curve(y_val, best_scores)
f1 = 2 * precision * recall / (precision + recall + 1e-9)
best_threshold = thresholds[f1[:-1].argmax()]

print(f"\nBest: {best_name}\n\nthreshold precision recall    F1  flagged")
for t in sorted([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, best_threshold]):
    i = np.searchsorted(thresholds, t)  # first point on the curve at or above t
    mark = "  <- best F1" if t == best_threshold else ""
    print(f"{t:9.3f} {precision[i]:9.3f} {recall[i]:6.3f} {f1[i]:5.3f} {(best_scores >= t).sum():8}{mark}")
print("\nCopy the best settings and threshold to the top of train.py.")
