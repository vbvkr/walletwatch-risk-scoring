# Suspicious Wallet Detector

Gives a Bitcoin wallet a risk score, using the Elliptic++ dataset.

## Setup

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Mac / Linux
    pip install -r requirements.txt

## Get the real data

Download `wallets_features.csv` (about 606 MB) and `wallets_classes.csv` from the
Actors folder and put both in `data/`:
https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l

## Run

    python check_data.py            # 1. look at the data
    python compare.py               # 2. compare models, choose a threshold (validation only)
    python train.py                 # 3. train the chosen model, test it, save it
    uvicorn api:app --reload        # 4. serve it

Open http://127.0.0.1:8000/docs and try an address from the dataset.

To test the setup without the real data, run `python make_fake_data.py` first. It
only works when `data/` has no `wallets_features.csv`. Fake results mean nothing.

## How the data is split

Each wallet is used once, at its last time step, because its features are lifetime
totals that are only complete by then.

| Set | Wallet's last step | Used for |
|---|---|---|
| Fit | 1-28 | training the candidate models |
| Validation | 29-34 | tuning and choosing the threshold |
| Test | 35-49 | final results only |

The final model is retrained on steps 1-34. Block-number columns are left out
because they work like dates.

## Results (real data, test steps 35-49)

XGBoost beat random forest and logistic regression on validation PR-AUC
(0.586 against 0.552 and 0.505). The threshold (0.799) was chosen on validation.

| Test steps | Illicit wallets | Precision | Recall | PR-AUC | Random PR-AUC |
|---|---|---|---|---|---|
| All (35-49) | 4,938 | 0.381 | 0.489 | 0.378 | 0.052 |
| 35-42 | 2,795 | 0.451 | 0.708 | 0.525 | 0.059 |
| 43-49 | 2,143 | 0.223 | 0.203 | 0.183 | 0.045 |

The model gets much weaker from step 43, so it would need regular retraining.

## Reasons for each score

`GET /score/{address}` returns the top 3 reasons, calculated with SHAP in
`explain.py`. Many of the 51 features are near-duplicates, so their SHAP values are
summed into 11 plain groups, such as "fees paid" or "time between transactions".
On a sample of 5,000 wallets, the top 3 groups covered 66% of a typical
explanation, against 43% for the top 3 single features.

Each reason says whether it raises or lowers the score, and its share of the
explanation. That share is relative: it is not a change in risk percentage.

## Limits

- Wallet labels come from the transactions they are linked to, so some are wrong.
- The data is old, so scores on today's wallets would be less reliable.
- Features are lifetime totals, so a live system would see less complete data.
- Reasons explain why the model gave a score. They don't show cause or prove wrongdoing.
- A high score means "needs review", not proof of a crime.

## Credit

Elmougy and Liu, "Demystifying Fraudulent Transactions and Illicit Nodes in the
Bitcoin Network for Financial Forensics", KDD 2023.
https://github.com/git-disl/EllipticPlusPlus
