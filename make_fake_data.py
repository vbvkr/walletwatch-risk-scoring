"""Makes small FAKE data so you can test the setup. Its scores mean nothing."""
import numpy as np
import pandas as pd

from common import DATA

DATA.mkdir(exist_ok=True)
if (DATA / "wallets_features.csv").exists():
    raise SystemExit("data/ already has wallets_features.csv, so nothing was changed.")

rng = np.random.default_rng(0)
n = 5000
address = np.array([f"fake_wallet_{i}" for i in range(n)])
label = rng.choice([1, 2, 3], size=n, p=[0.05, 0.35, 0.60])
bad = (label == 1).astype(float)

# One set of features per wallet, like the real data (they are lifetime totals)
wallets = pd.DataFrame({
    "address": address,
    "total_txs": rng.poisson(5 + 3 * bad),
    "btc_sent_total": rng.lognormal(0.6 * bad, 1),
    "btc_received_total": rng.lognormal(0.4 * bad, 1),
    "fees_total": rng.lognormal(-5, 1, n),
})
# Some wallets appear in several time steps, with the same features each time
pick = np.concatenate([np.arange(n), rng.integers(0, n, 3000)])
features = wallets.iloc[pick].copy()
features.insert(1, "Time step", rng.integers(1, 50, len(pick)))
steps = features.groupby("address")["Time step"]
features["first_block_appeared_in"] = 389_000 + 2_000 * steps.transform("min")
features["last_block_appeared_in"] = 389_000 + 2_000 * steps.transform("max")
features["lifetime_in_blocks"] = (features["last_block_appeared_in"]
                                  - features["first_block_appeared_in"])

features.to_csv(DATA / "wallets_features.csv", index=False)
pd.DataFrame({"address": address, "class": label}).to_csv(DATA / "wallets_classes.csv", index=False)
print("Fake data written to data/")
