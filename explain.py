"""Turns a wallet's score into its top 3 reasons, using SHAP."""
import pandas as pd
import shap

# Many features are near-duplicates (fees_min, fees_max, ...). Grouping them stops
# the top 3 from repeating one reason. Every feature must match exactly one group.
GROUPS = {  # plain name: how the feature names in the group start
    "number of transactions": ("num_txs_as", "total_txs"),
    "how long the wallet was active": ("lifetime_in_blocks", "num_timesteps_appeared_in"),
    "total amount moved": ("btc_transacted_",),
    "amount sent": ("btc_sent_",),
    "amount received": ("btc_received_",),
    "fees paid": ("fees_total", "fees_min", "fees_max", "fees_mean", "fees_median"),
    "fees as a share of the amount": ("fees_as_share_",),
    "time between transactions": ("blocks_btwn_txs_",),
    "time between sending": ("blocks_btwn_input_txs_",),
    "time between receiving": ("blocks_btwn_output_txs_",),
    "wallets it dealt with": ("transacted_w_address_", "num_addr_transacted_multiple"),
}


def group_of(feature):
    matches = [name for name, starts in GROUPS.items() if feature.startswith(starts)]
    if len(matches) != 1:
        raise ValueError(f"{feature} matches {len(matches)} groups, expected 1")
    return matches[0]


class Explainer:
    def __init__(self, model, cols):
        self.shap = shap.TreeExplainer(model)
        self.groups = [group_of(c) for c in cols]  # fails at startup if one is missing

    def group_effects(self, rows):
        """SHAP values summed inside each group: one row per wallet."""
        effects = self.shap(rows).values
        by_feature = pd.DataFrame(effects, index=rows.index, columns=rows.columns)
        return by_feature, by_feature.T.groupby(self.groups).sum().T

    def top_reasons(self, rows, n=3):
        """For each wallet, the n groups that moved its score the most, up or down."""
        by_feature, by_group = self.group_effects(rows)  # one SHAP call for all rows
        return [self._reasons_for_one(rows.iloc[i], by_feature.iloc[i], by_group.iloc[i], n)
                for i in range(len(rows))]

    def _reasons_for_one(self, row, by_feature, by_group, n):
        total = by_group.abs().sum()
        reasons = []
        for name in by_group.abs().nlargest(n).index:
            members = [c for c, g in zip(row.index, self.groups) if g == name]
            effect = by_group[name]
            # The member that pushed hardest in the same direction as its group
            main = (by_feature[members] * (1 if effect > 0 else -1)).idxmax()
            reasons.append({
                "reason": name,
                "effect": "raises the score" if effect > 0 else "lowers the score",
                "share_of_explanation": round(float(abs(effect) / total), 2) if total else 0.0,
                "main_feature": main,
                "value": float(row[main]),
            })
        return reasons
