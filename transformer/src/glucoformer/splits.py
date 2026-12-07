"""Participant-disjoint, group-stratified K-fold splits with an inner validation set."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_splits(bio: pd.DataFrame, n_folds: int = 5, n_val: int = 5, seed: int = 520) -> dict:
    rng = np.random.default_rng(seed)
    # Stratified assignment: deal each health group's shuffled participants round-robin across folds.
    fold_of = {}
    offset = 0
    for _, g in bio.groupby("group"):
        pids = rng.permutation(g["pid"].to_numpy())
        for i, p in enumerate(pids):
            fold_of[p] = (i + offset) % n_folds
        offset += len(pids)  # keeps fold sizes balanced across groups

    folds = []
    all_pids = sorted(fold_of)
    grp = bio.set_index("pid")["group"]
    for k in range(n_folds):
        test = sorted(p for p in all_pids if fold_of[p] == k)
        rest = [p for p in all_pids if fold_of[p] != k]
        # Validation: stratified sample of remaining participants.
        rest_df = pd.DataFrame({"pid": rest, "group": grp.loc[rest].values})
        frac = n_val / len(rest)
        val = []
        for _, g in rest_df.groupby("group"):
            m = max(1, int(round(frac * len(g))))
            val += list(rng.choice(g["pid"].to_numpy(), size=m, replace=False))
        val = sorted(val)
        train = sorted(set(rest) - set(val))
        folds.append({"fold": k, "train": train, "val": val, "test": test})
        assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    return {"seed": seed, "n_folds": n_folds, "folds": folds}
