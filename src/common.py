"""Shared helpers: loading, packet ambiguity, cross-validation splits and models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from featureset import F

MIN_SESSIONS = 5


def features(d):
    return d[F].values.astype(np.float32)


def load(paths, only_lab=None):
    """Read extracted features, optionally keep one lab, and add a hash of each feature vector."""
    d = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    if only_lab:
        d = d[d.lab == only_lab]
    d = d.reset_index(drop=True)
    d["h"] = pd.util.hash_pandas_object(d[F], index=False).values
    return d


def drop_rare(d):
    """Remove devices with fewer than MIN_SESSIONS sessions."""
    n = d.groupby("label").session.nunique()
    rare = list(n[n < MIN_SESSIONS].index)
    return d[~d.label.isin(rare)].reset_index(drop=True), rare


def sessions(d):
    return d.groupby("session").agg(label=("label", "first"), group=("group", "first"))


def folds(d, repeat):
    """Yield (train, test). Whole sessions, or whole days for windowed data, stay in one fold."""
    s = sessions(d)
    cv = StratifiedKFold if s.group.is_unique else StratifiedGroupKFold
    cv = cv(min(5, s.group.nunique()), shuffle=True, random_state=repeat)
    for _, te in cv.split(s, s.label, s.group):
        m = d.session.isin(set(s.index[te]))
        yield d[~m].reset_index(drop=True), d[m].reset_index(drop=True)


def ambiguous_vectors(train):
    """Vectors seen for more than one device in the training data."""
    n = train.groupby("h").label.nunique()
    return n[n > 1].index


class XGB:
    """XGBoost with string labels, 100 trees and library defaults."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, x, y):
        from xgboost import XGBClassifier
        self.classes_, k = np.unique(y, return_inverse=True)
        self.m = XGBClassifier(n_estimators=100, random_state=self.seed, tree_method="hist").fit(x, k)
        return self

    def predict_proba(self, x):
        return self.m.predict_proba(x)


def make_model(name, seed):
    return XGB(seed) if name == "xgb" else RandomForestClassifier(100, random_state=seed, n_jobs=-1)
