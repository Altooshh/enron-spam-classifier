import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.analysis import make_content_groups


def test_identical_normalized_content_gets_same_group():
    data = pd.DataFrame({
        "subject": ["  Free offer ", "free offer", "Meeting"],
        "message": [" WIN NOW  ", "win now", "See you tomorrow"],
    })
    groups = make_content_groups(data)
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_group_split_has_no_content_overlap():
    data = pd.DataFrame({
        "subject": ["same", "same", "ham one", "spam one", "ham two", "spam two"],
        "message": ["body", "body", "a", "b", "c", "d"],
        "label": [1, 1, 0, 1, 0, 1],
    })
    groups = make_content_groups(data)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.33, random_state=42)
    train_idx, test_idx = next(splitter.split(data, data.label, groups))
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
