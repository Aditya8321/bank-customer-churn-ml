from __future__ import annotations
import pandas as pd
from typing import Tuple

from sklearn.model_selection import train_test_split

def make_train_test_split(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    random_state: int,
    stratify: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat
    )
    return X_train, X_test, y_train, y_test
