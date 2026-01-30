from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

@dataclass(frozen=True)
class BuiltModel:
    name: str
    pipeline: Pipeline

def build_preprocess_pipeline(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

def build_model(name: str, params: Dict[str, Any]) -> Any:
    name = name.lower()
    if name == "logreg":
        return LogisticRegression(**params)
    if name == "random_forest":
        return RandomForestClassifier(**params, random_state=42, n_jobs=-1)
    if name == "grad_boost":
        return GradientBoostingClassifier(**params)
    raise ValueError(f"Unknown model name: {name}")

def build_full_pipeline(
    model_name: str,
    model_params: Dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> BuiltModel:
    pre = build_preprocess_pipeline(numeric_features, categorical_features)
    model = build_model(model_name, model_params)
    pipe = Pipeline(steps=[
        ("preprocess", pre),
        ("model", model),
    ])
    return BuiltModel(name=model_name, pipeline=pipe)
