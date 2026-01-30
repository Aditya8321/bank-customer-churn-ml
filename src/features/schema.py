from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class FeatureSpec:
    numeric: List[str]
    categorical: List[str]
    target: str = "Exited"
