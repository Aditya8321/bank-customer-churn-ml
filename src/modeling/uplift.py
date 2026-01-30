from __future__ import annotations
import numpy as np
import pandas as pd

def retention_roi_curve(
    y_true: np.ndarray,
    prob: np.ndarray,
    top_k_grid: list[float],
    retention_uplift: float,
    contact_cost: float,
    profit_if_retained: float,
) -> pd.DataFrame:
    """
    Simple impact model:
    - Target top K% churn-risk customers.
    - Expected prevented churns = sum(prob_targeted) * retention_uplift
    - Expected profit saved = prevented * profit_if_retained
    - Campaign cost = targeted_count * contact_cost
    - ROI = (profit_saved - cost) / cost
    """
    n = len(y_true)
    order = np.argsort(-prob)

    rows = []
    for k in top_k_grid:
        top_n = max(1, int(np.floor(k * n)))
        idx = order[:top_n]

        expected_churns = float(prob[idx].sum())
        prevented = expected_churns * float(retention_uplift)

        profit_saved = prevented * float(profit_if_retained)
        cost = top_n * float(contact_cost)
        net = profit_saved - cost
        roi = net / cost if cost > 0 else np.nan

        # realized churners captured (for reference)
        churners_captured = int(y_true[idx].sum())
        rows.append({
            "k": k,
            "targeted": top_n,
            "expected_churns_targeted": expected_churns,
            "expected_prevented": prevented,
            "profit_saved": profit_saved,
            "campaign_cost": cost,
            "net_profit": net,
            "roi": roi,
            "realized_churners_captured": churners_captured,
        })

    return pd.DataFrame(rows)
