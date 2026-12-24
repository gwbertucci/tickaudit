"""What a rule returns for one pair-day."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class RuleResult:
    rule: str
    status: str  # "pass", "fail", "listed" or "missing"
    spans: pd.DataFrame  # first_row, last_row, detail; rows are positions in trades
    note: str
