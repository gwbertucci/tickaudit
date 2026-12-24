"""Exact numbers: prices, quantities and amounts as int64 in units of 1e-8."""

from decimal import Decimal

import numpy as np
import pandas as pd

SCALE = 10**8

# Below this, rounding a correctly rounded float times SCALE is exact.
FLOAT_EXACT_BELOW = 2e7


def _scaled(number: Decimal) -> int:
    units = int(number.scaleb(8).to_integral_value())
    if not -(2**63) <= units < 2**63:
        raise ValueError(f"{number} does not fit int64 units of 1e-8")
    return units


def _from_text(text: str) -> int:
    number = Decimal(text)
    if not number.is_finite():
        raise ValueError(f"{text} is not a finite number")
    # Looked at digit by digit: Decimal arithmetic would round long text first.
    _, digits, exponent = number.as_tuple()
    if exponent < -8 and any(digits[exponent + 8 :]):
        raise ValueError(f"{text} has more than 8 decimals")
    return _scaled(number)


def to_units(values: pd.Series) -> np.ndarray:
    """Convert numbers or strings to int64 units of 1e-8.

    Strings always go through `Decimal` and are never rounded: more than 8
    significant decimals raise `ValueError`, as does a value outside int64.
    Numbers below 2e7 are rounded as floats; larger ones go through `Decimal`
    from their shortest text, which cannot restore digits the float had
    already lost, so pass text for those.
    """
    if not pd.api.types.is_numeric_dtype(values):
        return np.fromiter(map(_from_text, values), np.int64, len(values))
    numbers = values.to_numpy(np.float64)
    if not np.isfinite(numbers).all():
        raise ValueError("a value is not a finite number")
    large = np.abs(numbers) >= FLOAT_EXACT_BELOW
    out = np.empty(len(numbers), np.int64)
    out[~large] = np.rint(numbers[~large] * SCALE)
    out[large] = [_scaled(Decimal(repr(number))) for number in numbers[large].tolist()]
    return out
