"""Put all amounts in US dollars, using exchange rates found in the data itself."""

import pandas as pd

USD = "US Dollar"


def fit_usd_rates(train: pd.DataFrame) -> pd.Series:
    """Units of each currency per US dollar, from conversions into dollars.

    Pass training rows only, so no rate comes from a later period. Dividing
    totals, not averaging ratios, stops tiny rounded amounts from adding noise.
    """
    into_usd = train[
        (train["receiving_currency"] == USD) & (train["payment_currency"] != USD)
    ]
    totals = into_usd.groupby("payment_currency")[
        ["amount_paid", "amount_received"]
    ].sum()
    rates = totals["amount_paid"] / totals["amount_received"]
    rates[USD] = 1.0
    return rates.sort_index()


def to_usd(amount: pd.Series, currency: pd.Series, rates: pd.Series) -> pd.Series:
    missing = set(currency.unique()) - set(rates.index)
    if missing:
        raise ValueError(f"No exchange rate for: {sorted(missing)}")
    return amount / currency.map(rates).astype("float64")
