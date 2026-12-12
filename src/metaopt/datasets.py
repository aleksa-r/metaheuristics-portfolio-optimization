"""Price data helpers: bundled sample, CSV files and (optionally) Yahoo Finance."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pandas as pd


def load_sample_prices() -> pd.DataFrame:
    """Daily adjusted close prices of 20 large US stocks, Jan 2015 - Apr 2018.

    Source: Yahoo Finance, as redistributed in the PyPortfolioOpt test suite (MIT).
    Kept small and fixed so examples and tests are reproducible offline.
    """
    with resources.files("metaopt.data").joinpath("sample_prices.csv").open() as f:
        return pd.read_csv(f, index_col=0, parse_dates=True)


def load_prices(path: str | Path) -> pd.DataFrame:
    """Read a CSV of prices: first column dates, one column per asset."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    return df.dropna(axis=1, how="all")


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted close prices with ``yfinance`` (``pip install metaopt[yahoo]``)."""
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("install yfinance: pip install 'metaopt[yahoo]'") from e
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    return data.dropna(how="all")


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple periodic returns; drops assets with gaps and the first row."""
    return prices.pct_change().dropna(how="all").dropna(axis=1)
