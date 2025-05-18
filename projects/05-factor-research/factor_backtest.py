import numpy as np
import pandas as pd
import yfinance as yf


def load_data(ticker: str = "SPY", start: str = "2017-01-01") -> pd.DataFrame:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError("No data returned")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret_1d"] = out["Close"].pct_change()
    out["mom_20"] = out["Close"].pct_change(20)
    out["vol_20"] = out["ret_1d"].rolling(20).std()
    out["target_next"] = out["ret_1d"].shift(-1)
    return out.dropna()


def evaluate_rule(df: pd.DataFrame) -> float:
    # Long when momentum is positive and volatility is below median.
    signal = ((df["mom_20"] > 0) & (df["vol_20"] < df["vol_20"].median())).astype(int)
    strat_ret = signal * df["target_next"]
    annualized = strat_ret.mean() * 252
    return float(annualized)


def main() -> None:
    raw = load_data()
    feat = build_features(raw)
    annual = evaluate_rule(feat)
    print("annualized return (toy):", round(annual, 4))


if __name__ == "__main__":
    main()
