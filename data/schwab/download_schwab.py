# import schwabdev # couldn't generate tokens
from pathlib import Path
import sys
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

sys.path.append("..")
import credential as cd
from schwab import auth, client  # https://github.com/alexgolec/schwab-py
import pandas as pd

###

stock_tickers = ["VOO", "GLD", "TLT", "QQQ", "QLD", "UBT", "IEF", "DBC", "UUP"]
candle_columns = ["open", "high", "low", "close", "volume"]
ny_tz = ZoneInfo("America/New_York")

#### schwab

api_key = cd.app_key
app_secret = cd.secret
callback_url = "https://127.0.0.1"
token_path = "../token.json"
max_token_age = 60 * 60 * 24 * 6.5


def get_client() -> client.Client:
    port = urlparse(callback_url).port
    if port is not None and port != 443:
        return auth.easy_client(
            api_key,
            app_secret,
            callback_url,
            token_path,
            max_token_age=max_token_age,
        )

    # schwab-py's browser login server cannot bind port 443 (callback URLs without a port).
    # Reuse a valid token file if present, otherwise use the manual OAuth flow.
    if Path(token_path).is_file():
        try:
            c = auth.client_from_token_file(token_path, api_key, app_secret)
            if c.token_age() < max_token_age:
                return c
        except ValueError:
            # Legacy token format without metadata; regenerate via manual flow.
            pass

    return auth.client_from_manual_flow(api_key, app_secret, callback_url, token_path)


def get_ohlc(c: client.Client, symbol: str) -> pd.DataFrame:
    resp = c.get_price_history_every_day(symbol)
    resp.raise_for_status()
    candles = resp.json().get("candles", [])
    if not candles:
        return pd.DataFrame(
            columns=candle_columns,
            index=pd.DatetimeIndex([], tz=ny_tz, name="time"),
        )

    df = pd.DataFrame(candles)
    df.index = pd.DatetimeIndex(
        pd.to_datetime(df["datetime"], unit="ms", utc=True).dt.tz_convert(ny_tz),
        name="time",
    )
    return df[candle_columns]


def main():
    c = get_client()

    price_map = {col: {} for col in candle_columns}

    for ticker in stock_tickers:
        df_ohlcv = get_ohlc(c, ticker)
        for col in candle_columns:
            price_map[col][ticker] = df_ohlcv[col].rename(ticker)

    for col in candle_columns:
        df = pd.concat(price_map[col].values(), axis=1, join="outer", sort=True)
        df.to_csv(f"{col}.csv")

        if col == "close":
            df_returns = df / df.shift(1) - 1
            df_returns.to_csv("returns.csv")


if __name__ == "__main__":
    main()
