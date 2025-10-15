import pandas as pd
from strategies.base import Strategy


class EMACrossoverStrategy(Strategy):
    name = "ema_crossover"

    def generate_signals(self, df: pd.DataFrame, fast: int = 20, slow: int = 50, price_col: str = 'close', **params) -> pd.Series:
        s = df.copy()
        s['ema_fast'] = s[price_col].ewm(span=int(fast), adjust=False).mean()
        s['ema_slow'] = s[price_col].ewm(span=int(slow), adjust=False).mean()
        cross_up = (s['ema_fast'].shift(1) <= s['ema_slow'].shift(1)) & (s['ema_fast'] > s['ema_slow'])
        return cross_up.fillna(False)


