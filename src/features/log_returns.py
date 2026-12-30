import numpy as np
import pandas as pd

def calculate_log_returns(close_prices: pd.Series) -> pd.Series:
    log_returns = np.log(close_prices / close_prices.shift(1))
    return log_returns.dropna()