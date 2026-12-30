import pandas as pd
from features.log_returns import calculate_log_returns 
from features.rolling_volatility import calculate_rolling_volatility


def build_features(close_prices: pd.Series) -> pd.DataFrame:
    """
    Build the observation matrix for the HMM.

    Parameters
    ----------
    close_prices : pd.Series
        Historical closing prices.

    Returns
    -------
    pd.DataFrame
        Observation matrix containing logarithmic returns
        and rolling volatility.
    """
    returns = calculate_log_returns(close_prices)
    rolling_volatility = calculate_rolling_volatility(returns)

    returns.name = "Log_Returns"
    rolling_volatility.name = "Rolling_Volatility"

    features = pd.concat([returns, rolling_volatility], axis=1)

    return features.dropna()    



