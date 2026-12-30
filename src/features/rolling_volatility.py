import numpy as np
import pandas as pd
from config.settings import *

def calculate_rolling_volatility(returns: pd.Series) -> pd.Series:
    """
    Calculate rolling historical volatility.

    Parameters
    ----------
    returns : pd.Series
        Logarithmic returns.

    Returns
    -------
    pd.Series
        Rolling historical volatility.
    """

    return (returns.rolling(window=VOLATILITY_WINDOW).std()).dropna()