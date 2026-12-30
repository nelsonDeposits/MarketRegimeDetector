import logging
import pandas as pd
import yfinance as yf


class DataLoader:
    """
    Download historical market data from Yahoo Finance.
    """

    @staticmethod
    def download(
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Download historical market data from Yahoo Finance.

        Parameters
        ----------
        ticker : str
            Yahoo Finance ticker symbol.
        start_date : str
            First date of the download (inclusive).
        end_date : str
            Last date of the download (exclusive).
        interval : str, default="1d"
            Data frequency.

        Returns
        -------
        pd.DataFrame 
            Historical OHLCV market data.

        Raises
        ------
        ValueError
            If the input parameters are invalid.
        RuntimeError
            If the download fails or returns no data.
        """


        logging.info(
            "Downloading %s data from %s to %s.",
            ticker,
            start_date,
            end_date
        )

        try:
            t = yf.Ticker(ticker)  # LVMH sur Euronext Paris
            data = t.history(
                start=start_date,
                end=end_date,
                interval=interval
            )
        except Exception as exc:
            logging.exception(
                "Failed to download data for %s.",
                ticker
            )
            raise RuntimeError(
                f"Unable to download data for ticker {ticker}."
            ) from exc

        if data.empty:
            raise RuntimeError(
                f"No market data found for ticker {ticker}."
            )

        logging.info(
            "Successfully downloaded %d observations for %s.",
            len(data),
            ticker
        )

        data = data.dropna()

        return data