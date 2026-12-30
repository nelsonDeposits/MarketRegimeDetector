import pandas as pd
import numpy as np
from regime_detection.hmm import HMM

class HMMPredictor:
    """
    Predict hidden market regimes using a trained Hidden Markov Model.

    This class takes a trained HMM and a DataFrame containing financial
    features to estimate the posterior probabilities of each hidden state
    for every observation.

    Note
    ----
    The predict_proba() method from hmmlearn returns smoothed probabilities,
    which take into account the entire observation sequence, including
    future observations.
    """

    def __init__(self, features: pd.DataFrame, trained_hmm: HMM):
        """
        Initialize the HMM predictor.

        Parameters
        ----------
        features : pd.DataFrame
            DataFrame containing the financial features used for prediction.
        trained_hmm : HMM
            Previously trained Hidden Markov Model.
        """
        self.features = features
        self.hmm = trained_hmm

    def predict(self):
        """
        Calculate the smoothed probabilities of each hidden state.

        Returns
        -------
        numpy.ndarray
            A two-dimensional array of shape (n_samples, n_states),
            containing the posterior probabilities of each hidden state
            for every observation.
        """
        X = self.features.to_numpy()
        probabilities = self.hmm.model.predict_proba(X)
        predicted_states = np.argmax(probabilities, axis=1)

        return probabilities, predicted_states

