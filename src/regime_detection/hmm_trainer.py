import pandas as pd
from regime_detection.hmm import HMM

class HMMTrainer:
    """
    Train a Hidden Markov Model using financial features.

    This class takes a pre-initialized HMM and a DataFrame containing
    financial features, converts the features into a NumPy array, and
    trains the underlying GaussianHMM model using the fit() method.

    Returns the trained HMM instance.
    """
    def __init__(self, features: pd.DataFrame, hmm: HMM):
        self.hmm = hmm
        self.features = features


    def train(self) -> HMM:
        X = self.features.to_numpy()
        self.hmm.model.fit(X)
        return self.hmm