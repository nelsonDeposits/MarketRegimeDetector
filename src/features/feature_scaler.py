import pandas as pd


class FeatureScaler:

    @staticmethod
    def standardize_features(features: pd.DataFrame) -> pd.DataFrame:
        """Standardize the features matrix"""
    
        means = features.mean()
        stds = features.std(ddof=1)

        return (features - means) / stds
    


    