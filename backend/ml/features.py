"""Reusable scikit-learn feature transformers for leakage-safe SMS pipelines."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES = [
    'length',
    'word_count',
    'avg_word_length',
    'digit_count',
    'uppercase_count',
    'uppercase_ratio',
    'exclamation_count',
    'has_currency',
    'has_url',
]


def compute_lexical_feature_frame(texts) -> pd.DataFrame:
    """Compute interpretable numerical and lexical characteristics for a sequence of SMS strings."""
    series = pd.Series(list(texts), dtype='object').fillna('').astype(str)
    df = pd.DataFrame(index=series.index)
    df['length'] = series.str.len()
    df['word_count'] = series.str.split().str.len()
    df['avg_word_length'] = (df['length'] / df['word_count'].clip(lower=1)).round(2)
    df['digit_count'] = series.str.count(r'\d')
    df['uppercase_count'] = series.str.count(r'[A-Z]')
    df['uppercase_ratio'] = (df['uppercase_count'] / df['length'].clip(lower=1)).round(4)
    df['exclamation_count'] = series.str.count(r'!')
    df['has_currency'] = series.str.contains(
        r'[£$€₹]|\b(?:rs\.?|inr|usd)\b', case=False, regex=True
    ).astype(int)
    df['has_url'] = series.str.contains(
        r'https?://|www\.|\.(?:com|co\.uk|net|org|xyz|tk)\b', case=False, regex=True
    ).astype(int)
    return df


class NumericalFeaturesTransformer(BaseEstimator, TransformerMixin):
    """Stateless transformer extracting the 9 engineered SMS features as a float64 matrix."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = compute_lexical_feature_frame(X)
        return frame[ENGINEERED_FEATURES].to_numpy(dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_FEATURES, dtype=object)
