"""Fit ridge logistic regression with and without weather-only PCA."""
from itertools import product

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .preprocessing import build_preprocessor
from .weather_model_training import train_weather_models


def build_ridge(numeric, setting):
    components, strength = setting
    encoder = build_preprocessor(numeric)
    if components:
        weather = [name for name in numeric if name.startswith("wx_") and name != "wx_imputed"]
        other_numeric = [name for name in numeric if name not in weather]
        label, transformer, _ = encoder.transformers[0]
        encoder.transformers[0] = (label, transformer, other_numeric)
        weather_pipeline = make_pipeline(StandardScaler(), PCA(n_components=components, svd_solver="full"))
        encoder.transformers.append(("weather", weather_pipeline, weather))
    return make_pipeline(encoder, LogisticRegression(C=strength, max_iter=1000, tol=1e-7))


def select_ridge(losses):
    components = losses.index.get_level_values("components")
    return {
        "pca_ridge": losses[components > 0].idxmin(),
        "full_ridge": losses[components == 0].idxmin(),
    }


def save_components(name, pipeline, output):
    if name == "pca_ridge":
        encoder = pipeline[0]
        pca = encoder.named_transformers_["weather"][-1]
        weather_columns = next(columns for label, _, columns in encoder.transformers_ if label == "weather")
        loadings = pd.DataFrame(pca.components_, columns=weather_columns)
        loadings.insert(0, "variance_fraction", pca.explained_variance_ratio_)
        loadings.to_csv(output / "pca_components.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train_weather_models("pca", build_ridge, product([0, 3, 6, 10], [.01, .1, 1]),
                             ["components", "C"], select_ridge, save_components)
