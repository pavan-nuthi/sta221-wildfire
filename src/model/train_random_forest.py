"""Tune and train the bootstrap random forest."""
from itertools import product

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from .preprocessing import build_preprocessor
from .weather_model_training import train_weather_models


def build_forest(numeric, setting):
    leaf, features = setting
    forest = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=leaf, max_features=features,
        max_samples=.25, random_state=221, n_jobs=4,
    )
    return make_pipeline(build_preprocessor(numeric), forest)


def select_forest(losses):
    return {"forest": losses.idxmin()}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train_weather_models("forest", build_forest, product([25, 100, 250], ["sqrt", "log2"]),
                             ["min_leaf", "features_per_split"], select_forest)
