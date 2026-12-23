"""
step10_baseline_setup.py  -  Stage 5a: baseline experiment definitions (import only)
=====================================================================================
Definitions only: no data is read and nothing is trained here. step11 imports this
module so every baseline is built from exactly the same feature groups, inputs,
models and preprocessing.

  feature_groups(df)      vibration / quality / image column lists
  INPUTS                  the five inputs: Mean only, Vibration, Image, Fused (concat), Fused (PCA)
  input_matrix(df, ...)   X and the block sizes for one input
  model_rows(df)          the rows every input is evaluated on (same rows for all)
  make_models()           Ridge, Random Forest, XGBoost, SVR
  build_pipeline(...)     imputation -> scaling -> block weighting -> (PCA) -> model
  make_estimator(...)     model + pipeline for one input, ready for fit/predict

All preprocessing lives INSIDE the pipeline, so in cross-validation it is fitted on
the training fold only and the test fold never influences it.

Usage (in step 11):
    import step10_baseline_setup as setup
    groups = setup.feature_groups(df)
    rows = setup.model_rows(df)
    X, sizes = setup.input_matrix(rows, "Fused (PCA)", groups)
    est = setup.make_estimator("Fused (PCA)", "Ridge", groups)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # macOS: torch/xgboost OpenMP clash

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SEED = 42
TARGET = "iri"

# ----------------------------------------------------------------------------
# 1. Feature groups
# ----------------------------------------------------------------------------
VIB_PREFIX = ("mag_", "x_", "y_", "z_")
VIB_EXTRA = ["speed_mean_ms"]
QUALITY = ["alignment_error_m", "speed_quality_ratio", "n_samples"]
ALIASES = {"n_samples": "n_readings"}          # step 7 names the reading count n_readings
IMG_PREFIX = "img_"


def feature_groups(df):
    """Column lists per group, taken from the fused table's columns.
    vibration : mag_*, x_*, y_*, z_* + speed_mean_ms        (Class 3 phone)
    quality   : alignment_error_m, speed_quality_ratio, n_samples (n_readings)  (Class 3 phone)
    image     : img_0 ... img_1279                          (Class 1 daytime images)"""
    cols = list(df.columns)
    vib = [c for c in cols if c.startswith(VIB_PREFIX)] + [c for c in VIB_EXTRA if c in cols]
    qual = []
    for c in QUALITY:
        if c in cols:
            qual.append(c)
        elif ALIASES.get(c) in cols:
            qual.append(ALIASES[c])
    # digits only: the 100 m table also has img_subsegments (a count), which is not an embedding value
    img = [c for c in cols if c.startswith(IMG_PREFIX) and c[len(IMG_PREFIX):].isdigit()]
    missing = [c for c in QUALITY if c not in cols and ALIASES.get(c) not in cols]
    if missing:
        raise KeyError(f"quality columns not found: {missing}")
    if not vib or not img:
        raise KeyError(f"feature groups incomplete: {len(vib)} vibration, {len(img)} image columns")
    return {"vibration": vib, "quality": qual, "image": img}


# ----------------------------------------------------------------------------
# 2. The five inputs: (groups used, use PCA)
# ----------------------------------------------------------------------------
INPUTS = {
    "Mean only":      ([], False),
    "Vibration":      (["vibration", "quality"], False),
    "Image":          (["image"], False),
    "Fused (concat)": (["vibration", "quality", "image"], False),
    "Fused (PCA)":    (["vibration", "quality", "image"], True),
}


def input_matrix(df, input_name, groups):
    """X (numpy) and the block sizes for one input. Mean only gets a dummy column."""
    names, _ = INPUTS[input_name]
    cols = [c for g in names for c in groups[g]]
    if not cols:
        return np.zeros((len(df), 1)), [1]
    return df[cols].to_numpy(dtype=float), [len(groups[g]) for g in names]


def model_rows(df):
    """The rows every input is evaluated on: a valid IRI AND an image. Using the same
    rows for all five inputs means differences come from the input, not the sample."""
    out = df[df[TARGET].notna()]
    if "has_image" in out.columns:
        out = out[out.has_image]
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3. Models (fixed settings, nothing tuned yet)
# ----------------------------------------------------------------------------
def make_models():
    models = {
        "Ridge": RidgeCV(alphas=np.logspace(-2, 4, 25)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                               n_jobs=-1, random_state=SEED),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.5, min_child_weight=3, n_jobs=-1,
                                         random_state=SEED, verbosity=0)
    except Exception as ex:                                   # e.g. missing libomp on macOS
        # Stop instead of substituting another model, so results are never saved under the wrong name.
        raise RuntimeError("XGBoost could not be loaded. On macOS run: brew install libomp "
                           "(and: pip install xgboost), then run this step again.") from ex
    models["SVR"] = SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")
    return models


def mean_model():
    return DummyRegressor(strategy="mean")


# ----------------------------------------------------------------------------
# 4. Pipeline pieces
# ----------------------------------------------------------------------------
class BlockWeight(BaseEstimator, TransformerMixin):
    """After StandardScaler every column has variance 1, so a group's total variance
    equals its number of columns. Dividing each group by sqrt(its width) gives every
    group a total variance of 1, so 1,280 image columns cannot swamp ~33 vibration
    columns in distance- and variance-based methods (Ridge penalty, SVR kernel, PCA)."""

    def __init__(self, sizes):
        self.sizes = sizes

    def fit(self, X, y=None):
        if sum(self.sizes) != X.shape[1]:
            raise ValueError(f"block sizes {self.sizes} do not add up to {X.shape[1]} columns")
        self.weights_ = np.concatenate([np.full(s, 1.0 / np.sqrt(s)) for s in self.sizes])
        return self

    def transform(self, X):
        return X * self.weights_


class ElbowPCA(BaseEstimator, TransformerMixin):
    """PCA keeping the components up to the elbow (knee) of the cumulative
    explained-variance curve, at most max_components. The elbow is the point
    furthest above the straight line from the first to the last component."""

    def __init__(self, max_components=100, random_state=SEED):
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X, y=None):
        k_max = int(min(self.max_components, X.shape[0] - 1, X.shape[1]))
        full = PCA(n_components=k_max, random_state=self.random_state).fit(X)
        cum = np.cumsum(full.explained_variance_ratio_)
        if len(cum) < 3:
            self.k_ = len(cum)
        else:
            x = np.linspace(0, 1, len(cum))
            y_ = (cum - cum[0]) / max(cum[-1] - cum[0], 1e-12)
            self.k_ = int(np.argmax(y_ - x)) + 1
        self.explained_ = float(cum[self.k_ - 1])
        self.pca_ = PCA(n_components=self.k_, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def build_pipeline(model, sizes, pca=False):
    """median imputation -> StandardScaler -> BlockWeight (only if > 1 group) -> ElbowPCA (optional) -> model"""
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
             ("scale", StandardScaler())]
    if len(sizes) > 1:
        steps.append(("block", BlockWeight(sizes)))
    if pca:
        steps.append(("pca", ElbowPCA()))
    steps.append(("model", model))
    return Pipeline(steps)


def make_estimator(input_name, model_name, groups, models=None):
    """A fresh, unfitted estimator for one (input, model) pair."""
    names, pca = INPUTS[input_name]
    if input_name == "Mean only":
        return mean_model()
    models = models or make_models()
    sizes = [len(groups[g]) for g in names]
    return build_pipeline(clone(models[model_name]), sizes, pca)


def describe(groups=None):
    """Print the set-up (used by step 11 for its log)."""
    print("Inputs:")
    for k, (g, p) in INPUTS.items():
        n = sum(len(groups[x]) for x in g) if groups else "-"
        print(f"  {k:15s} groups={g or ['none']} pca={p}  columns={n}")
    print("Models: Mean only -> DummyRegressor(mean); others -> " + ", ".join(make_models()))


if __name__ == "__main__":
    describe()
