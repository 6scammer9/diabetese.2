import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture

FEATURE_NAMES = [
    "Age",
    "Gender",
    "BMI",
    "Blood_Pressure_Systolic",
    "Glucose_Level",
    "HbA1c",
    "Family_History",
    "Hypertension_Status",
]


def _as_dataframe(X):
    if isinstance(X, pd.DataFrame):
        return X[FEATURE_NAMES]
    return pd.DataFrame(np.asarray(X, dtype=float), columns=FEATURE_NAMES)


class FactorizedBayes(BaseEstimator, ClassifierMixin):
    """Generative classifier exploiting the dataset's conditional structure.

    Continuous features factorize into two nearly independent blocks per class:
      - (Age, BMI, Blood_Pressure_Systolic) with BP modeled conditionally on Age and BMI
      - (Glucose_Level, HbA1c) with Glucose modeled conditionally on HbA1c
    Student-t marginals/residuals resist extreme measurement outliers (such as
    Non-Diabetic rows with Glucose >= 220 or BP = 200), while a Gaussian mixture
    models the multimodal Non-Diabetic age distribution. Missing values are
    handled natively by omitting unobserved likelihood terms.
    """

    def __init__(
        self,
        age_k0=2,
        age_k1=1,
        use_bin=("Family_History", "Hypertension_Status"),
        min_df=2.5,
        max_df=50.0,
        n_init=5,
        random_state=42,
    ):
        self.age_k0 = age_k0
        self.age_k1 = age_k1
        self.use_bin = use_bin
        self.min_df = min_df
        self.max_df = max_df
        self.n_init = n_init
        self.random_state = random_state

    def _fit_t(self, values):
        df, loc, scale = stats.t.fit(values)
        df = float(np.clip(df, self.min_df, self.max_df))
        scale = float(max(scale, 1e-3))
        return (df, float(loc), scale)

    def fit(self, X, y):
        df = _as_dataframe(X)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.prior_ = [float(np.mean(y == 0)), float(np.mean(y == 1))]
        self.age_models_ = []
        self.bmi_params_ = []
        self.bp_reg_ = []
        self.bp_resid_ = []
        self.bp_marg_ = []
        self.hba1c_params_ = []
        self.glu_reg_ = []
        self.glu_resid_ = []
        self.glu_marg_ = []
        self.bin_p_ = {}

        for cls in (0, 1):
            sub = df.iloc[np.where(y == cls)[0]]
            k_age = self.age_k0 if cls == 0 else self.age_k1
            age_vals = sub["Age"].dropna().to_numpy(dtype=float)
            self.age_models_.append(
                GaussianMixture(
                    n_components=k_age,
                    n_init=self.n_init,
                    reg_covar=1e-2,
                    random_state=self.random_state,
                ).fit(age_vals.reshape(-1, 1))
            )

            bmi_vals = sub["BMI"].dropna().to_numpy(dtype=float)
            self.bmi_params_.append(self._fit_t(bmi_vals))

            bp_vals = sub["Blood_Pressure_Systolic"].dropna().to_numpy(dtype=float)
            self.bp_marg_.append(self._fit_t(bp_vals))
            sub_bp = sub[["Age", "BMI", "Blood_Pressure_Systolic"]].dropna()
            reg_bp = Ridge(alpha=1.0).fit(
                sub_bp[["Age", "BMI"]].to_numpy(dtype=float),
                sub_bp["Blood_Pressure_Systolic"].to_numpy(dtype=float),
            )
            resid_bp = (
                sub_bp["Blood_Pressure_Systolic"].to_numpy(dtype=float)
                - reg_bp.predict(sub_bp[["Age", "BMI"]].to_numpy(dtype=float))
            )
            self.bp_reg_.append(reg_bp)
            self.bp_resid_.append(self._fit_t(resid_bp))

            hba_vals = sub["HbA1c"].dropna().to_numpy(dtype=float)
            self.hba1c_params_.append(self._fit_t(hba_vals))

            glu_vals = sub["Glucose_Level"].dropna().to_numpy(dtype=float)
            self.glu_marg_.append(self._fit_t(glu_vals))
            sub_gh = sub[["HbA1c", "Glucose_Level"]].dropna()
            reg_gh = Ridge(alpha=0.1).fit(
                sub_gh[["HbA1c"]].to_numpy(dtype=float),
                sub_gh["Glucose_Level"].to_numpy(dtype=float),
            )
            resid_gh = (
                sub_gh["Glucose_Level"].to_numpy(dtype=float)
                - reg_gh.predict(sub_gh[["HbA1c"]].to_numpy(dtype=float))
            )
            self.glu_reg_.append(reg_gh)
            self.glu_resid_.append(self._fit_t(resid_gh))

        for col in self.use_bin:
            probs = []
            for cls in (0, 1):
                vals = df.iloc[np.where(y == cls)[0]][col].dropna().to_numpy(dtype=float)
                # Laplace smoothing prevents zero-probability logs.
                probs.append(float((vals.sum() + 1.0) / (len(vals) + 2.0)))
            self.bin_p_[col] = probs

        return self

    def predict_proba(self, X):
        df = _as_dataframe(X)
        age = df["Age"].to_numpy(dtype=float)
        bmi = df["BMI"].to_numpy(dtype=float)
        bp = df["Blood_Pressure_Systolic"].to_numpy(dtype=float)
        glu = df["Glucose_Level"].to_numpy(dtype=float)
        hba = df["HbA1c"].to_numpy(dtype=float)

        log_posts = []
        for cls in (0, 1):
            lp = np.full(len(df), np.log(self.prior_[cls]), dtype=float)

            ok = ~np.isnan(age)
            if ok.any():
                lp[ok] += self.age_models_[cls].score_samples(age[ok].reshape(-1, 1))

            ok = ~np.isnan(bmi)
            if ok.any():
                lp[ok] += stats.t.logpdf(bmi[ok], *self.bmi_params_[cls])

            ok_bp_cond = (~np.isnan(age)) & (~np.isnan(bmi)) & (~np.isnan(bp))
            if ok_bp_cond.any():
                pred_bp = self.bp_reg_[cls].predict(
                    np.column_stack([age[ok_bp_cond], bmi[ok_bp_cond]])
                )
                lp[ok_bp_cond] += stats.t.logpdf(
                    bp[ok_bp_cond] - pred_bp, *self.bp_resid_[cls]
                )
            ok_bp_only = (~ok_bp_cond) & (~np.isnan(bp))
            if ok_bp_only.any():
                lp[ok_bp_only] += stats.t.logpdf(bp[ok_bp_only], *self.bp_marg_[cls])

            ok = ~np.isnan(hba)
            if ok.any():
                lp[ok] += stats.t.logpdf(hba[ok], *self.hba1c_params_[cls])

            ok_gh = (~np.isnan(hba)) & (~np.isnan(glu))
            if ok_gh.any():
                pred_glu = self.glu_reg_[cls].predict(hba[ok_gh].reshape(-1, 1))
                lp[ok_gh] += stats.t.logpdf(glu[ok_gh] - pred_glu, *self.glu_resid_[cls])
            ok_glu_only = np.isnan(hba) & (~np.isnan(glu))
            if ok_glu_only.any():
                lp[ok_glu_only] += stats.t.logpdf(glu[ok_glu_only], *self.glu_marg_[cls])

            for col in self.use_bin:
                vals = df[col].to_numpy(dtype=float)
                ok = ~np.isnan(vals)
                if ok.any():
                    p = self.bin_p_[col][cls]
                    lp[ok] += vals[ok] * np.log(p) + (1.0 - vals[ok]) * np.log(1.0 - p)

            log_posts.append(lp)

        log_odds = np.clip(log_posts[1] - log_posts[0], -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-log_odds))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class WeightedEnsemble(BaseEstimator, ClassifierMixin):
    """Soft-voting probability ensemble over pre-fitted classifiers."""

    def __init__(self, estimators, weights=None):
        self.estimators = estimators
        self.weights = weights
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        for _, estimator in self.estimators:
            estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        weights = (
            np.ones(len(self.estimators), dtype=float)
            if self.weights is None
            else np.asarray(self.weights, dtype=float)
        )
        weights = weights / weights.sum()
        proba = np.zeros((len(X), 2), dtype=float)
        for weight, (_, estimator) in zip(weights, self.estimators):
            proba += weight * estimator.predict_proba(X)
        return proba

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
