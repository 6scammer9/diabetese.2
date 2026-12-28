import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC
from tensorflow import keras
from xgboost import XGBClassifier

from model_utils import FEATURE_NAMES, FactorizedBayes, WeightedEnsemble


CONTINUOUS_FEATURES = [
    "Age",
    "BMI",
    "Blood_Pressure_Systolic",
    "Glucose_Level",
    "HbA1c",
]
BINARY_FEATURES = [
    "Gender",
    "Family_History",
    "Hypertension_Status",
]
# Gender shows near-zero correlation (0.003) and AUC (0.501) with Diabetes_Status.
SIGNAL_BINARY_FEATURES = [
    "Family_History",
    "Hypertension_Status",
]


def make_imputer(binary_cols=BINARY_FEATURES):
    return ColumnTransformer(
        [
            ("cont", SimpleImputer(strategy="median"), CONTINUOUS_FEATURES),
            ("bin", SimpleImputer(strategy="most_frequent"), list(binary_cols)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_mlp(n_features):
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(n_features,)),
            keras.layers.Dense(
                32,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(1e-2),
            ),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(
                16,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(1e-2),
            ),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    )
    return model


def build_lstm(n_features):
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(n_features, 1)),
            keras.layers.LSTM(32),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(
                16,
                activation="relu",
                kernel_regularizer=keras.regularizers.l2(1e-2),
            ),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    )
    return model


def fit_and_oof_keras(builder, x_train_df, y_train, cv, is_lstm=False, epochs=250):
    oof = np.zeros(len(x_train_df), dtype=float)
    best_epochs = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(x_train_df, y_train)):
        tf.keras.utils.set_random_seed(42 + fold_idx)
        imputer = make_imputer()
        x_tr = imputer.fit_transform(x_train_df.iloc[tr_idx])[FEATURE_NAMES]
        x_va = imputer.transform(x_train_df.iloc[va_idx])[FEATURE_NAMES]

        fold_scaler = StandardScaler()
        x_tr_s = fold_scaler.fit_transform(x_tr)
        x_va_s = fold_scaler.transform(x_va)
        if is_lstm:
            x_tr_s = x_tr_s.reshape(x_tr_s.shape[0], x_tr_s.shape[1], 1)
            x_va_s = x_va_s.reshape(x_va_s.shape[0], x_va_s.shape[1], 1)

        model = builder(len(FEATURE_NAMES))
        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            restore_best_weights=True,
        )
        history = model.fit(
            x_tr_s,
            y_train[tr_idx],
            batch_size=32,
            epochs=epochs,
            validation_data=(x_va_s, y_train[va_idx]),
            callbacks=[early_stopping],
            verbose=0,
        )
        best_epochs.append(int(np.argmin(history.history["val_loss"])) + 1)
        oof[va_idx] = model.predict(x_va_s, verbose=0).ravel()

    # Refit on 100% of training data using the median CV stopping epoch.
    refit_epochs = max(10, int(np.median(best_epochs)))
    tf.keras.utils.set_random_seed(42)
    full_imputer = make_imputer()
    x_full = full_imputer.fit_transform(x_train_df)[FEATURE_NAMES]
    full_scaler = StandardScaler()
    x_full_s = full_scaler.fit_transform(x_full)
    if is_lstm:
        x_full_s = x_full_s.reshape(x_full_s.shape[0], x_full_s.shape[1], 1)

    final_model = builder(len(FEATURE_NAMES))
    final_model.fit(
        x_full_s,
        y_train,
        batch_size=32,
        epochs=refit_epochs,
        verbose=0,
    )
    return final_model, full_scaler, oof


def get_oof_probabilities(estimator, x_train_df, y_train, cv):
    oof = np.zeros(len(x_train_df), dtype=float)
    for tr_idx, va_idx in cv.split(x_train_df, y_train):
        fold_model = clone(estimator)
        fold_model.fit(x_train_df.iloc[tr_idx], y_train[tr_idx])
        oof[va_idx] = fold_model.predict_proba(x_train_df.iloc[va_idx])[:, 1]
    return oof


def select_threshold_by_accuracy(y_true, probabilities):
    thresholds = np.round(np.arange(0.35, 0.651, 0.01), 2)
    best_threshold = 0.50
    best_acc = -1.0
    for threshold in thresholds:
        acc = accuracy_score(y_true, (probabilities >= threshold).astype(int))
        # Break ties in favor of the threshold closest to 0.50.
        if acc > best_acc or (
            acc == best_acc and abs(threshold - 0.50) < abs(best_threshold - 0.50)
        ):
            best_acc = acc
            best_threshold = float(threshold)
    return best_threshold


def main():
    random.seed(42)
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)

    project_dir = Path(__file__).resolve().parent
    data = pd.read_csv(project_dir / "diabetes_dataset Version 2.csv")
    data = data.drop_duplicates().dropna(subset=["Diabetes_Status"]).copy()
    data["Gender"] = data["Gender"].map({"Female": 0, "Male": 1})
    data["Family_History"] = data["Family_History"].map({"No": 0, "Yes": 1})
    data["Hypertension_Status"] = data["Hypertension_Status"].map({"No": 0, "Yes": 1})
    data["Diabetes_Status"] = data["Diabetes_Status"].map(
        {"Non-Diabetic": 0, "Diabetic": 1}
    )

    # Keep all 1,500 rows; missing feature values are imputed inside CV folds.
    features = data[FEATURE_NAMES]
    target = data["Diabetes_Status"].to_numpy(dtype=int)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Fixed MLP and LSTM (using all training rows via in-fold imputation).
    mlp_model, scaler, mlp_oof = fit_and_oof_keras(
        build_mlp, x_train, y_train, cv, is_lstm=False
    )
    lstm_model, _, lstm_oof = fit_and_oof_keras(
        build_lstm, x_train, y_train, cv, is_lstm=True
    )

    # 2. Tuned SVM pipeline (median/mode imputation, Gender dropped).
    svm_pipeline = Pipeline(
        [
            ("imp", make_imputer(SIGNAL_BINARY_FEATURES)),
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
        ]
    )
    svm_search = GridSearchCV(
        svm_pipeline,
        param_grid={
            "clf__C": [1, 5, 10, 20],
            "clf__gamma": ["scale", 0.1, 0.05, 0.02, 0.01],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    svm_search.fit(x_train, y_train)
    svm_model = svm_search.best_estimator_
    svm_oof = get_oof_probabilities(svm_model, x_train, y_train, cv)

    # 3. Tuned XGBoost using native missing-value handling and no skewed class weight.
    xgb_search = GridSearchCV(
        XGBClassifier(
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
        param_grid={
            "max_depth": [1, 2, 3],
            "learning_rate": [0.03, 0.05],
            "n_estimators": [200, 350],
            "min_child_weight": [3, 8],
            "reg_lambda": [1, 3],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    xgb_search.fit(x_train, y_train)
    xgb_model = xgb_search.best_estimator_
    xgb_oof = get_oof_probabilities(xgb_model, x_train, y_train, cv)

    # 4. Spline Logistic Regression (GAM) to capture U-shaped Age, BMI, and Glucose effects.
    spline_pipeline = Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [
                        (
                            "cont",
                            Pipeline(
                                [
                                    ("imp", SimpleImputer(strategy="median")),
                                    (
                                        "spline",
                                        SplineTransformer(
                                            knots="quantile",
                                            include_bias=False,
                                            extrapolation="linear",
                                        ),
                                    ),
                                ]
                            ),
                            CONTINUOUS_FEATURES,
                        ),
                        (
                            "bin",
                            SimpleImputer(strategy="most_frequent"),
                            SIGNAL_BINARY_FEATURES,
                        ),
                    ]
                ),
            ),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000)),
        ]
    )
    spline_search = GridSearchCV(
        spline_pipeline,
        param_grid={
            "features__cont__spline__n_knots": [4, 5, 6, 7],
            "features__cont__spline__degree": [2, 3],
            "clf__C": [0.05, 0.1, 0.2, 0.5, 1.0],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    spline_search.fit(x_train, y_train)
    spline_model = spline_search.best_estimator_
    spline_oof = get_oof_probabilities(spline_model, x_train, y_train, cv)

    # 5. Factorized Student-t / GMM Bayes classifier; pick age_k0 using CV log loss.
    best_fact_ll = float("inf")
    best_age_k0 = 2
    fact_oof = None
    for age_k0 in (2, 3):
        candidate = FactorizedBayes(age_k0=age_k0, age_k1=1, random_state=42)
        candidate_oof = get_oof_probabilities(candidate, x_train, y_train, cv)
        candidate_ll = log_loss(y_train, candidate_oof)
        if candidate_ll < best_fact_ll:
            best_fact_ll = candidate_ll
            best_age_k0 = age_k0
            fact_oof = candidate_oof
    fact_model = FactorizedBayes(age_k0=best_age_k0, age_k1=1, random_state=42).fit(
        x_train, y_train
    )

    # 6. Soft-voting ensemble combining complementary generative and additive models.
    ensemble_model = WeightedEnsemble(
        estimators=[
            ("FactorizedBayes", fact_model),
            ("SplineLogReg", spline_model),
        ],
        weights=[0.55, 0.45],
    )
    ensemble_oof = 0.55 * fact_oof + 0.45 * spline_oof

    # Evaluate using out-of-fold probabilities inside training data only.
    oof_probabilities = {
        "MLP": mlp_oof,
        "LSTM": lstm_oof,
        "SVM": svm_oof,
        "XGBClassifier": xgb_oof,
        "SplineLogReg": spline_oof,
        "FactorizedBayes": fact_oof,
        "Ensemble": ensemble_oof,
    }

    x_test_imputed = make_imputer().fit(x_train).transform(x_test)[FEATURE_NAMES]
    x_test_scaled = scaler.transform(x_test_imputed)
    x_test_lstm = x_test_scaled.reshape(x_test_scaled.shape[0], x_test_scaled.shape[1], 1)
    test_probabilities = {
        "MLP": mlp_model.predict(x_test_scaled, verbose=0).ravel(),
        "LSTM": lstm_model.predict(x_test_lstm, verbose=0).ravel(),
        "SVM": svm_model.predict_proba(x_test)[:, 1],
        "XGBClassifier": xgb_model.predict_proba(x_test)[:, 1],
        "SplineLogReg": spline_model.predict_proba(x_test)[:, 1],
        "FactorizedBayes": fact_model.predict_proba(x_test)[:, 1],
        "Ensemble": ensemble_model.predict_proba(x_test)[:, 1],
    }

    selected_thresholds = {}
    cv_summary = []
    test_summary = []
    cv_auc = {}
    for name, oof_prob in oof_probabilities.items():
        threshold = select_threshold_by_accuracy(y_train, oof_prob)
        selected_thresholds[name] = threshold
        oof_pred = (oof_prob >= threshold).astype(int)
        auc = roc_auc_score(y_train, oof_prob)
        cv_auc[name] = auc
        cv_summary.append(
            {
                "Model": name,
                "CV_Acc": accuracy_score(y_train, oof_pred),
                "CV_F1": f1_score(y_train, oof_pred, zero_division=0),
                "CV_AUC": auc,
                "CV_LogLoss": log_loss(y_train, np.clip(oof_prob, 1e-6, 1 - 1e-6)),
                "Thr": threshold,
            }
        )

        test_prob = test_probabilities[name]
        test_pred = (test_prob >= threshold).astype(int)
        test_summary.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, test_pred),
                "Precision": precision_score(y_test, test_pred, zero_division=0),
                "Recall": recall_score(y_test, test_pred, zero_division=0),
                "F1": f1_score(y_test, test_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, test_prob),
                "LogLoss": log_loss(y_test, np.clip(test_prob, 1e-6, 1 - 1e-6)),
            }
        )

    print(f"Training rows: {len(x_train)} | Held-out test rows: {len(x_test)}")
    print(f"Best SVM params: {svm_search.best_params_}")
    print(f"Best XGB params: {xgb_search.best_params_}")
    print(f"Best SplineLogReg params: {spline_search.best_params_}")
    print(f"Best FactorizedBayes age_k0: {best_age_k0}")
    print("\n5-fold out-of-fold CV metrics (training set only):")
    print(pd.DataFrame(cv_summary).to_string(index=False, float_format="{:.4f}".format))
    print("\nHeld-out test set metrics:")
    print(
        pd.DataFrame(test_summary).to_string(index=False, float_format="{:.4f}".format)
    )

    # Save all trained models, the scaler, and CV-selected best model details.
    mlp_model.save(project_dir / "mlp.keras")
    lstm_model.save(project_dir / "lstm.keras")
    with open(project_dir / "svm.pkl", "wb") as model_file:
        pickle.dump(svm_model, model_file)
    with open(project_dir / "xgb.pkl", "wb") as model_file:
        pickle.dump(xgb_model, model_file)
    with open(project_dir / "spline_lr.pkl", "wb") as model_file:
        pickle.dump(spline_model, model_file)
    with open(project_dir / "factorized_bayes.pkl", "wb") as model_file:
        pickle.dump(fact_model, model_file)
    with open(project_dir / "ensemble.pkl", "wb") as model_file:
        pickle.dump(ensemble_model, model_file)
    with open(project_dir / "scaler.pkl", "wb") as scaler_file:
        pickle.dump(scaler, scaler_file)

    best_model_name = max(cv_auc, key=cv_auc.get)
    best_model_details = {
        "name": best_model_name,
        "threshold": selected_thresholds[best_model_name],
    }
    with open(project_dir / "best_model.json", "w", encoding="utf-8") as model_file:
        json.dump(best_model_details, model_file, indent=2)
    print(
        f"\nBest model by 5-fold CV ROC-AUC: {best_model_name} "
        f"(threshold={best_model_details['threshold']:.2f})"
    )


if __name__ == "__main__":
    main()
