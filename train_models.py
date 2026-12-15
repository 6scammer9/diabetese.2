import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tensorflow import keras
from xgboost import XGBClassifier


# Set random seeds for repeatable splits and model initialization.
random.seed(42)
np.random.seed(42)
tf.keras.utils.set_random_seed(42)

# Load the supplied dataset, remove unusable rows, and map its text values.
project_dir = Path(__file__).resolve().parent
data = pd.read_csv(project_dir / "diabetes_dataset Version 2.csv")
data = data.drop_duplicates().dropna().copy()
data["Gender"] = data["Gender"].map({"Female": 0, "Male": 1})
data["Family_History"] = data["Family_History"].map({"No": 0, "Yes": 1})
data["Hypertension_Status"] = data["Hypertension_Status"].map(
    {"No": 0, "Yes": 1}
)
data["Diabetes_Status"] = data["Diabetes_Status"].map(
    {"Non-Diabetic": 0, "Diabetic": 1}
)

# Split into stratified 64% training, 16% validation, and 20% test sets.
feature_names = list(data.columns[:-1])
target_name = data.columns[-1]
features = data[feature_names]
target = data[target_name]
x_train_validation, x_test, y_train_validation, y_test = train_test_split(
    features,
    target,
    test_size=0.20,
    random_state=42,
    stratify=target,
)
x_train, x_validation, y_train, y_validation = train_test_split(
    x_train_validation,
    y_train_validation,
    test_size=0.20,
    random_state=42,
    stratify=y_train_validation,
)

# Fit the scaler only on the training DataFrame.
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_validation = scaler.transform(x_validation)
x_test = scaler.transform(x_test)

# Build and train the multilayer perceptron with validation-based early stopping.
mlp = keras.Sequential(
    [
        keras.layers.Input(shape=(x_train.shape[1],)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid"),
    ]
)
mlp.compile(
    loss="binary_crossentropy",
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
)
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True,
)
mlp.fit(
    x_train,
    y_train,
    batch_size=32,
    epochs=200,
    validation_data=(x_validation, y_validation),
    callbacks=[early_stopping],
    verbose=0,
)

# Build and train the LSTM using the required feature-sequence shape.
x_train_lstm = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
x_validation_lstm = x_validation.reshape(
    x_validation.shape[0], x_validation.shape[1], 1
)
x_test_lstm = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)
lstm = keras.Sequential(
    [
        keras.layers.Input(shape=(x_train.shape[1], 1)),
        keras.layers.LSTM(64),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ]
)
lstm.compile(
    loss="binary_crossentropy",
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
)
lstm.fit(
    x_train_lstm,
    y_train,
    batch_size=32,
    epochs=200,
    validation_data=(x_validation_lstm, y_validation),
    callbacks=[early_stopping],
    verbose=0,
)

# Tune the SVM with training data only, then evaluate its chosen model on validation.
svm_search = GridSearchCV(
    SVC(kernel="rbf", probability=True, random_state=42),
    param_grid={
        "C": [0.1, 1, 10],
        "gamma": ["scale", 0.1, 0.01],
    },
    cv=5,
    scoring="roc_auc",
)
svm_search.fit(x_train, y_train)
svm_model = svm_search.best_estimator_

# Train XGBoost with the settings from the existing training script.
xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.5,
    max_depth=22,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=1,
    reg_lambda=3,
    reg_alpha=0.1,
    scale_pos_weight=1.9,
    eval_metric="auc",
    early_stopping_rounds=10,
    random_state=42,
)
xgb_model.fit(
    x_train,
    y_train,
    eval_set=[(x_validation, y_validation)],
    verbose=False,
)

# Collect validation and test probabilities without using test data for tuning.
validation_probabilities = {
    "MLP": mlp.predict(x_validation, verbose=0).ravel(),
    "LSTM": lstm.predict(x_validation_lstm, verbose=0).ravel(),
    "SVM": svm_model.predict_proba(x_validation)[:, 1],
    "XGBClassifier": xgb_model.predict_proba(x_validation)[:, 1],
}
test_probabilities = {
    "MLP": mlp.predict(x_test, verbose=0).ravel(),
    "LSTM": lstm.predict(x_test_lstm, verbose=0).ravel(),
    "SVM": svm_model.predict_proba(x_test)[:, 1],
    "XGBClassifier": xgb_model.predict_proba(x_test)[:, 1],
}

# Choose each decision threshold using validation F1 only.
thresholds = np.round(np.arange(0.30, 0.701, 0.01), 2)
selected_thresholds = {}
validation_f1 = {}
for name, probabilities in validation_probabilities.items():
    selected_threshold = thresholds[0]
    selected_f1 = -1.0
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_validation, predictions, zero_division=0)
        if score > selected_f1:
            selected_threshold = threshold
            selected_f1 = score
    selected_thresholds[name] = float(selected_threshold)
    validation_f1[name] = float(selected_f1)

# Compare all models on the held-out test set using their selected thresholds.
test_metrics = []
for name, probabilities in test_probabilities.items():
    predictions = (probabilities >= selected_thresholds[name]).astype(int)
    test_metrics.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        }
    )
print(pd.DataFrame(test_metrics).to_string(index=False, float_format="{:.3f}".format))

# Save all trained models, the scaler, and validation-selected best model details.
mlp.save(project_dir / "mlp.keras")
lstm.save(project_dir / "lstm.keras")
with open(project_dir / "svm.pkl", "wb") as model_file:
    pickle.dump(svm_model, model_file)
with open(project_dir / "xgb.pkl", "wb") as model_file:
    pickle.dump(xgb_model, model_file)
with open(project_dir / "scaler.pkl", "wb") as scaler_file:
    pickle.dump(scaler, scaler_file)

best_model_name = max(validation_f1, key=validation_f1.get)
best_model_details = {
    "name": best_model_name,
    "threshold": selected_thresholds[best_model_name],
}
with open(project_dir / "best_model.json", "w", encoding="utf-8") as model_file:
    json.dump(best_model_details, model_file, indent=2)
print(f"Best model by validation F1: {best_model_name}")
