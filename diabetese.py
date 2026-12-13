import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.metrics import (precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve,
                             precision_recall_curve, average_precision_score)
import pickle
from pathlib import Path

data = pd.read_csv(Path(__file__).resolve().parent / 'diabetes.csv')
data.head()
print(data.head())
print(data.shape)
print(data.describe())
print(data['Outcome'].value_counts())
print(data.info())
print(data.groupby('Outcome').mean())

x = data.drop('Outcome', axis=1)
y = data['Outcome']

x_train_full, x_test, y_train_full, y_test = train_test_split(
    x, y, test_size=0.3, stratify=y, random_state=2
)
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)
print("Train, validation, and test shapes:", x_train.shape, x_val.shape, x_test.shape)



xgboost_model = xgboost.XGBClassifier()
xgboost_model.get_params()
print(xgboost_model.get_params())



model = XGBClassifier(
    n_estimators=100, learning_rate=0.5, max_depth=22,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    gamma=1, reg_lambda=3, reg_alpha=0.1, scale_pos_weight=1.9,
    eval_metric="auc", early_stopping_rounds=10, random_state=42)
model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
training_pred = model.predict(x_train)
training_accuracy = accuracy_score(y_train, training_pred)
print("Training data accuracy: ", training_accuracy)
testing_pred = model.predict(x_test)
testing_accuracy = accuracy_score(y_test, testing_pred)
print("Testing data accuracy: ", testing_accuracy)
testing_probabilities = model.predict_proba(x_test)[:, 1]
print("Precision: ", precision_score(y_test, testing_pred, zero_division=0))
print("Recall: ", recall_score(y_test, testing_pred, zero_division=0))
print("F1 score: ", f1_score(y_test, testing_pred, zero_division=0))
print("ROC AUC: ", roc_auc_score(y_test, testing_probabilities))

pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(model, open('diabetes_model.pkl', 'wb'))

input_data = (3,158,76,36,245,31.6,0.851,28)
input_data_frame = pd.DataFrame([input_data], columns=x.columns)
std_data = scaler.transform(input_data_frame)
prediction = model.predict(std_data)

if (prediction[0] == 1):
    print("You may have diabetes")
else:
    print("You are less likely to have diabetes")