import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import pickle

data = pd.read_csv('diabetes.csv')
data.head()
print(data.head())
print(data.shape)
print(data.describe())
print(data['Outcome'].value_counts())
print(data.info())
print(data.groupby('Outcome').mean())

x = data.drop('Outcome', axis=1)
y = data['Outcome'] 

scaler = StandardScaler()
scaler.fit(x)
standardized_data = scaler.transform(x)
x = standardized_data
print(x)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, stratify=y, random_state=2)
print(x.shape, x_train.shape, x_test.shape)



xgboost_model = xgboost.XGBClassifier()
xgboost_model.get_params()
print(xgboost_model.get_params())



model = XGBClassifier(
    n_estimators=100, learning_rate=0.5, max_depth=22,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    gamma=1, reg_lambda=3, reg_alpha=0.1, scale_pos_weight=1.9,
    eval_metric="auc", early_stopping_rounds=10, random_state=42)
model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=False)
training_pred = model.predict(x_train)
training_accuracy = accuracy_score(training_pred, y_train)
print("Training data accuracy: ", training_accuracy)
testing_pred = model.predict(x_test)
testing_accuracy = accuracy_score(testing_pred, y_test)
print("Testing data accuracy: ", testing_accuracy)

pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(model, open('diabetes_model.pkl', 'wb'))

input_data = (3,158,76,36,245,31.6,0.851,28)
input_data_as_nparray = np.asarray(input_data)
reshaped_input_data = input_data_as_nparray.reshape(1,-1)
std_data = scaler.transform(reshaped_input_data)
prediction = model.predict(std_data)

if (prediction[0] == 1):
    print("You may have diabetes")
else:
    print("You are less likely to have diabetes")