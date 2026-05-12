import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

def predict(predictor_list, data, initial):
    F_predict = initial
    for predictor in predictor_list:
        F_predict += lr*predictor.predict(data)
    return F_predict

data = fetch_california_housing()
X = data.data
Y = data.target

X_train, X_test,y_train, y_test = train_test_split(X,Y,test_size=0.2,random_state=0)

F_train = np.full_like(y_train, y_train.mean())
n=200
depth = 2
lr=0.05

Slearner = []

for i in range(n):
    residual = y_train - F_train
    Wlearner = DecisionTreeRegressor(max_depth = depth) #defalt mean square error
    Wlearner.fit(X_train,residual)

    update = Wlearner.predict(X_train)
    F_train = F_train + lr * update

    Slearner.append(Wlearner)

train_mse = np.mean((F_train - y_train)**2)

F_test = predict(Slearner, X_test, np.full_like(y_test, y_train.mean()))

test_mse = np.mean((F_test - y_test)**2)

print(f"train mse: {train_mse}\ntest_mse: {test_mse}")




