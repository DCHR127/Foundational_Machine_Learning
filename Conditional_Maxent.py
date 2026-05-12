import numpy as np

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


data = load_digits
X=data.data
Y=data.target

X_train, X_test, y_train, y_test = train_test_split(X,Y,test_size=0.2,random_state=0)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

def softmax(z):
    #z = z - np.max(z)
    exp_z = np.exp(z)
    return exp_z/np.sum(exp_z)


def sigmoid(z):
    return 1/(1+np.exp(-z))

def predict_proba(x,w):
    z=np.dot(w,x)
    return sigmoid(z)

