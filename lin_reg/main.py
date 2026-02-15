import numpy as np


def forward_pass(X, w):
    return np.dot(X, w)

def loss_function(y_pred, y_true):
    return np.mean((y_pred-y_true)**2)

def compute_gradient(X, y_pred, y_true):
    error = y_pred - y_true
    feature_contributions = np.dot(np.transpose(X), error)
    return (2 / len(y_true)) * feature_contributions

def train(X, w, y, learning_rate = 0.01, epoch=20):
    for i in range(epoch):
        prediction = forward_pass(X, w)
        loss = loss_function(prediction, y)
        gradient = compute_gradient(X, prediction, y)
        
        w -= learning_rate * gradient
        print(f"Epoch {i+1}, Loss: {loss}, Weights: {w}")

if __name__ == "__main__":
    X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    w = np.array([0.0, 0.0])  
    y = np.array([5, 7, 9, 11])
        
    train(X, w, y)