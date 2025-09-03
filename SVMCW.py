import numpy as np 
from sklearn.preprocessing import StandardScaler

class SVM: 
    def __init__(self, learning_rate = 0.0001, lambda_parameter = 0.01, n_iters = 1000):
        self.lr = learning_rate
        self.lam_para = lambda_parameter
        self.n_iters = n_iters
        self.weight = None 
        self.bias = None 

    def fit(self, x, y):
        n_samples, n_features = x.shape
        
        y_ = np.array(y)

        self.weight = np.zeros(n_features) 
        self.bias = 0

        for _ in range(self.n_iters):
            for index, x_i in enumerate(x):
                condition = y_[index] * (np.dot(x_i, self.weight) - self.bias) >= 1
                if condition: 
                    self.weight -= self.lr * (2 * self.lam_para * self.weight)
                else: 
                    self.weight -= self.lr * (2 * self.lam_para * self.weight - np.dot(x_i, y_[index]))
                    self.bias -= self.lr * y_[index]
                

    def predict(self, x):
        approximate = np.dot(x, self.weight) - self.bias
        return np.sign(approximate)
    
class OneVsRest:
    def __init__(self, **kwargs):
        # Store all binary SVM models for each class and use kwargs to store parameters like learning rate
        self.models = {}
        self.kwargs = kwargs
    
    def fit(self, x, y):
        # Get unique labels in dataset
        self.classes = np.unique(y)
        
        # Apply One vs Rest
        for cls in self.classes:
            y_binary = np.where(y == cls, 1, -1)

            # Create SVM model for given task and train
            model = SVM(**self.kwargs)
            model.fit(x, y_binary)

            self.models[cls] = model
    
    def predict(self, X):
        predictions = []
        
        for x in X:
            scores = {}

            # Score each class using the corresponding SVM
            for cls, model in self.models.items():
                # Score = (w · x - b)
                score = np.dot(x, model.weight) - model.bias
                scores[cls] = score

            # Choose the class with the highest score (most confident prediction)
            predicted_class = max(scores, key=scores.get)
            predictions.append(predicted_class)

        return np.array(predictions)
    
    
