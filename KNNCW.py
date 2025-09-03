import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) **2))

class KNN: 
    def __init__(self, k=3):
        self.k = k

    def fit(self, x_train, y_train):
        self.x_train = x_train 
        self.y_train = y_train
    
    def predict(self, x_test):
        predictions = []
        for x in x_test:
            #Compute distances
            distances = [euclidean_distance(x, x_train) for x_train in self.x_train]
            #find indicies of knn
            k_indices = np.argpartition(distances, self.k)[:self.k]
            # Get labels of k nearest neighbors
            k_labels = [self.y_train.iloc[i] for i in k_indices]

            #find most common label/ label with highest count
            label_counts = {}
            for label in k_labels:
                if label not in label_counts:
                    label_counts[label] = 1
                else:
                    label_counts[label] += 1

            most_common_label = max(label_counts, key=label_counts.get)
            predictions.append(most_common_label)
            
        return predictions