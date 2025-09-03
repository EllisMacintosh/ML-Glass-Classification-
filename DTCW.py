import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# class for single representation of one node
class TreeNode:
    def __init__(self, label=None, feature_idx=None, threshold=None, left_branch=None, right_branch=None):
        self.label = label                  
        self.feature_idx = feature_idx      
        self.threshold = threshold          
        self.left = left_branch             
        self.right = right_branch           

    # Calcs impurity for label set
    def compute_gini(self, labels):
        if len(labels) == 0:
            return 0

        values, counts = np.unique(labels, return_counts=True)
        gini = 1.0

        for count in counts:
            prob = count / len(labels)
            gini -= prob ** 2

        return gini

    # Calcs change  of impurity 
    def impurity_reduction(self, original_labels, left_labels, right_labels):
        total = len(original_labels)
        gini_parent = self.compute_gini(original_labels)
        gini_left = self.compute_gini(left_labels)
        gini_right = self.compute_gini(right_labels)

        weighted_impurity = (len(left_labels) / total) * gini_left + (len(right_labels) / total) * gini_right
        return gini_parent - weighted_impurity

    # Finds best threshold and split
    def find_best_split(self, features, labels):
        best_feat = None
        best_thresh = None
        best_gain = -1  # maxmise gain

        n_features = features.shape[1]

        for idx in range(n_features):
            column = features[:, idx]
            unique_vals = np.unique(column)

            # Try different mipoints between sets
            for i in range(len(unique_vals) - 1):
                midpoint = (unique_vals[i] + unique_vals[i + 1]) / 2

                left_mask = column <= midpoint
                right_mask = column > midpoint

                left_labels = labels[left_mask]
                right_labels = labels[right_mask]

                gain = self.impurity_reduction(labels, left_labels, right_labels)

                if gain > best_gain:
                    best_gain = gain
                    best_feat = idx
                    best_thresh = midpoint

        return best_feat, best_thresh

    # Recursively build tree
    def train_tree(self, X, y, depth=0, max_depth=None):
        # if all label same return leaf 
        if len(np.unique(y)) == 1:
            return TreeNode(label=y[0])

        # If reached max depth stop
        if max_depth is not None and depth == max_depth:
            majority = np.bincount(y.astype(int)).argmax()
            return TreeNode(label=majority)

        # Find best split
        best_feat, best_thresh = self.find_best_split(X, y)

        # If not valid split found make it a leaf
        if best_feat is None:
            majority = np.bincount(y.astype(int)).argmax()
            return TreeNode(label=majority)

        # Split dataset
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = X[:, best_feat] > best_thresh

        left_branch = self.train_tree(X[left_mask], y[left_mask], depth + 1, max_depth)
        right_branch = self.train_tree(X[right_mask], y[right_mask], depth + 1, max_depth)

        return TreeNode(feature_idx=best_feat, threshold=best_thresh, left_branch=left_branch, right_branch=right_branch)

    # Predict class for data
    def predict_batch(self, root, X_test):
        predictions = []

        for instance in X_test:
            current = root
            while current.left is not None and current.right is not None:
                if instance[current.feature_idx] <= current.threshold:
                    current = current.left
                else:
                    current = current.right
            predictions.append(current.label)
        return predictions
    

    # Train tree and return predictions
    def run_tree(self, X_train, y_train, X_test, max_depth=None):
        root = self.train_tree(X_train, y_train, max_depth=max_depth)
        return self.predict_batch(root, X_test)
    
    

