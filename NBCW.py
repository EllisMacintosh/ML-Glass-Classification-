import numpy as np 

class NB:
    def fit(self, x, y):
        n_samples, n_features = x.shape
        self._classes = np.unique(y)
        n_classes = len(self._classes)

        # calc mean, variance and prior for each class 
        self._mean = np.zeros((n_classes, n_features), dtype=np.float64)
        self._variance = np.zeros((n_classes, n_features), dtype=np.float64)
        self._prior = np.zeros(n_classes, dtype=np.float64)

        for idx, c in enumerate(self._classes):
            X_c = x[y==c]
            self._mean[idx, :] = X_c.mean(axis=0)
            self._variance[idx, :] = np.var(X_c, axis=0)
            self._prior[idx] = X_c.shape[0] / float(n_samples)


    def predict(self, x):
        y_pred = [self._predict(sample) for sample in x]
        return np.array(y_pred)

    def _predict(self, x):
        posteriors = []
        # calc posterior probability for each class
        for idx, c in enumerate(self._classes):
            prior = np.log(self._prior[idx])
            class_conditional = np.sum(np.log(np.clip(self._pdf(idx, x), 1e-10, None)))
            posterior = prior + class_conditional
            posteriors.append(posterior)

        return self._classes[np.argmax(posteriors)]
    
    def _pdf(self, class_idx, x):
        mean = self._mean[class_idx]
        variance = self._variance[class_idx]

        variance = np.where(variance == 0, 1e-9, variance)
        numerator = np.exp(-(x - mean)**2 / (2 * variance)) 
        denominator = np.sqrt(2 * np.pi * variance)  

        return numerator / denominator
