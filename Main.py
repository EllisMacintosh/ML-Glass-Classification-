import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score
from NBCW import NB
from KNNCW import KNN
from SVMCW import SVM
from SVMCW import OneVsRest
from DTCW import TreeNode

svm = OneVsRest(learning_rate = 0.0001, lambda_parameter = 0.01, n_iters= 1000)


df = pd.read_csv("glass.data", header=None)

x = df.drop(columns=10)
y = df[10]

student_id = 39038845

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state=student_id)

scaler = StandardScaler()
x_train_scaler = scaler.fit_transform(x_train)
x_test_scaler = scaler.transform(x_test)


def evaluate_model(y_true, y_pred, model_name="Model", train_time=None, test_time=None):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Calculate accuracy
    accuracy = np.sum(y_pred == y_true) / len(y_true)
    print(f"\n--- {model_name} Results ---")
    print(f"Accuracy: {accuracy:.4f}")

    # Print training and testing times
    if train_time is not None:
        print(f"Training time: {train_time:.6f} seconds")
    if test_time is not None:
        print(f"Testing time: {test_time:.6f} seconds")

    return confusion_matrix(y_true, y_pred)  # Return confusion matrix

# Create plot for confusion matricies
fig, axes = plt.subplots(2, 2, figsize=(12, 12))
axes = axes.flatten()

conf_matrices = []
model_names = ['KNN', 'Naive Bayes', 'SVM', 'Decision Tree']

knn = KNN(k=5)

start_train = time.time()
knn.fit(x_train_scaler, y_train)
end_train = time.time()

start_test = time.time()
y_pred_knn = knn.predict(x_test_scaler)
end_test = time.time()

cm_knn = evaluate_model(y_test, y_pred_knn, model_name="KNN", train_time=end_train - start_train, test_time=end_test - start_test)

nb = NB()

start_train = time.time()
nb.fit(x_train_scaler, y_train)
end_train = time.time()

start_test = time.time()
y_pred_nb = nb.predict(x_test_scaler)
end_test = time.time()

cm_nb = evaluate_model(y_test, y_pred_nb, model_name="Naive Bayes", train_time=end_train - start_train, test_time=end_test - start_test)

start_train = time.time()
svm.fit(x_train_scaler, y_train)
end_train = time.time()

start_test = time.time()
y_pred_svm = svm.predict(x_test_scaler)
end_test = time.time()

cm_svm = evaluate_model(y_test, y_pred_svm, model_name="SVM", train_time=end_train - start_train, test_time=end_test - start_test)

dt = TreeNode()

start_train = time.time()
y_pred_dt = dt.run_tree(x_train_scaler, y_train.values, x_test_scaler, max_depth = 3)

end_train = time.time()


cm_dt = evaluate_model(y_test, y_pred_dt, model_name="Decision Tree", train_time=end_train - start_train, test_time = end_test - start_test)

conf_matrices = [cm_knn, cm_nb, cm_svm, cm_dt]
model_names = ['KNN', 'Naive Bayes', 'SVM', 'Decision Tree']

for i, cm in enumerate(conf_matrices):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=axes[i], cmap='viridis')  
    axes[i].set_title(f"{model_names[i]} Confusion Matrix")


plt.tight_layout()
plt.show()