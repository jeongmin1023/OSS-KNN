from sklearn.datasets import load_wine
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import numpy

wine = load_wine()

X = wine.data
y = wine.target

#정규화
mean_X = X.mean(axis=0)
std_X = X.std(axis=0)
X_norm=((X-mean_X)/std_X)

X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y, test_size=0.2, random_state=1234
)

#최적의 k값 찾기
max_accuracy = 0
best_k = 0
for k in range(1,12,2):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    # 정확도를 계산한다.
    accuracy = metrics.accuracy_score(y_test, y_pred)
    print(k, accuracy)
    if accuracy > max_accuracy:
        best_k = k
        max_accuracy = accuracy

print(best_k)
print(max_accuracy)
    
