from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

wine = load_wine()

X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1234
)

print("전체 데이터 크기:", X.shape)
print("학습 데이터 크기:", X_train.shape)
print("테스트 데이터 크기:", X_test.shape)
