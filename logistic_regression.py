from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

iris = load_iris()

data = iris.data
columns = iris.feature_names
goal = iris.target

X = data
y = goal

model = LogisticRegression()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

knn = KNeighborsClassifier(n_neighbors=5)

print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)

model = model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred)
print(model.score(X_test, y_test))

cm = confusion_matrix(y_test, y_pred)
print(cm)

cr = classification_report(y_test, y_pred)
print(cr)

model1 = LogisticRegression(C=0.01,max_iter=1000)
model2 = LogisticRegression(C=1,max_iter=1000)
model3 = LogisticRegression(C=1000,max_iter=1000)

model1 = model1.fit(X_train, y_train)
model2 = model2.fit(X_train, y_train)
model3 = model3.fit(X_train, y_train)

print(model1.score(X_test, y_test))
print(model2.score(X_test, y_test))
print(model3.score(X_test, y_test))

c_values = [0.01, 1, 100]
accuracy = [0.80, 0.9667, 1.00]

plt.plot(c_values, accuracy, marker="o")

plt.xscale("log")
plt.xlabel("C Parameter")
plt.ylabel("Accuracy")
plt.title("Logistic Regression - C vs Accuracy")

plt.ylim(0.7, 1.05)
plt.grid(True)

plt.show()