from sklearn.datasets import load_iris
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report
data = load_iris()
veri = data.data
columns = data.feature_names

hedef = data.target
df_hedef = pd.DataFrame(hedef, columns=["species"])

X = veri
y = hedef

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

knn = KNeighborsClassifier(n_neighbors=9)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
print(y_pred)
print(knn.score(X_test, y_test))
print(knn.score(X_train, y_train))

cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)
print(cr)