import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, classification_report

data = load_iris()
veri = data.data
columns = data.feature_names

hedef = data.target
df_hedef = pd.DataFrame(hedef, columns=["species"])

X = veri
y = hedef

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)
scaler = StandardScaler()
scaler.fit(X_train)

X_trained_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_trained_scaled, y_train)
y_pred = model.predict(X_test_scaled)
#print(model.score(X_test_scaled, y_test))

model2 = GaussianNB()
model2.fit(X_train, y_train)
y2_pred = model2.predict(X_test)
#print(model2.score(X_test, y_test))

model3 = GaussianNB()
model3.fit(X_trained_scaled, y_train)
y3_pred = model3.predict(X_test_scaled)
#print(model3.score(X_test_scaled, y_test))

print(classification_report(y_test, y2_pred))