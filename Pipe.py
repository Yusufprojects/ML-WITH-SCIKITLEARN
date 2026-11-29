from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
import pandas as pd

data = load_iris()

veri = data.data

hedef = data.target
df_hedef = pd.DataFrame(hedef, columns=["species"])

X = veri
y = hedef
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
print(pipeline.fit(X_train, y_train))
print(pipeline.score(X_test, y_test))

cvs = cross_val_score(pipeline, X, y, cv=5)
print(cvs)