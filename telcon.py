import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Veri Yükleme ve Temel Hazırlık
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

X = df.drop(["customerID", "Churn"], axis=1)
y = df["Churn"].map({"Yes": 1, "No": 0})

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=11)

# Sütun bazlı atamalarda uyarı almamak için kopya oluşturma
x_train = x_train.copy()
x_test = x_test.copy()

num_cols = x_train.select_dtypes(include=['number']).columns
cat_cols = x_train.select_dtypes(exclude=['number']).columns

# 2. Eksik Değerlerin Manuel Doldurulması (SimpleImputer)
num_imputer = SimpleImputer(missing_values=np.nan, strategy='median')
x_train[num_cols] = num_imputer.fit_transform(x_train[num_cols])
x_test[num_cols] = num_imputer.transform(x_test[num_cols])

cat_imputer = SimpleImputer(missing_values=np.nan, strategy='most_frequent')
x_train[cat_cols] = cat_imputer.fit_transform(x_train[cat_cols])
x_test[cat_cols] = cat_imputer.transform(x_test[cat_cols])

# 3. Ölçeklendirme ve One-Hot Encoding (make_column_transformer)
preprocessor = make_column_transformer(
    (StandardScaler(), num_cols),
    (OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
)

x_train_hazir = preprocessor.fit_transform(x_train)
x_test_hazir = preprocessor.transform(x_test)

print(f"Dönüşüm öncesi sütun sayısı: {x_train.shape[1]}")
print(f"Dönüşüm sonrası sütun sayısı: {x_train_hazir.shape[1]}\n")

# 4. Modellerin Doğrudan Eğitilmesi ve Test Edilmesi
# --- KNN Classifier ---
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train_hazir, y_train)
y_pred_knn = knn.predict(x_test_hazir)

print("=== KNN CLASSIFIER SONUÇLARI ===")
print(f"Train Accuracy: {knn.score(x_train_hazir, y_train):.4f}")
print(f"Test Accuracy:  {knn.score(x_test_hazir, y_test):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))
print("\nClassification Report:\n", classification_report(y_test, y_pred_knn))

print("-" * 45)

# --- Decision Tree Classifier ---
dt = DecisionTreeClassifier(random_state=11)
dt.fit(x_train_hazir, y_train)
y_pred_dt = dt.predict(x_test_hazir)

print("=== DECISION TREE CLASSIFIER SONUÇLARI ===")
print(f"Train Accuracy: {dt.score(x_train_hazir, y_train):.4f}")
print(f"Test Accuracy:  {dt.score(x_test_hazir, y_test):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))
print("\nClassification Report:\n", classification_report(y_test, y_pred_dt))