import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

df = pd.read_csv("used_cars.csv")

df["price"] = df["price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
df["milage"] = df["milage"].str.replace(",", "", regex=False).str.replace("mi.", "", regex=False).astype(float)

X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

num_cols = ["model_year", "milage"]
ord_cols = ["accident", "clean_title"]
ohe_cols = ["brand", "fuel_type", "transmission"]

num_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

accident_categories = ["Missing", "At least 1 accident or damage reported", "None reported"]
clean_title_categories = ["Missing", "No", "Yes"]

ord_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("encoder", OrdinalEncoder(
        categories=[accident_categories, clean_title_categories],
        handle_unknown="use_encoded_value",  # Test setinde listede olmayan bir değer gelirse çökme, -1 ver
        unknown_value=-1
    ))
])

ohe_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",  # Test setinde hiç görülmemiş bir marka/vites gelirse tüm sütunlarına 0 bas
        sparse_output=False       # Çıktıyı okunabilir standart NumPy matrisi olarak ver
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, num_cols),
        ("ord", ord_pipeline, ord_cols),
        ("ohe", ohe_pipeline, ohe_cols)
    ],
    remainder="drop"  # Yüksek kardinaliteli 'model' ve karmaşık metin içeren 'engine' şimdilik dışarıda
)

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Orijinal Eğitim Seti Boyutu:", X_train.shape)
print("İşlenmiş Eğitim Seti Boyutu:", X_train_processed.shape)
print("İşlenmiş Test Seti Boyutu:  ", X_test_processed.shape)
print("Eğitim setinde kalan NaN sayısı:", np.isnan(X_train_processed).sum())
print("Test setinde kalan NaN sayısı:  ", np.isnan(X_test_processed).sum())