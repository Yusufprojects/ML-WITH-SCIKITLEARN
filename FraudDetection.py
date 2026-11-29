import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. ADIM: Veriyi Yükleme ve İlk İnceleme (EDA)
# ==========================================
print("--- 1. ADIM: Veri Yükleniyor ---")
df = pd.read_csv('creditcard.csv')

print(f"Veri Seti Boyutu: {df.shape}")
print(f"Eksik Değer Sayısı: {df.isna().sum().sum()}")

fraud_ratio = (df['Class'].value_counts()[1] / len(df)) * 100
print(f"Dolandırıcılık Oranı: %{fraud_ratio:.3f}\n")

# Sınıf Dengesizliği Grafiği
plt.figure(figsize=(8, 5))
classes = ['Normal (0)', 'Fraud (1)']
counts = df['Class'].value_counts()

plt.bar(classes, counts, color=['#1f77b4', '#d62728'])
plt.title('Sınıf Dağılımı (Logaritmik Ölçek)')
plt.ylabel('İşlem Sayısı')
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# ==========================================
# 2. ADIM: Özellik Ön İşleme (Scaling) ve Veri Bölme
# ==========================================
print("--- 2. ADIM: Ön İşleme ve Stratified Split ---")

# Amount ve Time değişkenlerini aykırı değerlere dayanıklı RobustScaler ile ölçeklendiriyoruz
scaler = RobustScaler()
df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# Orijinal Amount ve Time sütunlarını inplace kullanmadan güvenli şekilde siliyoruz
df = df.drop(['Amount', 'Time'], axis=1)

# Girdi (X) ve Hedef Değişken (y) ayrımı
X = df.drop('Class', axis=1)
y = df['Class']

# Stratified Train-Test Split (%80 Eğitim, %20 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Eğitim Seti Boyutu: {X_train.shape}")
print(f"Test Seti Boyutu: {X_test.shape}\n")

# ==========================================
# 3. ADIM: Logistic Regression (Baseline Model)
# ==========================================
print("--- 3. ADIM: Logistic Regression Eğitimi ---")

# Sınıf ağırlığını 'balanced' yaparak azınlık sınıfına (Fraud) ceza puanı veriyoruz
log_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)

print("Logistic Regression Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred_log))
print("Karmaşıklık Matrisi (Confusion Matrix):")
print(confusion_matrix(y_test, y_pred_log))
print("-" * 50 + "\n")

# ==========================================
# 4. ADIM: Random Forest (Gelişmiş Ağaç Tabanlı Model)
# ==========================================
print("--- 4. ADIM: Random Forest Eğitimi ---")

rf_model = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("Random Forest Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred_rf))
print("Karmaşıklık Matrisi (Confusion Matrix):")
print(confusion_matrix(y_test, y_pred_rf))

# ==========================================
# 5. ADIM: Feature Importance (Öznitelik Önemi) Görselleştirme
# ==========================================
print("--- 5. ADIM: En Önemli Öznitelikler Çizdiriliyor ---")

# Modelin değişkenlere verdiği önem skorlarını alıyoruz
importances = rf_model.feature_importances_
feature_names = X.columns

# Skorları pandas Series haline getirip en önemli 10 değişkeni seçiyoruz
feature_importance_df = pd.Series(
    importances, index=feature_names
).sort_values(ascending=False)
top_10_features = feature_importance_df.head(10)

# Görselleştirme (Matplotlib)
plt.figure(figsize=(10, 6))
top_10_features.plot(kind='barh', color='#2ca02c')
plt.title('Random Forest - En Önemli 10 Öznitelik (Feature Importance)')
plt.xlabel('Önem Skoru')
plt.ylabel('Öznitelikler')
plt.gca().invert_yaxis()  # En yüksek skora sahip olanı en üste koyar
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()