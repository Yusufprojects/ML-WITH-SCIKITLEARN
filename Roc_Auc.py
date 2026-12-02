
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

y_proba = lr.predict_proba(X_test)

macro_auc = roc_auc_score(
    y_test,
    y_proba,
    average="macro",
    multi_class="ovr"
)

print("\nMacro ROC-AUC:", macro_auc)

y_test_bin = label_binarize(
    y_test,
    classes=[0, 1, 2]
)

fpr = {}
tpr = {}
class_auc = {}

for i in range(3):
    fpr[i], tpr[i], _ = roc_curve(
        y_test_bin[:, i],
        y_proba[:, i]
    )

    class_auc[i] = auc(fpr[i], tpr[i])


plt.figure(figsize=(10, 8))

class_names = iris.target_names

colors = ["blue", "red", "green"]
styles = ["-", "--", ":"]

for i in range(3):
    plt.plot(
        fpr[i],
        tpr[i],
        color=colors[i],
        linestyle=styles[i],
        linewidth=2.5,
        marker="o",
        markersize=5,
        label=f"{class_names[i]} (AUC = {class_auc[i]:.2f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    color="black",
    linestyle="--",
    label="Random Classifier"
)

plt.xlim(-0.02, 1.02)
plt.ylim(-0.02, 1.02)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multiclass ROC Curve - One-vs-Rest")

plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
