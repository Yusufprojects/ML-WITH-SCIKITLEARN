import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

df = pd.read_csv(r"amazon.csv")
df = df.dropna()

df = df[df["category"].str.contains("Computer", case=False, na=False)]


df["actual_price"] = df["actual_price"].astype(str).str.replace('₹', '').str.replace(',', '').str.strip().astype(float)

df["rating_count"] = df["rating_count"].astype(str).str.replace(',', '').str.strip().astype(float)

plt.figure(figsize=(10, 6))
sb.scatterplot(data=df, x="actual_price", y="rating_count", alpha=0.5, color="blue")

plt.xlabel("Actual Price")
plt.ylabel("Rating Count")
plt.title("Rating Count vs Actual Price (Computers)")
plt.tight_layout()
plt.show()


