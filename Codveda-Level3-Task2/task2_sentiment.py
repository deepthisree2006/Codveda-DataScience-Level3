import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Load Dataset
df = pd.read_csv("data/sentiment.csv")

print("="*50)
print("Dataset Shape")
print(df.shape)

print("\nFirst 5 Rows")
print(df.head())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna()
# ==========================
# Sentiment Distribution
# ==========================

plt.figure(figsize=(10,6))

df["Sentiment"].value_counts().head(10).sort_values().plot(kind="barh")

plt.title("Top 10 Sentiments")
plt.xlabel("Count")
plt.ylabel("Sentiment")

plt.tight_layout()

plt.savefig("output/sentiment_distribution.png")

plt.show()
plt.close()
# ==========================
# Word Cloud
# ==========================

text = " ".join(df["Text"].astype(str))

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(text)

plt.figure(figsize=(12,6))

plt.imshow(wordcloud, interpolation="bilinear")

plt.axis("off")

plt.title("Word Cloud")

plt.tight_layout()

plt.savefig("output/wordcloud.png")

plt.show()
# ==========================
# Text Classification Model
# ==========================

# Keep only Top 5 Sentiment Classes
top5 = df["Sentiment"].value_counts().head(5).index
df = df[df["Sentiment"].isin(top5)]

X = df["Text"].astype(str)
y = df["Sentiment"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X = vectorizer.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Logistic Regression Model
model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL RESULTS")
print("=" * 50)
print(f"Accuracy : {accuracy:.4f}")

# Save Accuracy
with open("output/accuracy.txt", "w") as f:
    f.write(f"Accuracy : {accuracy:.4f}")

# Classification Report
report = classification_report(y_test, y_pred)

print("\nClassification Report\n")
print(report)

with open("output/classification_report.txt", "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=top5)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=top5
)

fig, ax = plt.subplots(figsize=(8, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    xticks_rotation=45
)

plt.title("Confusion Matrix")
plt.tight_layout()

plt.savefig("output/confusion_matrix.png", dpi=300)

plt.show()

print("\n" + "=" * 50)
print("PROJECT COMPLETED SUCCESSFULLY")
print("Outputs saved in the output folder.")
print("=" * 50)