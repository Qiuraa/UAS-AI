import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# === 1. LOAD DATASET ===
df = pd.read_csv("dataset_klinik_1000.csv")
print("Kolom:", df.columns.tolist())
df.dropna(inplace=True)

# === 2. SPLIT DATA ===
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

# === 3. VEKTORISASI TEKS ===
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# === 4. TRAIN MODEL NAIVE BAYES ===
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# === 5. UJI AKURASI ===
y_pred = model.predict(X_test_vec)
print("Akurasi model:", accuracy_score(y_test, y_pred))

# === 6. SIMPAN MODEL DAN VECTORIZER ===
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n✅ Model dan Vectorizer berhasil disimpan!")
