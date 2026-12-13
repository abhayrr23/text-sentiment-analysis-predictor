"""
Train and compare sentiment classifiers (TF-IDF + ML models).

Run:
    python train.py                         # uses NLTK movie reviews (auto-download)
    python train.py --data data/IMDB.csv --text-col review --label-col sentiment

Outputs in results/: model.joblib, metrics.md, confusion_matrix.png,
                     model_comparison.png, top_words.png
"""
import argparse
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from data_loader import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
ap.add_argument("--text-col", default="text")
ap.add_argument("--label-col", default="label")
args = ap.parse_args()

df = load_dataset(args.data, args.text_col, args.label_col)
print(f"Dataset: {len(df)} reviews | positive: {df.label.mean():.1%}")

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])


def make_pipeline(model):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                               sublinear_tf=True, max_df=0.9)),
                     ("clf", model)])


models = {
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=3),
}

rows, fitted = [], {}
for name, model in models.items():
    pipe = make_pipeline(model)
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    rows.append((name, cv, accuracy_score(y_test, pred), f1_score(y_test, pred)))
    fitted[name] = pipe
    print(f"{name:20s} CV acc {cv:.3f} | test acc {rows[-1][2]:.3f} | F1 {rows[-1][3]:.3f}")

# Logistic Regression is the final model: strong results, interpretable, gives probabilities
final = fitted["Logistic Regression"]
pred = final.predict(X_test)
joblib.dump(final, "results/model.joblib")
print("\n" + classification_report(y_test, pred, target_names=["negative", "positive"]))

# --- metrics table
lines = ["| Model | 5-fold CV accuracy | Test accuracy | Test F1 |", "|---|---|---|---|"]
lines += [f"| {n} | {cv:.3f} | {a:.3f} | {f:.3f} |" for n, cv, a, f in rows]
open("results/metrics.md", "w").write("\n".join(lines) + "\n")

# --- model comparison chart
fig, ax = plt.subplots(figsize=(7, 4))
names = [r[0] for r in rows]
ax.bar(names, [r[2] for r in rows], color=["#999999", "#ff7f0e", "#2ca02c"])
ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test accuracy"); ax.set_title("Model comparison")
for i, r in enumerate(rows):
    ax.text(i, r[2] + 0.01, f"{r[2]:.1%}", ha="center")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("results/model_comparison.png", dpi=150); plt.close()

# --- confusion matrix
plt.figure(figsize=(4.5, 4))
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["negative", "positive"], yticklabels=["negative", "positive"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150); plt.close()

# --- most influential words
vec, clf = final.named_steps["tfidf"], final.named_steps["clf"]
words, coefs = np.array(vec.get_feature_names_out()), clf.coef_[0]
order = np.argsort(coefs)
top_neg, top_pos = order[:15], order[-15:]
plt.figure(figsize=(8, 6))
idx = np.concatenate([top_neg, top_pos])
plt.barh(words[idx], coefs[idx], color=["#d62728"] * 15 + ["#2ca02c"] * 15)
plt.title("Top words driving the prediction (Logistic Regression)")
plt.xlabel("Coefficient (negative <-> positive)")
plt.tight_layout(); plt.savefig("results/top_words.png", dpi=150); plt.close()
print("Saved model and charts to results/")
