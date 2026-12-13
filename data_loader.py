"""Load text + label data, either from your own CSV or from NLTK's movie reviews."""
import re
import pandas as pd


def clean_text(text):
    """Lowercase, strip HTML and punctuation. Stop words are kept on purpose,
    because words like 'not' and 'no' flip the meaning of a sentence."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)          # remove HTML tags
    text = re.sub(r"[^a-z' ]", " ", text)         # keep letters and apostrophes
    return re.sub(r"\s+", " ", text).strip()


def load_dataset(csv_path=None, text_col="text", label_col="label"):
    """
    csv_path given   -> read your CSV (e.g. the IMDB 50K reviews from Kaggle).
                        Labels may be 'positive'/'negative' or 1/0.
    csv_path omitted -> download NLTK movie_reviews (2,000 labelled reviews).
    Returns a DataFrame with columns: text, label (1 = positive, 0 = negative).
    """
    if csv_path:
        df = pd.read_csv(csv_path)[[text_col, label_col]].dropna()
        df.columns = ["text", "label"]
        if df["label"].dtype == object:
            df["label"] = df["label"].str.lower().map({"positive": 1, "negative": 0, "pos": 1, "neg": 0})
        df = df.dropna(subset=["label"])
        df["label"] = df["label"].astype(int)
    else:
        import nltk
        nltk.download("movie_reviews", quiet=True)
        from nltk.corpus import movie_reviews
        rows = [(movie_reviews.raw(f), 1 if cat == "pos" else 0)
                for cat in movie_reviews.categories() for f in movie_reviews.fileids(cat)]
        df = pd.DataFrame(rows, columns=["text", "label"])
    df["clean_text"] = df["text"].apply(clean_text)
    return df.drop_duplicates(subset="clean_text").reset_index(drop=True)
