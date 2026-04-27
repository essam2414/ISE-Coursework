"""
Ablation study on the TensorFlow dataset.

Configurations (each run 30 times with paired seeds 0..29):
  C1  RF + lemma + balanced + bigrams + 3000 features (full solution)
  C2  RF + balanced + bigrams + 3000 features        (no lemmatisation)
  C3  RF + lemma   + bigrams + 3000 features          (no balanced subsample)
  C4  RF + lemma   + balanced + unigrams + 3000 features (no bigrams)
  C5  RF + lemma   + balanced + bigrams + 1000 features  (baseline-size vocab)

Output: ../results/ablation_tensorflow.csv with one row per (config, run, metric).
"""
import os
import re
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_curve, auc)

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words("english"))
lemma = WordNetLemmatizer()


def remove_html(t):
    return re.sub(r"<.*?>", "", t)


def remove_emoji(t):
    pat = re.compile(
        "[" "\U0001F600-\U0001F64F" "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF" "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0" "\U000024C2-\U0001F251" "]+",
        flags=re.UNICODE)
    return pat.sub("", t)


def clean_basic(s):
    s = re.sub(r"[^A-Za-z0-9(),.!?'`]", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"['\"\\\\]", "", s)
    return s.strip().lower()


def clean_no_lemma(s):
    s = remove_html(s)
    s = remove_emoji(s)
    s = " ".join(w for w in s.split() if w not in stop_words)
    return clean_basic(s)


def clean_with_lemma(s):
    s = clean_no_lemma(s)
    return " ".join(lemma.lemmatize(lemma.lemmatize(w, pos="v"))
                    for w in s.split())


def load_tensorflow():
    df = pd.read_csv("datasets/tensorflow.csv")
    df = df.sample(frac=1, random_state=999)
    df["text"] = df.apply(
        lambda r: (r["Title"] + ". " + r["Body"]) if pd.notna(r["Body"])
        else r["Title"], axis=1)
    return df["text"].astype(str).values, df["class"].astype(int).values


def metrics(y_true, y_pred, prob_pos):
    p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f = f1_score(y_true, y_pred, average="macro", zero_division=0)
    fpr, tpr, _ = roc_curve(y_true, prob_pos, pos_label=1)
    a = auc(fpr, tpr)
    return p, r, f, a


def run_config(name, texts, y, *, lemma_on, balanced, ngram, max_feat,
               n_runs=30):
    cleaner = clean_with_lemma if lemma_on else clean_no_lemma
    cleaned = [cleaner(t) for t in texts]
    rows = []
    for seed in range(n_runs):
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.3, random_state=seed)
        Xtr_text = [cleaned[i] for i in tr]
        Xte_text = [cleaned[i] for i in te]
        ytr, yte = y[tr], y[te]

        vec = TfidfVectorizer(ngram_range=ngram, max_features=max_feat,
                              min_df=2)
        Xtr = vec.fit_transform(Xtr_text)
        Xte = vec.transform(Xte_text)

        clf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample" if balanced else None,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(Xtr, ytr)
        ypred = clf.predict(Xte)
        prob = clf.predict_proba(Xte)[:, 1]
        p, r, f, a = metrics(yte, ypred, prob)
        rows.append({"config": name, "run": seed, "Precision": p,
                     "Recall": r, "F1": f, "AUC": a})
        print(f"[{name}] run {seed:2d}/{n_runs - 1}  "
              f"P={p:.3f} R={r:.3f} F1={f:.3f} AUC={a:.3f}")
    return rows


def main():
    t0 = time.time()
    texts, y = load_tensorflow()
    print(f"Loaded {len(y)} TensorFlow reports, {y.sum()} positives "
          f"({y.mean() * 100:.2f} %).")

    configs = [
        # name, lemma, balanced, ngram, max_feat
        ("C1_full",          True,  True,  (1, 2), 3000),
        ("C2_no_lemma",      False, True,  (1, 2), 3000),
        ("C3_no_balanced",   True,  False, (1, 2), 3000),
        ("C4_unigrams_only", True,  True,  (1, 1), 3000),
        ("C5_vocab_1000",    True,  True,  (1, 2), 1000),
    ]

    all_rows = []
    for name, lemma_on, balanced, ngram, mf in configs:
        print(f"\n=== {name} (lemma={lemma_on} balanced={balanced} "
              f"ngram={ngram} max_feat={mf}) ===")
        all_rows.extend(run_config(name, texts, y,
                                   lemma_on=lemma_on, balanced=balanced,
                                   ngram=ngram, max_feat=mf))

    out = "../results/ablation_tensorflow.csv"
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"\nWrote {out}")
    print(f"Wall time: {time.time() - t0:.1f} s")

    # Summary
    df = pd.DataFrame(all_rows)
    print("\nSummary (means across 30 runs):")
    print(df.groupby("config")[["Precision", "Recall", "F1", "AUC"]].mean()
          .round(4))


if __name__ == "__main__":
    main()
