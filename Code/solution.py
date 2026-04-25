# Import required libraries

import pandas as pd
import numpy as np
import re
import math
import os

# Text and feature engineering
from sklearn.feature_extraction.text import TfidfVectorizer

# Evaluation and tuning
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, auc)

# Classifier
from sklearn.ensemble import RandomForestClassifier

# Text cleaning & stopwords
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Define text preprocessing methods

def remove_html(text):
    """Remove HTML tags using a regex."""
    html = re.compile(r'<.*?>')
    return html.sub(r'', text)

def remove_emoji(text):
    """Remove emojis using a regex pattern."""
    emoji_pattern = re.compile("["
                               u"\U0001F600-\U0001F64F"  # emoticons
                               u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                               u"\U0001F680-\U0001F6FF"  # transport & map symbols
                               u"\U0001F1E0-\U0001F1FF"  # flags
                               u"\U00002702-\U000027B0"
                               u"\U000024C2-\U0001F251"  # enclosed characters
                               "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)

# Stopwords
NLTK_stop_words_list = stopwords.words('english')
custom_stop_words_list = ['...']  # You can customize this list as needed
final_stop_words_list = NLTK_stop_words_list + custom_stop_words_list

def remove_stopwords(text):
    """Remove stopwords from the text."""
    return " ".join([word for word in str(text).split() if word not in final_stop_words_list])

# Initialize WordNet Lemmatizer
lemmatizer = WordNetLemmatizer()

def lemmatize_str(string):
    """
    Clean text by removing non-alphanumeric characters,
    convert it to lowercase, and apply WordNet Lemmatization.
    """
    string = re.sub(r"[^A-Za-z0-9(),.!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"\)", " ) ", string)
    string = re.sub(r"\?", " ? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    string = re.sub(r"\\", "", string)
    string = re.sub(r"\'", "", string)
    string = re.sub(r"\"", "", string)
    
    words = string.strip().lower().split()
    lemmatized_words = [lemmatizer.lemmatize(lemmatizer.lemmatize(word, pos='v')) for word in words]
    return " ".join(lemmatized_words)

# Main Execution

def main():
    # Choose the project (options: 'pytorch', 'tensorflow', 'keras', 'incubator-mxnet', 'caffe')
    project = 'pytorch'
    path = f'datasets/{project}.csv'

    if os.path.exists(path):
        pd_all = pd.read_csv(path)
        pd_all = pd_all.sample(frac=1, random_state=999)  # Shuffle

        pd_all['Title+Body'] = pd_all.apply(
            lambda row: row['Title'] + '. ' + row['Body'] if pd.notna(row['Body']) else row['Title'],
            axis=1
        )

        pd_tplusb = pd_all.rename(columns={
            "Unnamed: 0": "id",
            "class": "sentiment",
            "Title+Body": "text"
        })
        pd_tplusb.to_csv('Title+Body.csv', index=False, columns=["id", "Number", "sentiment", "text"])
    else:
        print(f"Warning: {path} not found. Ensure the dataset exists or 'Title+Body.csv' is already generated.")



    datafile = 'Title+Body.csv'

    REPEAT = 30

    out_csv_name = f'../results/{project}_RF.csv'

    if not os.path.exists(datafile):
        raise FileNotFoundError(f"{datafile} not found. Please provide the dataset.")

    data = pd.read_csv(datafile).fillna('')
    text_col = 'text'

    print("Starting data preprocessing...")
    data[text_col] = data[text_col].apply(remove_html)
    data[text_col] = data[text_col].apply(remove_emoji)
    data[text_col] = data[text_col].apply(remove_stopwords)
    data[text_col] = data[text_col].apply(lemmatize_str)
    print("Data preprocessing completed.")

    accuracies  = []
    precisions  = []
    recalls     = []
    f1_scores   = []
    auc_values  = []

    print("Starting repeated training and evaluation...")
    for repeated_time in range(REPEAT):
        indices = np.arange(data.shape[0])
        train_index, test_index = train_test_split(
            indices, test_size=0.3, random_state=repeated_time
        )

        train_text = data[text_col].iloc[train_index]
        test_text = data[text_col].iloc[test_index]

        y_train = data['sentiment'].iloc[train_index]
        y_test  = data['sentiment'].iloc[test_index]

        tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,  # Increased to give RF more predictive features
            min_df=2            # Reduce noise by filtering out words that only appear once
        )
        X_train = tfidf.fit_transform(train_text)
        X_test = tfidf.transform(test_text)
       
        clf = RandomForestClassifier(
            n_estimators=200,      # More trees for better stability
            class_weight='balanced_subsample',
            min_samples_leaf=2,    # Prevent overfitting to majority class
            random_state=repeated_time,
            n_jobs=-1  # Utilize all CPU cores for faster training
        )
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        
        if hasattr(clf, "predict_proba"):
            prob_pos = clf.predict_proba(X_test)[:, 1] if len(clf.classes_) == 2 else y_pred
        else:
            prob_pos = y_pred

        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)

        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        precisions.append(prec)

        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        recalls.append(rec)

        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        f1_scores.append(f1)

        fpr, tpr, _ = roc_curve(y_test, prob_pos, pos_label=1)
        auc_val = auc(fpr, tpr)
        auc_values.append(auc_val)
        
        print(f"Run {repeated_time+1}/{REPEAT} - F1: {f1:.4f}, AUC: {auc_val:.4f}")

    df_results = pd.DataFrame({
        'Run': range(1, REPEAT + 1),
        'Accuracy': accuracies,
        'Precision': precisions,
        'Recall': recalls,
        'F1': f1_scores,
        'AUC': auc_values
    })

    df_results.to_csv(out_csv_name, index=False)

    print(f"\n=== Random Forest + TF-IDF Results ===")
    print(f"Number of repeats:     {REPEAT}")
    print(f"Average Accuracy:      {np.mean(accuracies):.4f}")
    print(f"Average Precision:     {np.mean(precisions):.4f}")
    print(f"Average Recall:        {np.mean(recalls):.4f}")
    print(f"Average F1 score:      {np.mean(f1_scores):.4f}")
    print(f"Average AUC:           {np.mean(auc_values):.4f}")

    print(f"\nRaw scores of all {REPEAT} runs have been saved to: {out_csv_name}")

if __name__ == "__main__":
    main()