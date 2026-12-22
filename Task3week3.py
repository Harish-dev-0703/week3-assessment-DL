
import re
import numpy as np
import matplotlib.pyplot as plt

from collections import Counter

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from gensim.downloader import load


# ==========================================
# 1. Load Labelled Text Dataset
# ==========================================

categories = [
    "rec.sport.baseball",
    "sci.med",
    "comp.graphics",
    "talk.politics.misc"
]

dataset = fetch_20newsgroups(
    subset="train",
    categories=categories,
    remove=("headers", "footers", "quotes")
)

texts = []
labels = []

# Select 100 samples from each category

counts = Counter()

for text, label in zip(dataset.data, dataset.target):

    if counts[label] < 100 and len(text.strip()) > 20:

        texts.append(text[:1000])
        labels.append(label)

        counts[label] += 1

    if len(texts) >= 400:
        break

print("Total texts:", len(texts))
print("Category counts:", counts)


# ==========================================
# 2. Clean and Tokenize Text
# ==========================================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    tokens = text.split()

    # Remove very short tokens
    tokens = [
        word for word in tokens
        if len(word) > 1
    ]

    return " ".join(tokens)


cleaned_texts = [
    clean_text(text) for text in texts
]

print("\nOriginal Text:")
print(texts[0][:200])

print("\nCleaned Text:")
print(cleaned_texts[0][:200])


# ==========================================
# 3. Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    cleaned_texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


# ==========================================
# 4. TF-IDF + Logistic Regression
# ==========================================

tfidf_model = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

])

tfidf_model.fit(X_train, y_train)

tfidf_predictions = tfidf_model.predict(X_test)


# ==========================================
# 5. Evaluate TF-IDF Model
# ==========================================

tfidf_accuracy = accuracy_score(
    y_test,
    tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)

print("\n========== TF-IDF RESULTS ==========")

print("Accuracy:", round(tfidf_accuracy, 4))

print("Macro F1:", round(tfidf_f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        tfidf_predictions,
        target_names=dataset.target_names
    )
)


# ==========================================
# 6. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    tfidf_predictions
)

print("\nConfusion Matrix:")

print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=dataset.target_names
)

display.plot(cmap="Blues", xticks_rotation=45)

plt.title("TF-IDF Confusion Matrix")

plt.tight_layout()

plt.show()


# ==========================================
# 7. Find 10 Important Words Per Class
# ==========================================

vectorizer = tfidf_model.named_steps["tfidf"]

classifier = tfidf_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

print("\n========== TOP 10 WORDS PER CLASS ==========")

for class_index, class_name in enumerate(
    dataset.target_names
):

    # Get coefficients for the current class
    coefficients = classifier.coef_[class_index]

    # Find 10 highest coefficient positions
    top_indices = np.argsort(coefficients)[-10:][::-1]

    top_words = feature_names[top_indices]

    print("\nClass:", class_name)

    print("Important Words:", list(top_words))


# ==========================================
# 8. Load GloVe Word Embeddings
# ==========================================

print("\nLoading GloVe vectors...")

glove = load("glove-wiki-gigaword-50")

print("GloVe loaded successfully!")

print("Vector size:", glove.vector_size)


# ==========================================
# 9. Find 5 Nearest Words
# ==========================================

words = ["king", "computer"]

print("\n========== NEAREST WORDS ==========")

for word in words:

    print("\nWord:", word)

    similar_words = glove.most_similar(
        word,
        topn=5
    )

    for similar_word, similarity in similar_words:

        print(
            similar_word,
            round(similarity, 4)
        )


# ==========================================
# 10. Word Analogy
# ==========================================

print("\n========== WORD ANALOGY ==========")

result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print(
    "king - man + woman ->",
    result[0][0]
)


# ==========================================
# 11. Create Sentence Vectors
# ==========================================

def sentence_vector(sentence):

    words = sentence.split()

    vectors = []

    for word in words:

        if word in glove:

            vectors.append(glove[word])

    if len(vectors) == 0:

        return np.zeros(glove.vector_size)

    return np.mean(vectors, axis=0)


X_train_glove = np.array([

    sentence_vector(sentence)

    for sentence in X_train

])

X_test_glove = np.array([

    sentence_vector(sentence)

    for sentence in X_test

])

print("\nGloVe Training Shape:", X_train_glove.shape)

print("GloVe Testing Shape:", X_test_glove.shape)


# ==========================================
# 12. Train Logistic Regression with GloVe
# ==========================================

glove_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

glove_model.fit(
    X_train_glove,
    y_train
)

glove_predictions = glove_model.predict(
    X_test_glove
)


# ==========================================
# 13. Evaluate GloVe Model
# ==========================================

glove_accuracy = accuracy_score(
    y_test,
    glove_predictions
)

glove_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro"
)

print("\n========== GLOVE RESULTS ==========")

print("Accuracy:", round(glove_accuracy, 4))

print("Macro F1:", round(glove_f1, 4))


# ==========================================
# 14. Compare TF-IDF and GloVe
# ==========================================

print("\n========== MODEL COMPARISON ==========")

print(
    "TF-IDF Accuracy:",
    round(tfidf_accuracy, 4)
)

print(
    "GloVe Accuracy:",
    round(glove_accuracy, 4)
)

print(
    "TF-IDF Macro F1:",
    round(tfidf_f1, 4)
)

print(
    "GloVe Macro F1:",
    round(glove_f1, 4)
)


# ==========================================
# 15. Plot Model Accuracy
# ==========================================

models = ["TF-IDF", "GloVe"]

accuracies = [
    tfidf_accuracy,
    glove_accuracy
]

plt.figure(figsize=(7, 5))

plt.bar(models, accuracies)

plt.ylabel("Accuracy")

plt.title("TF-IDF vs GloVe Accuracy")

plt.ylim(0, 1)

plt.grid(axis="y")

plt.show()
