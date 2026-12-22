
import time
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline
)

from datasets import load_dataset

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


# =====================================================
# 1. MODEL AND TOKENIZER
# =====================================================

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("\n========== TOKENIZER OUTPUT ==========")

sentences = [
    "I am very happy today",
    "I am feeling sad and disappointed"
]

for sentence in sentences:

    encoded = tokenizer(
        sentence,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    print("\nSentence:", sentence)

    print("Tokens:",
          tokenizer.convert_ids_to_tokens(
              encoded["input_ids"][0]
          ))

    print("Input IDs:",
          encoded["input_ids"][0].tolist())

    print("Attention Mask:",
          encoded["attention_mask"][0].tolist())


# =====================================================
# 2. SENTIMENT ANALYSIS PIPELINE
# =====================================================

print("\n========== SENTIMENT ANALYSIS ==========")

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentences = [
    "I love this product.",
    "This service is very bad.",
    "Today is a wonderful day."
]

for sentence in sentences:

    result = sentiment(sentence)

    print("\nSentence:", sentence)
    print("Result:", result)


# =====================================================
# 3. NER PIPELINE
# =====================================================

print("\n========== NAMED ENTITY RECOGNITION ==========")

ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

sentences = [
    "Elon Musk works at Tesla.",
    "Rahul lives in Chennai.",
    "Microsoft is located in the United States."
]

for sentence in sentences:

    result = ner(sentence)

    print("\nSentence:", sentence)
    print("Entities:", result)


# =====================================================
# 4. LOAD EMOTION DATASET
# =====================================================

print("\n========== LOAD DATASET ==========")

dataset = load_dataset(
    "dair-ai/emotion",
    split="train"
)

dataset = dataset.shuffle(
    seed=42
).select(range(2000))

split_dataset = dataset.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_dataset = split_dataset["train"]
test_dataset = split_dataset["test"]

print("Training records:", len(train_dataset))
print("Testing records:", len(test_dataset))


# =====================================================
# 5. TF-IDF BASELINE
# =====================================================

print("\n========== TF-IDF BASELINE ==========")

X_train = train_dataset["text"]
y_train = train_dataset["label"]

X_test = test_dataset["text"]
y_test = test_dataset["label"]

tfidf_model = Pipeline([

    ("tfidf", TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))

])

start = time.perf_counter()

tfidf_model.fit(X_train, y_train)

tfidf_training_time = time.perf_counter() - start

start = time.perf_counter()

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_inference_time = time.perf_counter() - start

tfidf_accuracy = accuracy_score(
    y_test,
    tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)

print("TF-IDF Accuracy:", tfidf_accuracy)
print("TF-IDF Macro F1:", tfidf_f1)


# =====================================================
# 6. DISTILBERT TOKENIZATION
# =====================================================

print("\n========== DISTILBERT TOKENIZATION ==========")

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )


tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# =====================================================
# 7. LOAD DISTILBERT CLASSIFICATION MODEL
# =====================================================

print("\n========== LOAD DISTILBERT ==========")

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=6
)

labels = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

model.config.id2label = {
    i: label for i, label in enumerate(labels)
}

model.config.label2id = {
    label: i for i, label in enumerate(labels)
}


# =====================================================
# 8. EVALUATION METRICS
# =====================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    f1 = f1_score(
        labels,
        predictions,
        average="macro"
    )

    return {
        "accuracy": accuracy,
        "f1": f1
    }


# =====================================================
# 9. TRAINING ARGUMENTS
# =====================================================

training_args = TrainingArguments(

    output_dir="./distilbert_results",

    num_train_epochs=2,

    learning_rate=2e-5,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=16,

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    report_to="none"
)


# =====================================================
# 10. TRAINER
# =====================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_train,

    eval_dataset=tokenized_test,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics

)


# =====================================================
# 11. TRAIN DISTILBERT
# =====================================================

print("\n========== DISTILBERT TRAINING ==========")

start = time.perf_counter()

trainer.train()

if torch.cuda.is_available():
    torch.cuda.synchronize()

distilbert_training_time = time.perf_counter() - start

print("Training Time:",
      round(distilbert_training_time, 2),
      "seconds")


# =====================================================
# 12. EVALUATION
# =====================================================

print("\n========== DISTILBERT EVALUATION ==========")

results = trainer.evaluate()

print("Accuracy:", results["eval_accuracy"])
print("Macro F1:", results["eval_f1"])


# =====================================================
# 13. CONFUSION MATRIX
# =====================================================

predictions = trainer.predict(tokenized_test)

y_pred = np.argmax(
    predictions.predictions,
    axis=1
)

y_true = predictions.label_ids

print("\nConfusion Matrix:")

print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=labels
    )
)


# =====================================================
# 14. DISTILBERT INFERENCE TIME
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = trainer.model.to(device)
model.eval()

encoded_test = tokenizer(
    X_test,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

encoded_test = {
    key: value.to(device)
    for key, value in encoded_test.items()
}

if device.type == "cuda":
    torch.cuda.synchronize()

start = time.perf_counter()

with torch.no_grad():

    outputs = model(**encoded_test)

if device.type == "cuda":
    torch.cuda.synchronize()

distilbert_inference_time = time.perf_counter() - start


# =====================================================
# 15. SAVE MODEL
# =====================================================

trainer.save_model("./saved_distilbert")

tokenizer.save_pretrained("./saved_distilbert")

print("\nModel saved successfully!")


# =====================================================
# 16. MODEL COMPARISON TABLE
# =====================================================

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT"
    ],

    "Accuracy": [
        tfidf_accuracy,
        results["eval_accuracy"]
    ],

    "Macro F1": [
        tfidf_f1,
        results["eval_f1"]
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        distilbert_training_time
    ],

    "Inference Time (seconds)": [
        tfidf_inference_time,
        distilbert_inference_time
    ]

})

print("\n========== MODEL COMPARISON ==========")

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nComparison table saved successfully!")
