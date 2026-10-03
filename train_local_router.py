import json
import os
import sys
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle

# 1. Generate the dataset using the user's generator
print("Generating dataset...")
os.system("python D:/ice/ice/dataset_generator.py --count 10000 --output D:/ice/training_data.jsonl")

# 2. Load the dataset
print("Loading dataset...")
X = []
y = []
with open("D:/ice/training_data.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        # We combine the user input and the failure state to predict the fallback target
        text_features = f"Input: {data['input']} | Failure: {data['failure']}"
        X.append(text_features)
        
        # We want the AI to predict the correct fallback strategy
        y.append(data["fallback_target"])

print(f"Loaded {len(X)} examples. Target distribution:")
print(Counter(y))

# 3. Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Build a fast lightweight ML Pipeline
print("Training lightweight AI Router...")
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

# 5. Train the model
pipeline.fit(X_train, y_train)

# 6. Evaluate
print("Evaluating model...")
y_pred = pipeline.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Save the model
model_path = "D:/ice/models/local_router.pkl"
os.makedirs(os.path.dirname(model_path), exist_ok=True)
with open(model_path, "wb") as f:
    pickle.dump(pipeline, f)
    
print(f"Model saved successfully to {model_path}!")

# 8. Test it live
test_prompts = [
    "Input: open chrome | Failure: timeout",
    "Input: send an email | Failure: none",
    "Input: read the latest gmail item | Failure: stale_screen"
]

print("\nLive Predictions:")
for prompt in test_prompts:
    pred = pipeline.predict([prompt])[0]
    print(f"Condition: '{prompt}' -> AI Decision: {pred}")
