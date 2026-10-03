import sys
import time
from ice.intent import IntentClassifier

def main():
    print("Loading Intent Classifier...")
    start = time.time()
    classifier = IntentClassifier()
    classifier._load()
    print(f"Loaded in {time.time() - start:.2f}s")
    
    test_queries = [
        "open up the command prompt",
        "i am feeling really happy today",
        "what is the weather like in tokyo",
        "remind me to take out the trash at 8pm",
        "who won the world series in 2020",
        "play some jazz on spotify",
        "navigate to the nearest coffee shop",
        "can you read the text on my screen",
        "send an email to my boss",
        "add a dentist appointment to my calendar"
    ]
    
    print("\nTesting queries:")
    for q in test_queries:
        cat, score = classifier.classify(q)
        print(f"[{cat}] (score: {score:.3f}) <- '{q}'")

if __name__ == "__main__":
    main()
