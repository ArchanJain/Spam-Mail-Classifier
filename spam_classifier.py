import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Load Dataset
df = pd.read_csv("SMSSpamCollection", sep='\t', names=['label', 'message'])

# 2. Convert labels to numeric
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

# 4. Vectorize text
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 6. Evaluate
y_pred = model.predict(X_test_vec)
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# 7. Test with custom input
while True:
    msg = input("\nEnter a message (or 'quit' to stop): ")
    if msg.lower() == "quit":
        break
    msg_vec = vectorizer.transform([msg])
    pred = model.predict(msg_vec)[0]
    print("🔔 SPAM" if pred == 1 else "✅ Not Spam")
