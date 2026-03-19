# -------------------------------
# main.py - FINAL SPAM CLASSIFIER
# -------------------------------

# 1️⃣ Libraries
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st

# -------------------------------
# 2️⃣ Dataset Load + Clean Columns
# -------------------------------
df = pd.read_csv("spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# -------------------------------
# 3️⃣ Text Preprocessing
# -------------------------------
def clean_text(text):
    text = text.lower()                     # lowercase
    text = re.sub(r'\W', ' ', text)        # remove punctuation
    text = re.sub(r'\s+', ' ', text)       # remove extra spaces
    return text

df['message'] = df['message'].apply(clean_text)

# -------------------------------
# 4️⃣ TF-IDF Vectorizer
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

# -------------------------------
# 5️⃣ Train/Test Split + Model
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# MultinomialNB with balanced class prior
model = MultinomialNB(class_prior=[0.5, 0.5])
model.fit(X_train, y_train)

# Optional: Check accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -------------------------------
# 6️⃣ Streamlit UI
# -------------------------------
st.title("Spam Classifier 🚨")

user_input = st.text_input("Enter a message:")

if st.button("Predict"):
    input_clean = clean_text(user_input)
    input_vector = vectorizer.transform([input_clean])
    
    # Predict probability for spam
    proba = model.predict_proba(input_vector)[0][1]
    
    # Threshold for spam detection
    if proba > 0.3:  # tweakable threshold
        st.write("Spam 🚨")
    else:
        st.write("Not Spam ✅")