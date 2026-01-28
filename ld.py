import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# App title
st.title("🌍 Language Detection App")
st.write("Enter a sentence and the model will predict the language.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        "https://raw.githubusercontent.com/amankharwal/Website-data/master/dataset.csv"
    )

data = load_data()

# Prepare data
x = np.array(data["Text"])
y = np.array(data["language"])

# Vectorization
cv = CountVectorizer()
X = cv.fit_transform(x)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
st.write(f"📊 **Model Accuracy:** {accuracy:.2f}")

# User input
user_input = st.text_area("✍️ Enter Text Here:")

# Predict button
if st.button("Predict Language"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        input_data = cv.transform([user_input]).toarray()
        prediction = model.predict(input_data)
        st.success(f"🗣️ **Predicted Language:** {prediction[0]}")
