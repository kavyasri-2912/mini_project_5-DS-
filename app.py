#--Import the Required Libraries--

import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Add the App Title--

st.set_page_config(
    page_title="Clinical Trial Disease Classification",
    page_icon="🩺",
    layout="centered"
)

# Add a Sidebar--

st.sidebar.title("ℹ️ Project Information")

st.sidebar.markdown("### 📌 Project")
st.sidebar.write("Clinical Trial Disease Category Classification")

st.sidebar.markdown("### 🤖 Machine Learning Model")
st.sidebar.write("Logistic Regression")

st.sidebar.markdown("### 🧠 NLP Technique")
st.sidebar.write("TF-IDF Vectorization")

st.sidebar.markdown("### 📂 Total Disease Categories")
st.sidebar.write("8")

st.sidebar.markdown("---")
st.sidebar.success("✅ Model Loaded Successfully")


# --Load trained model---

with open("models/logistic_regression_model.pkl", "rb") as file:
    model = pickle.load(file)

# --Load TF-IDF vectorizer---

with open("models/tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)

# --Load Label Encoder---

with open("models/label_encoder.pkl", "rb") as file:
    label_encoder = pickle.load(file)

#-- Create the Text Preprocessing Function --

# --Initialize NLP tools--

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Text preprocessing function
def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    words = text.split()

    # Remove stopwords and perform lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    # Join words back into a sentence
    return " ".join(words)


st.title("🩺 Clinical Trial Disease Category Classification")

st.subheader("🔬 AI-Powered Disease Prediction System")

st.write(
    "📋 This application predicts the disease category from a clinical trial summary using **Natural Language Processing (NLP)** and **Machine Learning**."
)

st.markdown("---")

# Add here
col1, col2 = st.columns(2)

with col1:
    st.metric("🤖 Model", "Logistic Regression")

with col2:
    st.metric("📂 Categories", "8")

# Create the Text Input Box--

user_input = st.text_area(
    "📝 Enter Clinical Trial Summary",
    height=200,
    placeholder="Type or paste the clinical trial summary here..."
)

if st.button("🔍 Predict Disease Category"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter a clinical trial summary.")

    else:
        cleaned_text = preprocess_text(user_input)

        input_vector = tfidf.transform([cleaned_text])

        prediction = model.predict(input_vector)

        disease = label_encoder.inverse_transform(prediction)

        st.success("🎯 Prediction Completed Successfully!")

        with st.expander("📋 View Prediction Result", expanded=True):
            st.markdown("### 🩺 Predicted Disease Category")
            st.success(disease[0].title())


st.markdown("---")
st.caption("💡 Developed using Python | NLP | TF-IDF | Logistic Regression | Streamlit")
            
