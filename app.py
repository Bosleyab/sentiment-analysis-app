import streamlit as st
import pandas as pd
from transformers import pipeline
import matplotlib.pyplot as plt

st.title("Amazon Review Sentiment Analyzer")
st.write("Upload a CSV of reviews and see sentiment analysis results instantly.")

# Load the model once and cache it so it doesn't reload every time
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

classifier = load_model()

# Let the user upload their own CSV file
uploaded_file = st.file_uploader("Upload a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Let the user pick which column has the review text
    column_name = st.selectbox("Which column contains the review text?", df.columns)

    # Limit how many rows to process, so it doesn't take forever
    num_rows = st.slider("How many reviews to analyze?", 10, 200, 50)

    if st.button("Run Sentiment Analysis"):
        df = df.dropna(subset=[column_name])
        df[column_name] = df[column_name].astype(str)
        df = df.head(num_rows)

        with st.spinner("Analyzing reviews..."):
            results = classifier(df[column_name].tolist(), truncation=True, max_length=512)

        df["sentiment"] = [r["label"] for r in results]
        df["confidence"] = [r["score"] for r in results]

        st.success("Done!")
        st.dataframe(df[[column_name, "sentiment", "confidence"]])

        # Show a bar chart of sentiment counts
        fig, ax = plt.subplots()
        df["sentiment"].value_counts().plot(kind="bar", color=["green", "red"], ax=ax)
        ax.set_title("Sentiment Distribution")
        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Count")
        st.pyplot(fig)

        # Let the user download the results
        csv = df.to_csv(index=False)
        st.download_button("Download results as CSV", csv, "reviews_with_sentiment.csv", "text/csv")
