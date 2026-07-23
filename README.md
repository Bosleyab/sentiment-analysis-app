# Amazon Review Sentiment Analyzer

A web app that analyzes the sentiment of product reviews using a pretrained NLP model. Upload any CSV of text reviews and get instant sentiment classification (positive/negative), confidence scores, and a visual breakdown.

## Features
- Upload your own CSV file
- Choose which column contains the review text
- Adjustable number of reviews to analyze
- Bar chart of sentiment distribution
- Download results as a CSV

## Tech Stack
- Python
- Hugging Face Transformers (DistilBERT, pretrained sentiment model)
- Streamlit (web app interface)
- Pandas (data handling)
- Matplotlib (visualization)

## How to run locally
1. Clone this repo
2. Create a virtual environment: `python -m venv venv`
3. Activate it and install dependencies: `pip install streamlit pandas transformers torch matplotlib`
4. Run: `streamlit run app.py`

## What I learned
Building this taught me how to handle real-world messy data (e.g. CSV fields containing commas), work around model input limits (truncating text over 512 tokens), and turn a script into an interactive, deployable web app.

## Dataset
Used a public Amazon product review dataset (Kindle reviews) from Kaggle.