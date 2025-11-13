# Tokenizer Explorer

A Streamlit application that allows you to explore different tokenizers from Hugging Face's Transformers library.

## Features

- Select from multiple pre-trained models (BERT, GPT-2, T5, RoBERTa, DistilBERT)
- Visualize tokenization results
- View token IDs and token counts
- User-friendly interface

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   source .venv/bin/activate  # On macOS/Linux
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## Usage

1. Select a model from the sidebar
2. Enter text in the text area
3. Click the "Tokenize" button
4. View the tokenization results and visualization

## Requirements

- Python 3.8+
- See `requirements.txt` for package dependencies
