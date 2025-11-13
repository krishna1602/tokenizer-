import streamlit as st
from transformers import AutoTokenizer
import torch

# Page config
st.set_page_config(page_title="Tokenizer Explorer", layout="wide")

# Title and description
st.title("🔠 Tokenizer Explorer")
st.write("Explore different tokenizers from the Hugging Face Hub")

# Model selection
model_choices = {
    "BERT Base": "bert-base-uncased",
    "GPT-2": "gpt2",
    "T5 Base": "t5-base",
    "RoBERTa Base": "roberta-base",
    "DistilBERT": "distilbert-base-uncased"
}

# Sidebar for model selection
with st.sidebar:
    st.header("Model Settings")
    selected_model = st.selectbox(
        "Choose a model",
        options=list(model_choices.keys()),
        index=0
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "This app lets you explore how different tokenizers work with various transformer models. "
        "Select a model and enter text to see the tokenization results."
    )

# Initialize tokenizer
@st.cache_resource
def load_tokenizer(model_name):
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        st.error(f"Error loading tokenizer: {str(e)}")
        return None

try:
    tokenizer = load_tokenizer(model_choices[selected_model])
    
    # Text input
    text = st.text_area(
        "Enter text to tokenize",
        value="Hello! This is a test of the tokenizer.",
        height=100
    )
    
    if st.button("Tokenize"):
        if text.strip():
            # Tokenize the text
            tokens = tokenizer.tokenize(text)
            token_ids = tokenizer.convert_tokens_to_ids(tokens)
            
            # Display results in columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Tokenization Results")
                st.json({
                    "Input Text": text,
                    "Tokens": tokens,
                    "Token IDs": token_ids,
                    "Number of tokens": len(tokens)
                })
            
            with col2:
                st.subheader("Token Visualization")
                html_tokens = ""
                for i, (token, token_id) in enumerate(zip(tokens, token_ids)):
                    # Create a colored box for each token
                    color = f"hsl({(i * 50) % 360}, 70%, 80%)"
                    html_tokens += (
                        f'<span style="background-color: {color}; '
                        f'border: 1px solid #ccc; border-radius: 3px; '
                        f'padding: 2px 4px; margin: 2px; display: inline-block; '
                        f'font-family: monospace;">'
                        f'{token}<br><small>{token_id}</small></span> '
                    )
                
                st.markdown(html_tokens, unsafe_allow_html=True)
                
                # Show tokenizer info
                st.markdown("### Tokenizer Info")
                st.write(f"**Model name:** {model_choices[selected_model]}")
                st.write(f"**Vocabulary size:** {tokenizer.vocab_size:,}")
                
        else:
            st.warning("Please enter some text to tokenize")
            
except Exception as e:
    st.error(f"An error occurred: {str(e)}")
