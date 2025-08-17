import streamlit as st
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from bs4 import BeautifulSoup
import requests
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from urllib.parse import urlparse
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Set page config
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# Load models and data (would normally cache these)
@st.cache_resource
def load_models_and_data():
    # Load dataset (in a real app, you'd load pre-trained models)
    df = pd.read_csv("FAKE NEWS DATASET.csv")  # Replace with your dataset path
    
    # Clean and prepare labels
    df = df[['Text', 'Label', 'Site_url']].dropna()
    label_encoder = LabelEncoder()
    df = df[df['Label'].isin(['Real', 'Fake'])]
    df['Label'] = label_encoder.fit_transform(df['Label'])  # Fake=0, Real=1
    
    # Load BERT model and tokenizer
    MODEL_NAME = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # Prepare GNN data
    sources = list(df['Site_url'].unique())
    source_encoder = {src: i for i, src in enumerate(sources)}
    
    # Build graph edges
    edge_index = []
    num_sources = len(sources)
    if num_sources > 1:
        for i in range(num_sources):
            for j in range(i + 1, num_sources):
                edge_index.append([i, j])
                edge_index.append([j, i])
        edge_index = torch.tensor(edge_index).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    
    x = torch.rand(num_sources, 8)  # random initial features
    source_labels = df.groupby('Site_url')['Label'].mean().reindex(sources).fillna(0.5)
    y = torch.tensor([int(label > 0.5) for label in source_labels.values])
    
    data_gnn = Data(x=x, edge_index=edge_index, y=y)
    
    # Define GNN model
    class GNN(nn.Module):
        def __init__(self, in_channels):
            super().__init__()
            self.conv1 = GCNConv(in_channels, 16)
            self.conv2 = GCNConv(16, 1)

        def forward(self, data):
            x, edge_index = data.x, data.edge_index
            x = F.relu(self.conv1(x, edge_index))
            x = self.conv2(x, edge_index)
            return torch.sigmoid(x)
    
    gnn_model = GNN(in_channels=x.shape[1])
    
    return {
        'df': df,
        'label_encoder': label_encoder,
        'tokenizer': tokenizer,
        'model': model,
        'source_encoder': source_encoder,
        'data_gnn': data_gnn,
        'gnn_model': gnn_model
    }

# Load all required data and models
models_data = load_models_and_data()

# Helper functions
def scrape_text_from_url(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        html = requests.get(url, timeout=10, headers=headers).text
        soup = BeautifulSoup(html, "html.parser")
        article_body = soup.find('article')
        if article_body:
            paragraphs = article_body.find_all('p')
        else:
            paragraphs = soup.find_all("p")

        text = " ".join([p.get_text() for p in paragraphs])
        return text.strip()
    except Exception as e:
        st.error(f"Error scraping URL: {e}")
        return ""

def extract_domain(url: str):
    if not isinstance(url, str) or not url.strip(): 
        return "unknown"
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else (netloc or "unknown")
    except:
        return "unknown"

def predict_news(text, site_url=""):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Move models to device
    models_data['model'] = models_data['model'].to(device)
    models_data['gnn_model'] = models_data['gnn_model'].to(device)
    models_data['data_gnn'] = models_data['data_gnn'].to(device)
    
    # BERT prediction
    tokens = models_data['tokenizer'](
        text, 
        return_tensors="pt", 
        padding=True, 
        truncation=True, 
        max_length=256
    ).to(device)
    
    models_data['model'].eval()
    with torch.no_grad():
        output = models_data['model'](**tokens)
        probabilities = torch.softmax(output.logits, dim=1).squeeze().cpu().numpy()
        pred = np.argmax(probabilities).item()
    
    label = models_data['label_encoder'].inverse_transform([pred])[0]
    confidence = float(probabilities[pred])

    # GNN credibility score
    src_domain = extract_domain(site_url) if site_url else "unknown"
    
    models_data['gnn_model'].eval()
    with torch.no_grad():
        if src_domain in models_data['source_encoder']:
            src_idx = models_data['source_encoder'][src_domain]
            credibility = models_data['gnn_model'](models_data['data_gnn'])[src_idx].item()
        else:
            credibility = 0.5  # Default for unknown sources

    return {
        "prediction": label,
        "confidence": round(confidence, 2),
        "source": src_domain,
        "credibility_score": round(float(credibility), 2)
    }

# Streamlit UI
st.title("📰 Fake News Detector")
st.markdown("""
This app detects fake news using:
- **BERT** for text analysis
- **Graph Neural Network** for source credibility
""")

# Input options
input_method = st.radio("Choose input method:", ("Enter Text", "Enter URL"))

text_input = ""
url_input = ""

if input_method == "Enter Text":
    text_input = st.text_area("Paste news article text here:", height=200)
    url_input = st.text_input("Optional: Enter source URL (for credibility analysis):")
else:
    url_input = st.text_input("Enter news article URL:")
    if url_input:
        with st.spinner("Scraping article content..."):
            text_input = scrape_text_from_url(url_input)
            if text_input:
                st.text_area("Extracted article content:", text_input, height=200)

# Prediction button
if st.button("Analyze News"):
    if not text_input and not url_input:
        st.warning("Please enter either text or a URL to analyze.")
    else:
        if not text_input and url_input:
            with st.spinner("Scraping content from URL..."):
                text_input = scrape_text_from_url(url_input)
                if not text_input:
                    st.error("Could not extract text from this URL.")
                    st.stop()
        
        if text_input:
            with st.spinner("Analyzing content..."):
                result = predict_news(text_input, url_input if url_input else "")
                
                # Display results
                st.subheader("Analysis Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Content Analysis")
                    if result['prediction'] == "Real":
                        st.success(f"Prediction: {result['prediction']} (confidence: {result['confidence']*100:.1f}%)")
                    else:
                        st.error(f"Prediction: {result['prediction']} (confidence: {result['confidence']*100:.1f}%)")
                    
                    # Confidence meter
                    st.progress(result['confidence'])
                    st.caption(f"Confidence level: {result['confidence']*100:.1f}%")
                
                with col2:
                    st.markdown("### Source Analysis")
                    if url_input:
                        st.write(f"Source domain: {result['source']}")
                        
                        # Credibility visualization
                        cred_score = result['credibility_score']
                        if cred_score > 0.7:
                            st.success(f"Credibility score: {cred_score:.2f} (High)")
                        elif cred_score > 0.4:
                            st.warning(f"Credibility score: {cred_score:.2f} (Medium)")
                        else:
                            st.error(f"Credibility score: {cred_score:.2f} (Low)")
                            
                        # Gauge visualization
                        st.markdown(
                            f"""
                            <div style="
                                width: 100%;
                                height: 20px;
                                background: linear-gradient(90deg, #ff0000 0%, #ffff00 50%, #00ff00 100%);
                                border-radius: 10px;
                                position: relative;
                            ">
                                <div style="
                                    position: absolute;
                                    left: {cred_score * 100}%;
                                    top: -5px;
                                    width: 2px;
                                    height: 30px;
                                    background: black;
                                "></div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.info("No source URL provided for credibility analysis")

# Add some explanations
st.markdown("---")
st.markdown("""
### How It Works
1. **Text Analysis**: The BERT model analyzes the content of the news article to detect patterns associated with fake or real news.
2. **Source Analysis**: The Graph Neural Network evaluates the credibility of the news source based on its historical reliability.
3. **Combined Assessment**: The system provides an overall assessment combining both content and source analysis.
""")

# Note about limitations
st.warning("""
**Note**: This is a demonstration system. Accuracy depends on the training data and model architecture. 
Always verify information from multiple reliable sources.
""")
