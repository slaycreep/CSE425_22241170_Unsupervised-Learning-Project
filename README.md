# Music Clustering with Variational Autoencoders

A comprehensive unsupervised learning pipeline for clustering multilingual music tracks using VAE architectures, hybrid feature representations (audio + lyrics + genre), and multiple baseline methods.

## Project Overview

This project implements and compares multiple deep learning and traditional approaches for unsupervised music clustering:

- **Beta-VAE** with multi-modal features (audio + lyrics + genre)
- **CNN-VAE** for spectrograms (audio-only)
- **Autoencoder** baseline
- **Spectral Clustering** baseline  
- **PCA + K-Means** baseline

**Dataset:** JAM-Alt-Lines (3,354 multilingual music tracks)  
**Languages:** English, Spanish, German, French  
**Genres:** 12 categories (Pop, Rock, Hip-Hop, etc.)

## Installation

### Requirements
- Python 3.11+
- PyTorch 2.0+
- scikit-learn, pandas, numpy
- librosa (audio processing)
- matplotlib, seaborn (visualization)

### Setup

```bash
# Clone repository
git clone https://github.com/[username]/CSE425-Music-Clustering.git
cd CSE425-Music-Clustering

# Install dependencies
pip install -r requirements.txt

# Download dataset (or use existing data/)
python src/extract_metadata.py
```

## Quick Start

### 1. Easy Task (Basic VAE)
```bash
# Train basic VAE
python src/train_vae_easy.py

# Evaluate
python src/run_easy_evaluation.py

# Visualize
python src/run_easy_visualization.py
```

### 2. Medium Task (CNN-VAE + Multi-modal)
```bash
# Extract features
python src/extract_lyrics.py
python src/create_hybrid_features.py

# Train CNN-VAE
python src/train_hybrid_vae.py

# Evaluate
python src/run_medium_evaluation.py
```

### 3. Hard Task (Beta-VAE + Comprehensive)
```bash
# Extract all metadata
python src/extract_metadata.py

# Create multi-modal features
python src/create_multimodal_features.py

# Train Beta-VAE
python src/train_beta_vae.py 

# Comprehensive evaluation & comparison
python src/run_hard_evaluation.py

# Visualizations (t-SNE + cluster-vs-genre)
python src/run_hard_visualization.py
```

### 4. View Results
```bash
# View generated embeddings
jupyter notebook notebooks/exploratory_analysis.ipynb

# View visualizations and analysis
jupyter notebook notebooks/task_evaluation_scores.ipynb
```