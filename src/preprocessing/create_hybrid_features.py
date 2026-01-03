"""
Create hybrid feature representation combining audio + lyrics embeddings
"""
import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler

def create_hybrid_features():
    print("Creating Hybrid Feature Representation\n")
    
    # Load audio features (PCA reduced)
    print("Loading audio features (PCA reduced)...")
    audio_features = np.load("results/audio_features_pca.npy")
    print(f"Audio features shape: {audio_features.shape}")
    
    # Load lyrics embeddings and file mapping
    print("Loading lyrics embeddings...")
    lyrics_embeddings = np.load("results/lyrics_embeddings.npy")
    print(f"Lyrics embeddings shape: {lyrics_embeddings.shape}")
    
    with open("results/lyrics_file_mapping.json", 'r') as f:
        file_mapping = json.load(f)
    
    # Normalize both modalities
    print("\nNormalizing features...")
    scaler_audio = StandardScaler()
    scaler_lyrics = StandardScaler()
    
    audio_normalized = scaler_audio.fit_transform(audio_features)
    lyrics_normalized = scaler_lyrics.fit_transform(lyrics_embeddings)
    
    print(f"Audio normalized shape: {audio_normalized.shape}")
    print(f"Lyrics normalized shape: {lyrics_normalized.shape}")
    
    # Handle dimension mismatch
    # Use only the first N samples where we have both audio and lyrics
    min_samples = min(len(audio_normalized), len(lyrics_normalized))
    
    audio_normalized = audio_normalized[:min_samples]
    lyrics_normalized = lyrics_normalized[:min_samples]
    
    # Concatenate
    hybrid_features = np.concatenate([audio_normalized, lyrics_normalized], axis=1)
    print(f"\nHybrid features shape: {hybrid_features.shape}")
    
    # Save
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    
    np.save(output_dir / "hybrid_features.npy", hybrid_features)
    np.save(output_dir / "audio_features_normalized.npy", audio_normalized)
    np.save(output_dir / "lyrics_normalized.npy", lyrics_normalized)
    
    print(f"\nSaved hybrid features: {hybrid_features.shape}")
    
    return hybrid_features, audio_normalized, lyrics_normalized

if __name__ == "__main__":
    create_hybrid_features()
