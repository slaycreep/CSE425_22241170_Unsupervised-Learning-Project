"""
Create multi-modal feature representation: Audio + Lyrics + Genre
"""
import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler

def create_multimodal_features_with_genre():

    # Combine audio (100D) + lyrics (300D) + genre (12D one-hot) into single representation
    # Total: 412D multi-modal features
 
    print("="*60)
    print("CREATING MULTI-MODAL FEATURES: Audio + Lyrics + Genre")
    print("="*60 + "\n")
    
    print("Loading modalities...")
    audio_features = np.load("results/audio_features_pca.npy")  # typically 100D
    st_path = Path("results/lyrics_embeddings_st.npy")
    if st_path.exists():
        lyrics_embeddings = np.load(st_path)
        print("Using Sentence-Transformers lyrics embeddings.")
    else:
        lyrics_embeddings = np.load("results/lyrics_embeddings.npy")
        print("Using TF-IDF lyrics embeddings.")
    
    print(f"Audio features shape: {audio_features.shape}")
    print(f"Lyrics embeddings shape: {lyrics_embeddings.shape}")
    
    # Load genre encodings
    with open("results/genre_encoding.json", 'r', encoding='utf-8') as f:
        genre_encoding = json.load(f)
    
    with open("results/metadata_summary.csv", 'r', encoding='utf-8') as f:
        import csv
        reader = csv.DictReader(f)
        filename_to_genre = {}
        for row in reader:
            filename = row['filename']
            filename_to_genre[filename] = filename.replace('.flac', '.flac')  # Clean filename
    
    # Extract genre one-hot vectors in order
    genre_one_hots = []
    filenames_in_order = []
    print("\nMapping genres to audio features...")
    genre_vectors = []
    
    # Load metadata summary to get filename order
    file_list = []
    with open("results/metadata_summary.csv", 'r', encoding='utf-8') as f:
        import csv
        reader = csv.DictReader(f)
        for row in reader:
            file_list.append(row['filename'])
    
    # Create genre one-hot for each file
    for filename in file_list:
        if filename in genre_encoding:
            one_hot = np.array(genre_encoding[filename]['genre_one_hot'])
            genre_vectors.append(one_hot)
    
    genre_features = np.array(genre_vectors)
    print(f"Genre features shape: {genre_features.shape}")
    
    # Handle size mismatch (take minimum)
    min_samples = min(len(audio_features), len(lyrics_embeddings), len(genre_features))
    print(f"\nAdjusting to common size: {min_samples} samples")
    
    audio_features = audio_features[:min_samples]
    lyrics_embeddings = lyrics_embeddings[:min_samples]
    genre_features = genre_features[:min_samples]
    
    # Normalize each modality separately
    print("\nNormalizing modalities...")
    scaler_audio = StandardScaler()
    scaler_lyrics = StandardScaler()
    scaler_genre = StandardScaler()
    
    audio_normalized = scaler_audio.fit_transform(audio_features)
    lyrics_normalized = scaler_lyrics.fit_transform(lyrics_embeddings)
    genre_normalized = scaler_genre.fit_transform(genre_features)
    
    print(f"Audio normalized: {audio_normalized.shape}")
    print(f"Lyrics normalized: {lyrics_normalized.shape}")
    print(f"Genre normalized: {genre_normalized.shape}")
    
    # Concatenate all modalities
    multimodal_features = np.concatenate(
        [audio_normalized, lyrics_normalized, genre_normalized],
        axis=1
    )
    
    total_dim = multimodal_features.shape[1]
    print(f"\nMulti-modal features shape: {multimodal_features.shape}")
    print(f"  - Audio: {audio_normalized.shape[1]}D")
    print(f"  - Lyrics: {lyrics_normalized.shape[1]}D")
    print(f"  - Genre: {genre_normalized.shape[1]}D")
    print(f"  - Total: {total_dim}D")
    
    # Save all components
    output_dir = Path("results")
    
    np.save(output_dir / "multimodal_features.npy", multimodal_features)
    np.save(output_dir / "audio_normalized.npy", audio_normalized)
    np.save(output_dir / "lyrics_normalized.npy", lyrics_normalized)
    np.save(output_dir / "genre_normalized.npy", genre_normalized)
    
    print(f"\nSaved multimodal_features.npy: {multimodal_features.shape}")
    print(f"Saved audio_normalized.npy: {audio_normalized.shape}")
    print(f"Saved lyrics_normalized.npy: {lyrics_normalized.shape}")
    print(f"Saved genre_normalized.npy: {genre_normalized.shape}")
    
    # Save modality info
    modality_info = {
        'total_dimension': multimodal_features.shape[1],
        'audio_dim': audio_normalized.shape[1],
        'lyrics_dim': lyrics_normalized.shape[1],
        'genre_dim': genre_normalized.shape[1],
        'n_samples': multimodal_features.shape[0],
        'audio_range': [float(audio_normalized.min()), float(audio_normalized.max())],
        'lyrics_range': [float(lyrics_normalized.min()), float(lyrics_normalized.max())],
        'genre_range': [float(genre_normalized.min()), float(genre_normalized.max())]
    }
    
    with open(output_dir / "modality_info.json", 'w') as f:
        json.dump(modality_info, f, indent=2)
    
    print(f"Saved modality_info.json")
    
    print(f"\n{'='*60}")
    print("MULTI-MODAL FEATURE CREATION COMPLETE")
    print(f"{'='*60}")
    
    return multimodal_features

if __name__ == "__main__":
    create_multimodal_features_with_genre()
