"""
Extract lyrics from the jam-alt-lines dataset and create embeddings
"""
import json
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import sys
sys.stdout.reconfigure(encoding='utf-8')

# Paths
data_dir = Path("data/jam-alt-lines")
output_dir = Path("results")

def extract_lyrics_from_metadata(metadata_path):
    lyrics_data = {}
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                file_name = record.get('file_name', '').replace('audio/', '')
                text = record.get('text', '').strip()
                if text:
                    lyrics_data[file_name] = text
    return lyrics_data

def load_all_lyrics():
    all_lyrics = {}
    languages = ['en', 'de', 'es', 'fr']
    
    # Load from 'groups' folder
    for lang in languages:
        metadata_path = data_dir / f"groups/{lang}/metadata.jsonl"
        if metadata_path.exists():
            lyrics = extract_lyrics_from_metadata(metadata_path)
            all_lyrics.update(lyrics)
            print(f"✓ Loaded {len(lyrics)} lyrics from groups/{lang}")
    
    # Load from 'pure' folder
    for lang in languages:
        metadata_path = data_dir / f"pure/{lang}/metadata.jsonl"
        if metadata_path.exists():
            lyrics = extract_lyrics_from_metadata(metadata_path)
            all_lyrics.update(lyrics)
            print(f"✓ Loaded {len(lyrics)} lyrics from pure/{lang}")
    
    return all_lyrics

def create_lyrics_embeddings(lyrics_dict):
    print("\nCreating TF-IDF embeddings...")
    
    file_names = list(lyrics_dict.keys())
    texts = list(lyrics_dict.values())
    
    # TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=300, min_df=2, max_df=0.8, 
                                 token_pattern=r'\b\w+\b', ngram_range=(1, 2))
    embeddings = vectorizer.fit_transform(texts).toarray()
    
    print(f"✓ Created TF-IDF embeddings: {embeddings.shape}")
    return file_names, embeddings

if __name__ == "__main__":
    print("Extracting Lyrics from Dataset\n")
    
    # Extract all lyrics
    all_lyrics = load_all_lyrics()
    print(f"\n✓ Total lyrics extracted: {len(all_lyrics)}")
    
    # Create embeddings
    file_names, embeddings = create_lyrics_embeddings(all_lyrics)
    
    # Save embeddings and file mapping
    print("\nSaving results...")
    np.save(output_dir / "lyrics_embeddings.npy", embeddings)
    
    with open(output_dir / "lyrics_file_mapping.json", 'w') as f:
        json.dump({i: fname for i, fname in enumerate(file_names)}, f)
    
    print(f"Saved lyrics embeddings: {embeddings.shape}")
    print(f"Saved file mapping with {len(file_names)} files")
