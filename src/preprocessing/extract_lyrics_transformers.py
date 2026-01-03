"""
Extract lyrics using Sentence-Transformers to improve multi-modal quality.
Generates results/lyrics_embeddings_st.npy and results/lyrics_file_mapping.json
"""
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data/jam-alt-lines")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" 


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
    for lang in languages:
        p = DATA_DIR / f"groups/{lang}/metadata.jsonl"
        if p.exists():
            all_lyrics.update(extract_lyrics_from_metadata(p))
    for lang in languages:
        p = DATA_DIR / f"pure/{lang}/metadata.jsonl"
        if p.exists():
            all_lyrics.update(extract_lyrics_from_metadata(p))
    return all_lyrics


def main():
    print("Extracting Lyrics with Sentence-Transformers")
    lyrics = load_all_lyrics()
    print(f"Loaded {len(lyrics)} lyrics entries.")

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    file_names = list(lyrics.keys())
    texts = list(lyrics.values())

    print("Encoding lyrics... (batched)")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=False)
    embeddings = np.asarray(embeddings)

    np.save(RESULTS_DIR / "lyrics_embeddings_st.npy", embeddings)
    with open(RESULTS_DIR / "lyrics_file_mapping.json", 'w') as f:
        json.dump({i: fname for i, fname in enumerate(file_names)}, f)

    print(f"Saved lyrics_embeddings_st.npy: {embeddings.shape}")
    print(f"Saved lyrics_file_mapping.json with {len(file_names)} entries")


if __name__ == "__main__":
    main()
