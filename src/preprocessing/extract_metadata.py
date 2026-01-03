"""
Extract genre, artist, and song metadata from dataset
"""
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
import pandas as pd

# Paths
data_dir = Path("data/jam-alt-lines")
output_dir = Path("results")

def extract_metadata_from_files():
    metadata_dict = {}  # {filename: {genre, artist, title, language, ...}}
    genre_list = set()
    artist_list = set()
    
    languages = ['en', 'de', 'es', 'fr']
    
    # Extract from groups and pure folders
    for folder_type in ['groups', 'pure']:
        for lang in languages:
            metadata_path = data_dir / f"{folder_type}/{lang}/metadata.jsonl"
            if metadata_path.exists():
                print(f"Parsing {folder_type}/{lang}/metadata.jsonl...")
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            record = json.loads(line)
                            file_name = record.get('file_name', '').replace('audio/', '')
                            
                            # Extract metadata
                            genre = record.get('genre', 'Unknown')
                            artist = record.get('artist', 'Unknown')
                            title = record.get('title', 'Unknown')
                            language = record.get('language', lang)
                            
                            metadata_dict[file_name] = {
                                'genre': genre,
                                'artist': artist,
                                'title': title,
                                'language': language,
                                'folder_type': folder_type
                            }
                            
                            genre_list.add(genre)
                            artist_list.add(artist)
    
    return metadata_dict, sorted(list(genre_list)), sorted(list(artist_list))

def create_genre_mapping(metadata_dict, genre_list):
    genre_to_idx = {g: i for i, g in enumerate(genre_list)}
    
    # Create mapping for all files
    genre_encoding = {}
    for filename, meta in metadata_dict.items():
        genre = meta['genre']
        genre_idx = genre_to_idx.get(genre, 0)
        
        # One-hot encoding
        one_hot = np.zeros(len(genre_list))
        one_hot[genre_idx] = 1
        
        genre_encoding[filename] = {
            'genre': genre,
            'genre_idx': genre_idx,
            'genre_one_hot': one_hot.tolist()
        }
    
    return genre_encoding, genre_to_idx

def create_language_mapping(metadata_dict):
    languages = sorted(set([m['language'] for m in metadata_dict.values()]))
    lang_to_idx = {l: i for i, l in enumerate(languages)}
    
    language_encoding = {}
    for filename, meta in metadata_dict.items():
        lang = meta['language']
        lang_idx = lang_to_idx.get(lang, 0)
        
        # One-hot encoding
        one_hot = np.zeros(len(languages))
        one_hot[lang_idx] = 1
        
        language_encoding[filename] = {
            'language': lang,
            'language_idx': lang_idx,
            'language_one_hot': one_hot.tolist()
        }
    
    return language_encoding, lang_to_idx, languages

if __name__ == "__main__":
    print("="*60)
    print("EXTRACTING GENRE AND METADATA FROM DATASET")
    print("="*60 + "\n")
    
    # Extract all metadata
    metadata_dict, genre_list, artist_list = extract_metadata_from_files()
    
    print(f"\nTotal files processed: {len(metadata_dict)}")
    print(f"Unique genres: {len(genre_list)}")
    print(f"Unique artists: {len(artist_list)}")
    
    # Genre statistics
    genre_counts = defaultdict(int)
    for meta in metadata_dict.values():
        genre_counts[meta['genre']] += 1
    
    print(f"\nGenre Distribution")
    for genre, count in sorted(genre_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {genre}: {count}")
    
    # Language statistics
    lang_counts = defaultdict(int)
    for meta in metadata_dict.values():
        lang_counts[meta['language']] += 1
    
    print(f"\nLanguage Distribution")
    for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
        print(f"  {lang}: {count}")
    
    # Create encodings
    print("\nCreating Encodings")
    genre_encoding, genre_to_idx = create_genre_mapping(metadata_dict, genre_list)
    language_encoding, lang_to_idx, languages = create_language_mapping(metadata_dict)
    
    print(f"Created genre encoding: {len(genre_list)} genres")
    print(f"Created language encoding: {len(languages)} languages")
    
    # Save all mappings
    output_dir.mkdir(exist_ok=True)
    
    # Save as JSON
    with open(output_dir / "metadata_full.json", 'w') as f:
        json.dump(metadata_dict, f, indent=2)
    
    with open(output_dir / "genre_encoding.json", 'w') as f:
        json.dump(genre_encoding, f, indent=2)
    
    with open(output_dir / "language_encoding.json", 'w') as f:
        json.dump(language_encoding, f, indent=2)
    
    with open(output_dir / "genre_to_idx.json", 'w') as f:
        json.dump(genre_to_idx, f, indent=2)
    
    with open(output_dir / "lang_to_idx.json", 'w') as f:
        json.dump(lang_to_idx, f, indent=2)
    
    # Save genre list
    with open(output_dir / "genre_list.txt", 'w') as f:
        for genre in genre_list:
            f.write(genre + "\n")
    
    print(f"\nSaved metadata_full.json")
    print(f"Saved genre_encoding.json")
    print(f"Saved language_encoding.json")
    print(f"Saved genre_to_idx.json")
    print(f"Saved lang_to_idx.json")
    print(f"Saved genre_list.txt")
    
    # Create summary DataFrame
    df_list = []
    for filename, meta in metadata_dict.items():
        df_list.append({
            'filename': filename,
            'genre': meta['genre'],
            'artist': meta['artist'],
            'title': meta['title'],
            'language': meta['language']
        })
    
    df = pd.DataFrame(df_list)
    df.to_csv(output_dir / "metadata_summary.csv", index=False)
    print(f"Saved metadata_summary.csv")
    
    print(f"\n{'='*60}")
    print("METADATA EXTRACTION COMPLETE")
    print(f"{'='*60}")
