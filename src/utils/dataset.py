import os
import librosa
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "jam-alt-lines",
    "pure"
)

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURE_CACHE = os.path.join(RESULTS_DIR, "audio_features.npy")
# Audio / feature parameters

SAMPLE_RATE = 22050
N_MFCC = 20
MAX_LEN = 300   # time steps

# MFCC extraction
def extract_mfcc(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)

    # Pad / truncate
    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_LEN - mfcc.shape[1])),
            mode="constant"
        )
    else:
        mfcc = mfcc[:, :MAX_LEN]

    return mfcc


# Full dataset extraction
def load_audio_dataset():
    X = []
    files = []

    print("Looking for data in:", DATA_DIR)

    for root, _, filenames in os.walk(DATA_DIR):
        for fname in filenames:
            if fname.lower().endswith((".wav", ".flac", ".mp3")):
                path = os.path.join(root, fname)
                mfcc = extract_mfcc(path)
                X.append(mfcc.flatten())
                files.append(path)

    X = np.array(X)
    return X, files


# Cached feature loader (FAST, recommended)
def load_or_extract_features():
    if os.path.exists(FEATURE_CACHE):
        print("Loading cached features...")
        return np.load(FEATURE_CACHE)

    print("Extracting features (first run only)...")
    X, _ = load_audio_dataset()
    np.save(FEATURE_CACHE, X)
    print("Features cached at:", FEATURE_CACHE)
    return X

if __name__ == "__main__":
    X, files = load_audio_dataset()
    print("Feature matrix shape:", X.shape)
    print("Number of audio files:", len(files))
