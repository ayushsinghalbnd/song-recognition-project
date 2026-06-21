import os
import pickle
from audio_utilities import *

db = {}

folder = "songs"
song_files = os.listdir(folder)

print("Total Songs:", len(song_files))

for i, song in enumerate(song_files):
    p = os.path.join(folder, song)

    print(f"[{i+1}/{len(song_files)}] Processing: {song}")

    y, sr = load_audio(p, duration=None)
    S_db = create_spectrogram(y, sr)
    peaks = find_peaks(S_db)
    hashes = generate_hashes(peaks)

    for h, t in hashes:
        if h not in db:
            db[h] = []
        db[h].append((song, t))

print("\nTotal Unique Hashes:", len(db))

os.makedirs("fingerprints", exist_ok=True)

print("Saving database...")

with open("fingerprints/db.pkl", "wb") as f:
    pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Database Saved!")