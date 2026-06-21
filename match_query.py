import os
import pickle
from collections import Counter
from audio_utilities import *

with open("fingerprints/db.pkl", "rb") as f:
    db = pickle.load(f)

folder = "queries"
q = os.path.join(folder, os.listdir(folder)[0])

print("Query:", q)

y, sr = load_audio(q, duration=None)
S_db = create_spectrogram(y, sr)

peaks = find_peaks(S_db)
hashes = generate_hashes(peaks)

print("Peaks:", len(peaks))
print("Hashes:", len(hashes))

votes = Counter()

for h, q_off in hashes:
    if h in db:
        for song, db_off in db[h]:
            d = db_off - q_off
            votes[(song, d)] += 1

scores = {}

for (song, d), cnt in votes.items():
    if song not in scores:
        scores[song] = cnt
    else:
        scores[song] = max(scores[song], cnt)

print("\nTop Song Matches:\n")

top = sorted(scores.items(), key=lambda x: x[1], reverse=True)

for song, cnt in top[:10]:
    print(song, "->", cnt)

if len(scores) == 0:
    print("\nNo Match Found")
else:
    ans, conf = max(scores.items(), key=lambda x: x[1])

    print("\nDetected Song:")
    print(ans)

    print("\nConfidence:")
    print(conf)