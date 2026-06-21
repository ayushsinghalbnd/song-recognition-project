import os
import pickle
import tempfile
from collections import Counter

import librosa.display
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from audio_utilities import load_audio, create_spectrogram, find_peaks, generate_hashes


with open("fingerprints/db.pkl", "rb") as f:
    db = pickle.load(f)


st.set_page_config(page_title="Song Identifier", layout="wide")
st.title("Song Recognition App")


def run_match(path):
    y, sr = load_audio(path, duration=None)
    spec = create_spectrogram(y, sr)
    pts = find_peaks(spec)
    hs = generate_hashes(pts)

    votes = Counter()
    for h, q_off in hs:
        if h not in db:
            continue
        for song, s_off in db[h]:
            votes[(song, s_off - q_off)] += 1

    best = {}
    for (song, shift), cnt in votes.items():
        if song not in best or cnt > best[song]:
            best[song] = cnt

    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
    return y, sr, spec, pts, hs, votes, ranked


def strip_ext(name):
    return os.path.splitext(name)[0]


def save_temp(uploaded):
    ext = os.path.splitext(uploaded.name)[1]
    if not ext:
        ext = ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
        f.write(uploaded.read())
        return f.name


def draw_spec(spec, sr):
    fig, ax = plt.subplots(figsize=(12, 5))
    img = librosa.display.specshow(spec, sr=sr, x_axis="time", y_axis="hz", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Query Spectrogram")
    return fig


def draw_constellation(peaks):
    t = [x for x, _ in peaks]
    f = [y for _, y in peaks]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.scatter(t, f, s=5, c="black")
    ax.set_title("Constellation Map")
    ax.set_xlabel("Time Bin")
    ax.set_ylabel("Frequency Bin")
    return fig


def draw_hist(votes, song):
    d = {}
    for (s, shift), cnt in votes.items():
        if s == song:
            d[shift] = cnt

    if not d:
        return None

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(list(d.keys()), list(d.values()))
    ax.set_title(f"Offset Histogram: {song}")
    ax.set_xlabel("Offset")
    ax.set_ylabel("Votes")
    return fig


tab1, tab2 = st.tabs(["Single Clip Mode", "Batch Mode"])

with tab1:
    st.header("Single Clip Recognition")

    up = st.file_uploader(
        "Upload a query clip",
        type=["mp3", "wav"],
        key="single"
    )

    if up is not None:
        st.audio(up)
        temp = save_temp(up)

        with st.spinner("Processing..."):
            y, sr, spec, peaks, hashes, votes, matches = run_match(temp)

        os.remove(temp)

        st.subheader("Recognition Result")

        if not matches:
            st.error("No match found.")
        else:
            song, score = matches[0]
            st.success(f"Detected Song: {song}")
            st.write(f"Confidence: {score}")

        st.write(f"Peaks detected: {len(peaks)}")
        st.write(f"Hashes generated: {len(hashes)}")

        st.subheader("Spectrogram")
        st.pyplot(draw_spec(spec, sr))

        st.subheader("Constellation Map")
        st.pyplot(draw_constellation(peaks))

        st.subheader("Offset Histogram for Best Match")
        if matches:
            fig = draw_hist(votes, matches[0][0])
            if fig is not None:
                st.pyplot(fig)

        st.subheader("Top Matches")
        for song, score in matches[:10]:
            st.write(f"{song} -> {score}")


with tab2:
    st.header("Batch Recognition")

    files = st.file_uploader(
        "Upload multiple query clips",
        type=["mp3", "wav"],
        accept_multiple_files=True,
        key="batch"
    )

    if files:
        out = []

        with st.spinner("Processing batch..."):
            for up in files:
                temp = save_temp(up)
                _, _, _, _, _, _, matches = run_match(temp)
                os.remove(temp)

                pred = "No Match"
                if matches:
                    pred = strip_ext(matches[0][0])

                out.append({
                    "filename": up.name,
                    "prediction": pred
                })

        df = pd.DataFrame(out)

        st.subheader("Batch Results")
        st.dataframe(df)

        st.download_button(
            "Download results.csv",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="results.csv",
            mime="text/csv"
        )