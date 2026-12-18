# Song recommender.
# Read this file from top to bottom.
# Search by song, artist, album, combined keywords, or a supported mood.
# Pick a matching song, then recommend three songs from the same audio cluster.
# Changing the search or selected song clears the old recommendations.
# Streamlit refreshes the results automatically; no browser reload is needed.
# The "Hit songs" tab also shows Deezer's current worldwide chart.

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
import unicodedata

import pandas as pd
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# The nine numbers the model was trained on. The order has to match the scaler.
FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

# Ask Deezer for more songs than we show. Some will have no audio features.
DEEZER_LIMIT = 20

# How many songs to recommend from the cluster.
N_RECOMMENDATIONS = 3

# How many clusters K-Means makes. 3 is the k we chose in notebook 10.4.
N_CLUSTERS = 3

# These names describe the three existing model labels. Do not reorder them.
CLUSTER_NAMES = {
    0: "Groovy and Bright",
    1: "Mellow and Acoustic",
    2: "Loud and Driving",
}

# Mood searches use the requested cluster descriptions, not invented audio data.
# Song/artist/album matches take priority, so an artist called Bright Eyes is
# still treated as an artist rather than as the mood "bright".
MOOD_WORDS = {
    0: {"groovy", "bright", "happy", "upbeat", "dance", "dancing", "cheerful", "funky"},
    1: {"mellow", "acoustic", "calm", "chill", "relaxing", "relaxed", "soft", "peaceful"},
    2: {"loud", "driving", "energetic", "intense", "powerful", "workout", "high", "energy"},
}

# How many chart songs to ask Deezer for. ReccoBeats takes up to 40 ISRCs
# in one request, so this has to stay at 40 or below.
HITS_LIMIT = 30

# How many hit songs to show in the "Hit songs" tab, and next to a recommendation.
N_HITS_SHOWN = 10
N_HITS_IN_CLUSTER = 3

# The chart changes slowly, so we keep it for one hour (in seconds).
HITS_CACHE_SECONDS = 3600

# Keep this app in the Gnod_song_recommender project root and the catalog in
# its data folder. Resolve from the app location, not the terminal's folder.
# This works on Windows and after uploading the same structure to GitHub.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_FILE = DATA_DIR / "gnod_songs.csv"


@st.cache_resource
def load_catalog():
    """Load the songs, then train the scaler and the K-Means model on them.

    Streamlit runs this whole file again on every click. The cache means
    we read the file and train only the first time.
    """
    songs = pd.read_csv(CSV_FILE)
    songs = songs.dropna(subset=["id", "song", "artist"] + FEATURES).reset_index(drop=True)
    songs["id"] = songs["id"].astype(str)

    # Scale first. Tempo and loudness are much bigger than the other features,
    # so without scaling they would decide the cluster by themselves.
    scaler = StandardScaler().fit(songs[FEATURES])
    scaled = scaler.transform(songs[FEATURES])

    # random_state makes the clusters the same every time the app starts.
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42).fit(scaled)

    # The csv has no cluster column. Add the one the model found.
    songs["cluster"] = kmeans.labels_
    return songs, scaler, kmeans


def cluster_label(number):
    """Show only the descriptive name in results, filters, and chart rows."""
    return CLUSTER_NAMES[number]


def normalise(text):
    """Ignore accents, case, and punctuation when matching search text."""
    text = unicodedata.normalize("NFKD", str(text)).casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", text))


def search_text(query):
    """Accept short prompts such as 'songs by Adele' as well as plain names."""
    return re.sub(
        r"^(?:songs? by|music by|tracks? by|artist\s*:|album\s*:|track\s*:|song\s*:)\s*",
        "", query.strip(), flags=re.IGNORECASE,
    ).strip().strip('"')


def mood_cluster(query):
    """Recognise the named clusters and simple mood phrases such as 'calm music'."""
    text = normalise(query)
    for number, name in CLUSTER_NAMES.items():
        if text in {normalise(name), f"cluster {number}"}:
            return number
    filler = {"a", "an", "and", "some", "music", "song", "songs", "please", "mood"}
    words = set(text.split()) - filler
    for number, keywords in MOOD_WORDS.items():
        if words and words <= keywords:
            return number
    return None


def catalog_matches(query, songs):
    """Search the local catalog without needing an internet connection.

    Each keyword can match any available metadata column. Optional album,
    genre, and year columns are searched only when they exist in the CSV.
    The audio features already in the catalog are kept for the model.
    """
    columns = [name for name in ("song", "artist", "album", "genre", "year") if name in songs]
    metadata = songs[columns].fillna("").astype(str).agg(" ".join, axis=1).map(normalise)
    phrase = normalise(query)
    words = phrase.split()
    # Prefer the complete phrase. Otherwise, match keywords across fields.
    # A one-letter artist name must match a word, not the A in every 'album'.
    mask = metadata.map(lambda text: bool(phrase) and f" {phrase} " in f" {text} ")
    if not mask.any():
        def matches_words(text):
            tokens = text.split()
            return bool(words) and all(
                word in tokens if len(word) == 1 or word.isdecimal()
                else any(word in token for token in tokens)
                for word in words
            )
        mask = metadata.map(matches_words)
    rows = songs.loc[mask].drop_duplicates("id").head(DEEZER_LIMIT)
    return catalog_to_matches(rows)


def catalog_to_matches(rows):
    """Give local songs the same fields as songs found through the APIs."""
    return [
        {"title": row["song"], "artist": row["artist"], "spotify_id": str(row["id"]),
         "features": {name: row[name] for name in FEATURES}}
        for _, row in rows.iterrows()
    ]


def get_json(url, params=None, timeout=15):
    """Check HTTP errors and API errors, including errors sent with HTTP 200."""
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or data.get("error"):
        raise requests.RequestException("The music service returned an error.")
    return data


def deezer_tracks(tracks):
    """Resolve missing ISRCs before looking up audio features.

    Deezer search results often omit the ISRC. Fetch the track detail instead
    of dropping every such result. Four parallel lookups keep searches quick.
    """
    def resolve(track):
        isrc = track.get("isrc") or isrc_of_track(track.get("id"))
        if not isrc:
            return None
        return {"title": track.get("title") or "",
                "artist": (track.get("artist") or {}).get("name") or "",
                "album": (track.get("album") or {}).get("title") or "",
                "isrc": isrc}

    songs, seen = [], set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for song in pool.map(resolve, tracks):
            if song and song["isrc"] not in seen:
                seen.add(song["isrc"])
                songs.append(song)
    return songs


def search_deezer(query):
    """Ask Deezer for songs that match the text.

    A track without an ISRC is skipped. ReccoBeats needs that code
    to look up audio features.
    """
    data = get_json(
        "https://api.deezer.com/search",
        params={"q": query, "limit": DEEZER_LIMIT},
    )
    return deezer_tracks(data.get("data", []))


@st.cache_data(ttl=HITS_CACHE_SECONDS, show_spinner=False)
def isrc_of_track(track_id):
    """The ISRC from a Deezer track page, or None if we cannot get it.

    Songs on the chart may come without an ISRC. The track page has it.
    """
    if not track_id:
        return None
    try:
        data = get_json(
            "https://api.deezer.com/track/" + str(track_id),
            timeout=10,
        )
        return data.get("isrc")
    except requests.RequestException:
        # One missing song should not stop the whole chart.
        return None


def deezer_chart():
    """The songs on Deezer's worldwide chart, the most popular first.

    Same shape as search_deezer: title, artist and ISRC.
    """
    data = get_json(
        "https://api.deezer.com/chart/0/tracks",
        params={"limit": HITS_LIMIT},
    )
    return deezer_tracks(data.get("data", []))


def audio_features_by_isrc(isrcs):
    """Audio features from ReccoBeats, one row per ISRC it knows.

    Songs ReccoBeats does not know are missing from the result.
    """
    if not isrcs:
        return {}

    # One request can take up to 40 ISRCs. We never send more than HITS_LIMIT.
    data = get_json(
        "https://api.reccobeats.com/v1/audio-features",
        params={"ids": ",".join(isrcs)},
    )

    found = {}
    for feature in data.get("content", []):
        # One ISRC can come back more than once. Keep the first row.
        code = feature.get("isrc")
        if code and code not in found:
            found[code] = feature
    return found


def add_features(deezer_songs):
    """Keep the Deezer songs that have all nine audio features, and add the numbers.

    Used for the search results and for the chart.
    Without the features the model cannot choose a cluster.
    """
    if not deezer_songs:
        return []

    features_by_isrc = audio_features_by_isrc([song["isrc"] for song in deezer_songs])

    ready = []
    for song in deezer_songs:
        feature = features_by_isrc.get(song["isrc"])
        if feature is None:
            continue

        # Skip the song if any of the nine numbers is missing.
        try:
            numbers = {name: float(feature[name]) for name in FEATURES}
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in numbers.values()):
            continue

        # href is a Spotify link. The last part is the id the player needs.
        href = feature.get("href") or ""
        spotify_id = href.rstrip("/").split("/")[-1].split("?")[0]
        if not re.fullmatch(r"[A-Za-z0-9]{22}", spotify_id):
            continue

        ready.append(
            {
                "title": song["title"],
                "artist": song["artist"],
                "album": song.get("album", ""),
                "spotify_id": spotify_id,
                "features": numbers,
            }
        )
    return ready


def songs_with_features(query, songs):
    """Find playable seeds by metadata first, then by a supported mood.

    Local results still work when either music service is unavailable. External
    matches are kept only when real audio features and a Spotify ID are found.
    """
    # An explicit artist/album/title prefix takes priority over mood keywords.
    is_metadata_query = search_text(query) != query.strip()
    query = search_text(query)
    if not normalise(query):
        return [], "Enter a song, artist, album, or mood, then click Search."
    ready = catalog_matches(query, songs)
    mood = None if is_metadata_query else mood_cluster(query)
    if not ready and mood is not None:
        rows = songs[songs["cluster"] == mood].drop_duplicates("id")
        rows = rows.sample(min(DEEZER_LIMIT, len(rows)))
        return catalog_to_matches(rows), f"Mood matches: {cluster_label(mood)}. Pick a song below."

    note = ""
    if len(ready) < DEEZER_LIMIT:
        try:
            external = add_features(search_deezer(query))
            seen = {song["spotify_id"] for song in ready}
            for song in external:
                if song["spotify_id"] not in seen:
                    ready.append(song)
                    seen.add(song["spotify_id"])
        except requests.RequestException:
            if not ready:
                return [], "The online search is unavailable and no catalog match was found. Try another song, artist, or mood."
            note = "Showing catalog matches; the online music search is temporarily unavailable."
    if not ready:
        return [], "No matching songs with audio features were found. Try a song, artist, album, or mood such as acoustic."
    return ready[:DEEZER_LIMIT], note


@st.cache_data(ttl=HITS_CACHE_SECONDS)
def load_hits(_scaler, _kmeans):
    """The chart songs with audio features, each one with its cluster.

    The cache keeps the chart for an hour, so we do not call Deezer and
    ReccoBeats on every click. The underscore tells Streamlit not to hash the models.
    """
    hits = add_features(deezer_chart())
    if not hits:
        return []

    # Put every chart song in a cluster with the same scaler and model as the catalog.
    rows = []
    for song in hits:
        rows.append(song["features"])
    scaled = _scaler.transform(pd.DataFrame(rows)[FEATURES])
    clusters = _kmeans.predict(scaled)

    for song, cluster in zip(hits, clusters):
        song["cluster"] = int(cluster)
    return hits


def get_hits(scaler, kmeans):
    """The chart, or an empty list and a note if Deezer or ReccoBeats did not answer."""
    try:
        with st.spinner("Loading the chart..."):
            return load_hits(scaler, kmeans), ""
    except requests.RequestException:
        return [], "The chart did not respond. Try again later."


def recommend(chosen, songs, scaler, kmeans):
    """Put the chosen song in a cluster and pick songs from that cluster.

    Returns the picks and the cluster number.
    """
    # One row, with the columns in the same order as when the model was trained.
    row = pd.DataFrame([chosen["features"]])
    row = row[FEATURES]

    scaled = scaler.transform(row)
    cluster = int(kmeans.predict(scaled)[0])

    same_cluster = songs[songs["cluster"] == cluster]
    # Don't recommend the song the user just picked, if it is already in the catalog.
    same_cluster = same_cluster[same_cluster["id"] != chosen["spotify_id"]]

    n = min(N_RECOMMENDATIONS, len(same_cluster))
    if n == 0:
        picks = same_cluster
    else:
        # No fixed seed: each click can return a different three songs.
        picks = same_cluster.sample(n)

    return picks, cluster


def show_player(spotify_id):
    """Spotify's public player. No API key."""
    url = "https://open.spotify.com/embed/track/" + spotify_id
    if hasattr(st, "iframe"):
        # Newer Streamlit versions.
        st.iframe(url, height=152)
    else:
        st.components.v1.iframe(url, height=152)


# --- Session state and automatic refresh ---


def reset_recommendations():
    """Clear everything that belongs to the previously selected song.

    Streamlit runs callbacks before rendering the next page. Clearing the
    stored results here removes the old players automatically on that rerun.
    Keep the search matches so the user can choose another song from the list.
    """
    st.session_state.recommendations = None
    st.session_state.recommendation_cluster = None
    st.session_state.recommendation_for = None
    st.session_state.recommendation_query = None
    st.session_state.recommendation_title = ""


def reset_search():
    """Clear old matches, selection, and recommendations for a new search.

    Called when the search input changes (Enter or leaving the field) and
    when Search is clicked, including repeated searches for the same text.
    Assigning zero resets the dropdown before it is rendered again.
    """
    reset_recommendations()
    st.session_state.matches = []
    st.session_state.search_note = ""
    st.session_state.search_query = ""
    st.session_state.song_choice = 0


def main():
    """Render the app. Each user interaction automatically reruns this function."""
    st.set_page_config(page_title="Song recommender", page_icon="🎵")
    st.title("🎵 Song recommender")
    st.caption("Find your next song by title, artist, album, or mood.")

    try:
        songs, scaler, kmeans = load_catalog()
    except (OSError, ValueError, KeyError) as error:
        st.error("The song catalog could not be loaded. Keep this app in the project root and include data/gnod_songs.csv in the same project or GitHub repository. The CSV needs song, artist, id, and all nine audio feature columns.")
        st.caption(str(error))
        st.stop()

    # These defaults are set only once per session. The data/model cache stays
    # intact when we clear a search, so each new recommendation refreshes quickly.
    defaults = {
        "query": "", "matches": [], "search_note": "", "search_query": "",
        "song_choice": 0, "recommendations": None, "recommendation_cluster": None,
        "recommendation_for": None, "recommendation_query": None, "recommendation_title": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    with st.expander("Explore the three music clusters"):
        for number in CLUSTER_NAMES:
            st.write(cluster_label(number))

    tab_similar, tab_hits = st.tabs(["Similar songs", "Hit songs"])

    # --- Tab 1: find a seed, choose it, and recommend similar songs ---
    with tab_similar:
        query = st.text_input(
            "Search for a song, artist, album, or mood",
            key="query", on_change=reset_search,
            placeholder="e.g. Hello, Adele, Abbey Road, or calm music",
        )
        st.caption("Enter a title, an artist, combined keywords, or a mood such as groovy, acoustic, or energetic. Then click Search.")

        if st.button("Search", key="search_button", on_click=reset_search):
            query = query.strip()
            if not query:
                st.session_state.search_note = "Enter a song, artist, album, or mood, then click Search."
            else:
                with st.spinner("Looking up songs..."):
                    matches, note = songs_with_features(query, songs)
                st.session_state.matches = matches
                st.session_state.search_note = note
                st.session_state.search_query = query

        if st.session_state.search_note:
            st.info(st.session_state.search_note)

        matches = st.session_state.matches
        chosen = None
        if matches:
            # Index options distinguish two different recordings even if their
            # title and artist labels happen to be identical.
            def song_label(index):
                song = matches[index]
                label = song["title"] + " — " + song["artist"]
                if song.get("album"):
                    label += " · " + song["album"]
                return label

            choice = st.selectbox(
                "Pick a song", list(range(len(matches))), format_func=song_label,
                key="song_choice", on_change=reset_recommendations,
            )
            chosen = matches[choice]

            if st.button("Recommend", key="recommend_button", on_click=reset_recommendations):
                picks, cluster = recommend(chosen, songs, scaler, kmeans)
                # Store this result together with its seed and search. Subsequent
                # unrelated interactions keep it, while a changed seed clears it.
                st.session_state.recommendations = picks[["song", "artist", "id"]].to_dict("records")
                st.session_state.recommendation_cluster = cluster
                st.session_state.recommendation_for = chosen["spotify_id"]
                st.session_state.recommendation_query = st.session_state.search_query
                st.session_state.recommendation_title = chosen["title"] + " — " + chosen["artist"]

        recommendations = st.session_state.recommendations
        # Extra ownership check: results must belong to this exact selected song
        # AND search, so stale players cannot appear under a different selection.
        is_current = (
            chosen is not None
            and st.session_state.recommendation_for == chosen["spotify_id"]
            and st.session_state.recommendation_query == st.session_state.search_query
            and st.session_state.search_query == query.strip()
        )
        if recommendations is not None and is_current:
            cluster = st.session_state.recommendation_cluster
            st.subheader("Songs you might like")
            st.write("Based on **" + st.session_state.recommendation_title + "**")
            st.caption(cluster_label(cluster))

            if not recommendations:
                st.info("No other songs in this cluster.")
            for song in recommendations:
                st.write("**" + song["song"] + "** — " + song["artist"])
                show_player(str(song["id"]))

            # Related chart songs use the new recommendation's cluster too.
            st.subheader("Hit songs: " + CLUSTER_NAMES[cluster])
            hits, hits_note = get_hits(scaler, kmeans)
            if hits_note:
                st.caption(hits_note)
            else:
                same_cluster_hits = [
                    hit for hit in hits
                    if hit["cluster"] == cluster and hit["spotify_id"] != chosen["spotify_id"]
                ]
                if not same_cluster_hits:
                    st.caption("No song on the chart is in this cluster right now.")
                for hit in same_cluster_hits[:N_HITS_IN_CLUSTER]:
                    st.write("**" + hit["title"] + "** — " + hit["artist"])
                    show_player(hit["spotify_id"])

    # --- Tab 2: current chart, with the same descriptive cluster names ---
    with tab_hits:
        st.write("What people listen to right now: Deezer's worldwide chart.")
        hits, hits_note = get_hits(scaler, kmeans)
        if hits_note:
            st.info(hits_note)
        elif not hits:
            st.info("None of the chart songs have audio features right now.")
        else:
            cluster_numbers = sorted({hit["cluster"] for hit in hits})
            hit_filter = st.selectbox(
                "Show hits from", [None] + cluster_numbers, key="hit_filter",
                format_func=lambda number: "All clusters" if number is None else cluster_label(number),
            )
            shown = [hit for hit in hits if hit_filter is None or hit["cluster"] == hit_filter]
            for hit in shown[:N_HITS_SHOWN]:
                st.write("**" + hit["title"] + "** — " + hit["artist"] + " · " + cluster_label(hit["cluster"]))
                show_player(hit["spotify_id"])


# The guard also lets the search/model functions be checked without opening a UI.
if __name__ == "__main__":
    main()
