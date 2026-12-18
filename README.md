# ih-booster-song-recommender

A Streamlit application that recommends songs using unsupervised ML.

Type a song, pick a match, and the app suggests three songs from the same K-Means cluster (k = 7).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Push this repo to GitHub.
2. In Streamlit Community Cloud, create an app from this repo.
3. Set the main file to `app.py`.
4. No secrets are required. Deezer and ReccoBeats are public.
