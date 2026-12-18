# Gnod song recommender

Groups songs by how they sound and recommends similar songs, plus the songs that are popular right now. A first-week data analysis for the music site Gnod: collect song data, cluster it, compare models, and put the result in a small Streamlit app.

## The problem

Gnod's recommender uses collaborative filtering, which only knows what other users liked. The CTO asked for two new options:

1. Songs that are popular around the world right now, whatever the user likes.
2. Songs that are acoustically similar to the ones the user picked.

## Data

| | |
|---|---|
| Songs | 1,000 songs from 11 genres: rock, punk, metal, soul, funk, jazz, blues, latin, reggae, flamenco, country |
| Song list | Deezer playlists, which give the title, artist and ISRC code |
| Audio features | ReccoBeats, which returns nine features per ISRC and the Spotify link |
| Features | danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo |

No API keys are needed. Check the terms of Deezer and ReccoBeats before you redistribute the data.

## Method

1. **Scale** the nine features with `StandardScaler`. Tempo (45 to 206 BPM) and loudness (-30 to +2 dB) would otherwise outweigh the features that sit between 0 and 1.
2. **Choose k.** I tested K-Means for k from 2 to 10. The metrics disagree: silhouette and Calinski-Harabasz are best at k=2, and Davies-Bouldin is best at k=7. I chose **k=3** as a compromise: it is stable across random seeds and gives three groups that can be named.
3. **Compare five algorithms** at k=3:

| Model | Silhouette | Calinski-Harabasz | Davies-Bouldin | ARI vs genre | Largest cluster | Noise |
|---|---|---|---|---|---|---|
| **K-Means** | 0.187 | 239 | 1.74 | 0.130 | 43% | 0% |
| Agglomerative, ward | 0.153 | 192 | 1.85 | 0.124 | 35% | 0% |
| Agglomerative, complete | 0.209 | 132 | 1.46 | 0.019 | 82% | 0% |
| Agglomerative, average | 0.236 | 52 | 0.95 | 0.004 | 96% | 0% |
| DBSCAN (eps=1.4, min_samples=10) | 0.282 | 52 | 0.91 | 0.021 | 94% | 33.5% |

DBSCAN and the complete and average linkages score well on some metrics only because they put almost every song in one cluster. Of the two balanced models, K-Means beats Ward on all four metrics, so K-Means is the model I use.

## Results

The three clusters, with names I gave them from each cluster's average features:

| Cluster | Songs | What it sounds like | Main genres |
|---|---|---|---|
| 0, groovy and bright | 427 | High danceability and valence | funk, reggae, latin, soul |
| 1, mellow and acoustic | 238 | Very acoustic, quiet, more instrumental | blues, flamenco, jazz |
| 2, loud and driving | 335 | High energy and loudness, almost no acoustic sound | rock, metal, punk |

**Hit rate** is the share of 5 recommended songs that have the same genre as the song the user picked, averaged over all 1,000 songs:

| Method | Hit rate |
|---|---|
| Random song from the catalogue | 9.6% |
| Random song from the same cluster | 16.1% |
| Closest songs, same cluster | 34.4% |
| Closest songs, any cluster | 35.0% |

What this means:

- Recommending by sound is about 3.6 times better than random.
- The nearest-neighbour step does the work. Restricting the search to the cluster does not improve the hit rate, but it makes results easier to explain and cheaper to search at scale.
- The cluster structure is weak (silhouette 0.187). The clusters are groups of sound, not genres: the agreement with genre is only 0.13 (ARI).

## Run the app

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

The app looks for `gnod_songs.csv` in `data/`, then in `context/`, then next to `app.py`. When it starts, it trains the scaler and K-Means (k=3) from that file.

- **Similar songs:** search for a song (Deezer), look up its audio features (ReccoBeats), find its cluster, and show 3 songs from the same cluster, plus up to 3 chart hits from that cluster.
- **Hit songs:** Deezer's worldwide chart, with each song assigned to a cluster, and a filter by cluster.

The app was tested with Streamlit 1.68, pandas 3.0, scikit-learn 1.9 and Python 3.12. The live Deezer and ReccoBeats calls were tested only with mocked responses.

## Repository structure

```
.
├── app.py                           Streamlit app
├── requirements.txt
├── data/
│   └── gnod_songs.csv               1,000 songs with audio features
├── notebooks/
│   ├── 01_data_collection.ipynb     collect the songs and audio features
│   ├── 02_clustering_methods.ipynb  K-Means, hierarchical clustering, DBSCAN
│   └── 03_clustering_metrics.ipynb  metrics, model comparison, recommender, hit rate
└── presentation/
    └── gnod_technical_review.pptx
```

## Limits and next steps

**Limits**

- Genre is only a proxy for "sounds similar", so the hit rate measures genre match, not listener satisfaction.
- The cluster structure is weak, and the catalogue has only 1,000 songs.
- The best k depends on the metric. Finer clusters (k from 4 to 10) were less stable across random seeds.
- The app picks its 3 recommendations at random from the cluster. The notebook's best method takes the closest songs by distance, so the app is less accurate than the evaluation.
- Audio features depend on ReccoBeats coverage, and Billboard is a US chart.

**Next steps**

- Make the app recommend the closest songs in the cluster, as in the notebook.
- Check that k is stable with other seeds and subsamples, and test k=2.
- Scale to a larger catalogue with approximate nearest-neighbour search.
- Combine sound with collaborative filtering in a hybrid recommender.
- Add thumbs up and down to measure real satisfaction.
