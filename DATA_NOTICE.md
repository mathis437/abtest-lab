# Data notice

This repository does **not** contain the experiment data.

The real-data analysis uses the "Marketing A/B Testing" dataset (Kaggle, by faviovaz). I found no licence stated on the pages I consulted, so I do not redistribute it. `python -m abtest fetch` downloads a public mirror (a release asset of `jszymon/uplift_sklearn_data`) into `data/cache/`, which is git-ignored, and refuses to continue unless the SHA-256 matches the one recorded in `data/UPSTREAM.json`.

Everything committed here is code, the analysis plan, the lock, the access log, and aggregate results (counts, rates, intervals, p-values). No row-level data is committed. The dataset is anonymous and contains no personal information beyond a user id.
