# DS-EM and clustering

Run commands are in the root README. Both scripts take `--input` and `--output` paths and accept gzipped JSONL.

**DS-EM:** GPT-OSS 20B, Gemma 4 31B, Nemotron 3 Super 120B; diagonal/off-diagonal pseudocounts 2.0/0.5, prior smoothing 0.001, likelihood tolerance 1e-6, maximum 100 iterations. Missing outputs contribute no vote. False-positive decisions apply across both dimensions; human-verified judgments are retained. Outputs: `annotations.jsonl` and `run.json`.

Gold initialization uses `--gold-set /path/to/gold.json`, which accepts `[{"match_id":"...","task_type":"Code Implementation","contribution_type":"Implementation"}]`. Use the 400 non-FP initialization records, excluding evaluation records. Gold labels initialize parameters only. The original CSV is preserved, but its unambiguous 400-record ID mapping is unavailable; without this option, initialization uses model votes. The supplied historical results used different initialization/stopping settings and are not overwritten by a refit.

**Clustering:** BGE-base-en-v1.5 embeddings; UMAP (10 neighbors, 10 components, min distance 0.2); HDBSCAN (minimum cluster size 10, minimum samples 5); English stop-word removal and bi-/trigram c-TF-IDF. First execution downloads the embedding model and WordNet. Outputs include prepared messages, topic assignments, topic information, and counts. Use `--prepare-only` to check filtering, or `--annotations /path/to/ds_em/annotations.jsonl` to cluster a new DS-EM run instead of the saved annotations.
