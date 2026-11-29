# File map

- `dataset/`: annotated full corpus, first-change subset, complement, schema, counts, and hashes.
- `human_annotations/`: unchanged 500-record human annotation CSV and coding guidelines.
- `llm_annotation_prompts/`: unchanged task and contribution prompts.
- `scripts/dawid_skene.py`: three-model annotation aggregation.
- `scripts/cluster_first_change_commits.py`: filtered first-change topic modeling.
- `scripts/extract_codeblocks_from_commits.py`, `scripts/run_llm_annotations.py`: original extraction and annotation scripts.
- `requirements.txt`: dependencies for DS-EM and clustering; run commands are in `README.md`.
