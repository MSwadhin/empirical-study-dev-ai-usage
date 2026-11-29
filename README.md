# An Empirical Study of the Characteristics and Evolution of Self-Admitted AI Usage in GitHub Repositories: Evidence from Code Comments and Associated Code Blocks

Replication package: **35,278 comment–code blocks**, three LLM annotations and final DS-EM labels, **500 original human annotations**, prompts, and commit links. The corpus contains **7,933 false positives** and **27,345 retained instances**. Repository star counts support the popularity analysis.

- `dataset/`: full corpus and subsets with/without first-change commits; [schema](dataset/SCHEMA.md) and counts in `summary.json`.
- `human_annotations/`, `llm_annotation_prompts/`: existing human judgments, guidelines, and prompts, preserved unchanged.
- `scripts/`: DS-EM and clustering, plus the existing extraction and annotation scripts.

## Run (Python 3.11)

Replace the absolute paths below. Commands work from any directory; use new output directories.

```sh
pip install -r /path/to/package/requirements.txt
python /path/to/package/scripts/dawid_skene.py --input /path/to/package/dataset/comment_codeblock_dataset.jsonl.gz --output /path/to/output/ds_em
python /path/to/package/scripts/cluster_first_change_commits.py --input /path/to/package/dataset/comment_codeblock_dataset.jsonl.gz --output /path/to/output/clustering
```

See [script notes](scripts/README.md) for optional gold initialization and new-run inputs. Saved study annotations are preserved; refitting may produce different results. Clustering prepares **10,021 messages** from **12,996 first-change records** after excluding **2,812** linked false positives and **163** short messages. Topic interpretation and grouping remain manual.
