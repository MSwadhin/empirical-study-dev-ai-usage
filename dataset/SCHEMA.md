# Dataset

Gzipped JSONL files contain the full corpus (`comment_codeblock_dataset`, 35,278), the first-change subset (`comment_codeblock_first_change_dataset`, 12,996), and its complement (`comment_codeblock_without_first_change_dataset`, 22,282). The 22,282-record complement comprises 21,660 records with no detected modification and 622 unresolved cases, as reported in the paper. Existing record fields and values are preserved.

- `match_id`, `trace_id`, `repo_full_name`, `path`, `language`, `file_url`, `comment`, `code_block`: original identifiers, source links, and content.
- `timestamp`, `month`, `year`: recorded introduction date; missing values are null.
- `repository_stars`: stars at metadata collection, not necessarily at code introduction; unavailable counts are null.
- `annotations.task_type` / `.contribution_type`: normalized `llm_annotations`, `raw_llm_outputs`, final `ds_em_annotation`, underlying `ds_em_estimate`, confidence/posterior, and decision source. Confidence/posterior describe the estimate before shared false-positive decisions and human verification.
- `human_verified_false_positive`: identifies the 500 additional verified false positives, distinct from the original human annotation set.
- Introduction and first-change commit IDs, URLs, dates, and first-change messages: traceability fields; absent links are null.

`summary.json` contains counts; `provenance.json` contains file hashes. Human judgments remain in `human_annotations/`; duplicate comment text is not used to infer an ID mapping.
