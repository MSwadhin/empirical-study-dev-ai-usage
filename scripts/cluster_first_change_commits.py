#!/usr/bin/env python3
"""Cluster first-change commit messages associated with retained comment–code blocks."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ds', ROOT / 'scripts' / 'dawid_skene.py')
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Combined dataset JSON, JSONL, JSONL.GZ, or ZIP')
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--annotations', help='Optional annotations.jsonl from a new DS-EM run')
    parser.add_argument('--embedding-model', default='BAAI/bge-base-en-v1.5')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory must be empty')
    rows = ds.read_records(args.input)
    if args.annotations:
        records = ds.read_records(args.annotations)
        annotations = {r['match_id']: r['annotations'] for r in records}
        if len(annotations) != len(records) or set(annotations) != {r['match_id'] for r in rows}:
            raise ValueError('Annotation IDs must match the full dataset exactly')
        for row in rows:
            row['annotations'] = annotations[row['match_id']]
    import nltk
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    try:
        lemmatizer.lemmatize('messages')
    except LookupError:
        if not nltk.download('wordnet', quiet=True):
            raise RuntimeError('Install NLTK wordnet before running')
    prepared = []
    first_changes = excluded = short = 0
    for row in rows:
        if not row.get('first_change_commit_oid'):
            continue
        first_changes += 1
        if any(row['annotations'][d]['ds_em_annotation'] == 'False Positive' for d in ds.CLASSES):
            excluded += 1
            continue
        message = str(row.get('first_change_commit_message') or '')
        cleaned = ' '.join(lemmatizer.lemmatize(t) for t in re.findall(r'[a-z0-9]+', message.lower()))
        if len(cleaned) < 4:
            short += 1
            continue
        prepared.append({**{k: row.get(k) for k in ('match_id', 'repo_full_name', 'language', 'first_change_commit_oid', 'first_change_commit_url', 'first_change_date')},
                         'raw_message': message, 'cleaned_message': cleaned})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / 'prepared_messages.jsonl', prepared)
    report = {'input_instances': len(rows), 'first_change_records': first_changes,
              'excluded_false_positive_records': excluded, 'excluded_short_messages': short,
              'prepared_records': len(prepared), 'seed': args.seed, 'embedding_model': args.embedding_model,
              'input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
              'annotations_sha256': hashlib.sha256(Path(args.annotations).read_bytes()).hexdigest() if args.annotations else None,
              'umap': {'n_neighbors': 10, 'n_components': 10, 'min_dist': 0.2, 'metric': 'cosine'},
              'hdbscan': {'min_cluster_size': 10, 'min_samples': 5, 'metric': 'euclidean'},
              'vectorizer': {'stop_words': 'english', 'ngram_range': [2, 3]},
              'prepare_only': args.prepare_only}
    if not args.prepare_only:
        import numpy as np
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP
        if len(prepared) < 12:
            raise ValueError('At least 12 prepared messages are required for these UMAP settings')
        np.random.seed(args.seed)
        docs = [r['cleaned_message'] for r in prepared]
        embeddings = SentenceTransformer(args.embedding_model).encode(docs, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
        np.save(output / 'embeddings.npy', embeddings)
        model = BERTopic(embedding_model=None,
                        umap_model=UMAP(**report['umap'], random_state=args.seed),
                        hdbscan_model=HDBSCAN(**report['hdbscan'], cluster_selection_method='eom'),
                        vectorizer_model=CountVectorizer(stop_words='english', ngram_range=(2, 3)),
                        calculate_probabilities=False, verbose=True)
        topics, _ = model.fit_transform(docs, embeddings)
        write_jsonl(output / 'topic_assignments.jsonl', [{**r, 'topic_id': int(t), 'is_noise': int(t) == -1} for r, t in zip(prepared, topics)])
        model.get_topic_info().to_json(output / 'topic_info.json', orient='records', indent=2)
        report.update(topics_excluding_noise=len(set(topics)-{-1}), noise_records=sum(int(t)==-1 for t in topics))
        report['clustered_records'] = len(topics)-report['noise_records']
    (output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')


if __name__ == '__main__':
    main()
