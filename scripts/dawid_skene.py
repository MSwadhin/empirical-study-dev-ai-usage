#!/usr/bin/env python3
"""Three-annotator Dawid–Skene estimation with optional gold initialization."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

MODELS = ('gpt-oss:20b', 'gemma-4:31b', 'nemotron-3-super:120b')
GENERIC = 'Generic Mention and Indeterminate Actions'
CLASSES = {
    'task_type': ['Code Implementation', 'Code Enhancement', 'Bug Identification & Fixing', 'Testing', 'Documentation', GENERIC, 'False Positive'],
    'contribution_type': ['Implementation', 'Knowledge and Concept Support', 'Artifact Generation', GENERIC, 'False Positive'],
}


def read_records(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith('.json') and not n.startswith('__MACOSX/')]
            if len(names) != 1:
                raise ValueError('Archive must contain exactly one JSON dataset')
            return json.loads(archive.read(names[0]))
    text = path.read_text(encoding='utf-8')
    return json.loads(text) if path.suffix == '.json' else [json.loads(line) for line in text.splitlines() if line.strip()]


def normalize(label):
    return GENERIC if isinstance(label, str) and label.startswith('Generic ') else label


def fit(votes, k, gold, max_iter=100, tol=1e-6):
    """Gold labels initialize parameters only; missing votes contribute no likelihood."""
    n, m = votes.shape
    smoothing = np.full((k, k), 0.5)
    np.fill_diagonal(smoothing, 2.0)
    posterior = np.zeros((n, k))
    for c in range(k):
        posterior[:, c] = (votes == c).sum(axis=1)
    totals = posterior.sum(axis=1, keepdims=True)
    posterior = np.divide(posterior, totals, out=np.full_like(posterior, 1/k), where=totals != 0)
    if gold:
        selected = np.array(sorted(gold))
        posterior[:] = 0
        posterior[selected, [gold[i] for i in selected]] = 1
    previous = None
    converged = False
    for iteration in range(1, max_iter + 1):
        prior = posterior.sum(axis=0) + 1e-3
        prior /= prior.sum()
        confusion = np.empty((m, k, k))
        for j in range(m):
            counts = smoothing.copy()
            for c in range(k):
                counts[:, c] += posterior[votes[:, j] == c].sum(axis=0)
            confusion[j] = counts / counts.sum(axis=1, keepdims=True)
        logp = np.broadcast_to(np.log(prior), (n, k)).copy()
        for j in range(m):
            valid = votes[:, j] >= 0
            logp[valid] += np.log(confusion[j][:, votes[valid, j]].T)
        peak = logp.max(axis=1, keepdims=True)
        posterior = np.exp(logp - peak)
        norm = posterior.sum(axis=1, keepdims=True)
        likelihood = float((peak + np.log(norm)).sum())
        posterior /= norm
        if previous is not None and abs(likelihood - previous) < tol:
            converged = True
            break
        previous = likelihood
    return posterior, {'iterations': iteration, 'converged': converged, 'log_likelihood': likelihood,
                       'class_priors': prior.tolist(), 'confusion_matrices': confusion.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Dataset JSON, JSONL, JSONL.GZ, or ZIP')
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--gold-set', help='JSON list with match_id, task_type, contribution_type; initialization only')
    parser.add_argument('--max-iterations', type=int, default=100)
    parser.add_argument('--tolerance', type=float, default=1e-6)
    args = parser.parse_args()
    if args.max_iterations < 1 or args.tolerance <= 0:
        parser.error('Iterations and tolerance must be positive')
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Output directory must be empty')
    rows = read_records(args.input)
    ids = {r['match_id']: i for i, r in enumerate(rows)}
    if not rows or len(ids) != len(rows):
        raise ValueError('Dataset must contain nonempty, unique match IDs')
    gold_rows = read_records(args.gold_set) if args.gold_set else []
    if len({r['match_id'] for r in gold_rows}) != len(gold_rows):
        raise ValueError('Duplicate gold match IDs')
    results = [{'match_id': r['match_id'], 'annotations': {}} for r in rows]
    report = {'models': MODELS, 'instances': len(rows), 'gold_initialization_records': len(gold_rows),
              'input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
              'gold_set_sha256': hashlib.sha256(Path(args.gold_set).read_bytes()).hexdigest() if args.gold_set else None,
              'max_iterations': args.max_iterations, 'tolerance': args.tolerance,
              'diagonal_pseudocount': 2.0, 'off_diagonal_pseudocount': 0.5, 'prior_pseudocount': 1e-3,
              'dimensions': {}}
    for dimension, classes in CLASSES.items():
        lookup = {c: i for i, c in enumerate(classes)}
        votes = np.full((len(rows), len(MODELS)), -1, dtype=int)
        for i, row in enumerate(rows):
            for j, model in enumerate(MODELS):
                value = normalize(row['annotations'][dimension]['llm_annotations'].get(model))
                if value is not None and value not in lookup:
                    raise ValueError(f'Unknown label: {value}')
                votes[i, j] = lookup.get(value, -1)
        gold = {}
        for row in gold_rows:
            if row['match_id'] not in ids:
                raise ValueError(f"Unknown gold match ID: {row['match_id']}")
            gold[ids[row['match_id']]] = lookup[normalize(row[dimension])]
        post, stats = fit(votes, len(classes), gold, args.max_iterations, args.tolerance)
        stats.update(classes=classes, missing_votes=int((votes < 0).sum()))
        report['dimensions'][dimension] = stats
        for i, result in enumerate(results):
            best = int(post[i].argmax())
            result['annotations'][dimension] = {
                'ds_em_estimate': classes[best], 'ds_em_annotation': classes[best],
                'posterior': dict(zip(classes, post[i].tolist())),
                'confidence_margin': float(np.sort(post[i])[-1] - np.sort(post[i])[-2]),
            }
    # A false positive is shared across the two dimensions; retain verified judgments.
    for source, result in zip(rows, results):
        verified = source.get('human_verified_false_positive', False)
        flag = verified or any(a['ds_em_estimate'] == 'False Positive' for a in result['annotations'].values())
        result['human_verified_false_positive'] = verified
        if flag:
            for annotation in result['annotations'].values():
                annotation['ds_em_annotation'] = 'False Positive'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'annotations.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in results), encoding='utf-8')
    (output / 'run.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'instances': len(rows), 'gold_records': len(gold_rows), 'output': str(output)}))


if __name__ == '__main__':
    main()
