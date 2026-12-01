"""Train on frozen grouped splits; select features on dev, evaluate test once.

No automatic promotion: --promote requires an improvement and endpoint regressions.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import sys

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'


def evaluate(model, rows):
    labels = sorted(model.classes_)
    actual = [r['intent'] for r in rows]
    predicted = model.predict([r['text'] for r in rows])
    return {'labels': labels,
            'report': classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(actual, predicted, labels=labels).tolist(),
            'mistakes': [dict(r, predicted=str(p)) for r, p in zip(rows, predicted) if r['intent'] != p]}


def load_baseline():
    """Evaluate against an existing approved artifact; never bootstrap approval."""
    baseline_path = ARTIFACTS / 'intent_classifier.baseline.joblib'
    approved_path = ARTIFACTS / 'intent_classifier.joblib'
    source = baseline_path if baseline_path.is_file() else approved_path
    if not source.is_file():
        raise FileNotFoundError(
            "Baseline evaluation unavailable: neither "
            f"{baseline_path} nor {approved_path} exists. "
            "Restore the approved model before training/evaluation. "
            "No candidate was evaluated or promoted. Deployment must use the "
            "packaged approved artifact, not run training/train.py."
        )
    return joblib.load(source)


def train(promote=False):
    baseline = load_baseline()
    dataset = ROOT / 'training/data/intents.csv'
    rows = list(csv.DictReader(dataset.open(encoding='utf-8', newline='')))
    if not rows or any(not all(r.get(k, '').strip() for k in ('text', 'intent', 'group', 'split')) for r in rows):
        raise ValueError('Every row requires text, intent, group and split.')
    if len({r['text'].casefold() for r in rows}) != len(rows):
        raise ValueError('Duplicate messages.')
    groups = {}
    for r in rows:
        if r['split'] not in {'train', 'dev', 'test', 'quarantine'}:
            raise ValueError('Unknown split')
        if r['split'] != 'quarantine':
            groups.setdefault(r['group'], set()).add(r['split'])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError('A paraphrase family crosses splits.')
    splits = {s: [r for r in rows if r['split'] == s] for s in ('train', 'dev', 'test')}
    best = None
    development = {}
    # Only development scores choose the configuration; test never tunes features or thresholds.
    for features in ('word', 'word_char'):
        word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        vectorizer = word if features == 'word' else FeatureUnion([
            ('word', word), ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True))])
        model = make_pipeline(vectorizer, LogisticRegression(max_iter=1000, class_weight='balanced', C=4.0, random_state=42))
        model.fit([r['text'] for r in splits['train']], [r['intent'] for r in splits['train']])
        score = evaluate(model, splits['dev'])['report']['macro avg']['f1-score']
        development[features] = score
        if best is None or score > best[0]:
            best = (score, features, model)
    _, features, model = best
    baseline_report = evaluate(baseline, splits['test'])
    candidate_report = evaluate(model, splits['test'])
    joblib.dump(model, ARTIFACTS / 'intent_classifier.candidate.joblib')
    metadata = {'scikit_learn_version': sklearn.__version__, 'seed': 42,
                'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
                'split_counts': dict(Counter(r['split'] for r in rows)),
                'label_counts': dict(Counter(r['intent'] for r in splits['train'])),
                'label_mapping': list(map(str, model.classes_)),
                'features': features, 'development_macro_f1': development,
                'baseline': baseline_report, 'candidate': candidate_report,
                'promoted': False}
    path = ARTIFACTS / 'intent_candidate_metadata.json'
    path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    reports = ROOT / 'training/reports'
    reports.mkdir(exist_ok=True)
    (reports / 'intent_evaluation.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Development:', development, 'Selected:', features)
    for name, report in [('baseline', baseline_report), ('candidate', candidate_report)]:
        print(name, json.dumps(report['report'], indent=2))
    if promote:
        if candidate_report['report']['macro avg']['f1-score'] <= baseline_report['report']['macro avg']['f1-score']:
            raise RuntimeError('Candidate did not improve held-out macro F1; not promoted.')
        # Exercise the candidate through /chat before replacing the active artifact.
        import os
        environment = dict(os.environ, PRINBOT_INTENT_MODEL=str(ARTIFACTS / 'intent_classifier.candidate.joblib'))
        subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests/local', '-v'], cwd=ROOT, env=environment, check=True)
        shutil.copy2(ARTIFACTS / 'intent_classifier.candidate.joblib', ARTIFACTS / 'intent_classifier.joblib')
        metadata['promoted'] = True
        metadata['artifact_sha256'] = hashlib.sha256((ARTIFACTS / 'intent_classifier.joblib').read_bytes()).hexdigest()
        metadata['approval'] = {'status': 'promoted_after_evaluation_and_endpoint_tests'}
        path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        (ARTIFACTS / 'intent_model_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--promote', action='store_true', help='Promote only after improved evaluation and passing /chat regressions')
    train(parser.parse_args().promote)
