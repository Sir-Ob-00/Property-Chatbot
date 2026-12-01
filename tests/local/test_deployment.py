"""Deployment packaging and missing-baseline regressions."""
import hashlib
import joblib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.app.intent import MODEL_PATH
from training import train as training


class DeploymentTests(unittest.TestCase):
    def test_packaged_model_matches_approval_metadata(self):
        packaged = Path(__file__).resolve().parents[2] / 'artifacts/intent_classifier.joblib'
        metadata = json.loads(packaged.with_name('intent_model_metadata.json').read_text(encoding='utf-8'))
        model = joblib.load(packaged)
        self.assertEqual(hashlib.sha256(packaged.read_bytes()).hexdigest(), metadata['artifact_sha256'])
        self.assertEqual(list(model.classes_), metadata['label_mapping'])
        self.assertEqual(model.predict(['Hello'])[0], 'greeting')

    def test_missing_baseline_blocks_training_and_promotion_without_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory)
            with patch.object(training, 'ARTIFACTS', artifacts):
                for promote in (False, True):
                    with self.assertRaisesRegex(FileNotFoundError, 'Baseline evaluation unavailable'):
                        training.train(promote=promote)
                    self.assertEqual(list(artifacts.iterdir()), [])

    def test_clean_checkout_uses_approved_model_without_local_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory)
            (artifacts / 'intent_classifier.joblib').write_bytes(MODEL_PATH.read_bytes())
            with patch.object(training, 'ARTIFACTS', artifacts):
                model = training.load_baseline()
            self.assertEqual(model.predict(['Hello'])[0], 'greeting')
            self.assertFalse((artifacts / 'intent_classifier.baseline.joblib').exists())
