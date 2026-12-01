# Intent evaluation, 2026-12-01

Candidate rejected; the original active model is unchanged. No deployment was performed.

## Method

The frozen test set has 74 messages: the original seed-42 stratified holdout (39), reconstructed before changing the dataset, plus 35 new synthetic challenge messages. The original model had not trained on either set. Baseline predictions were saved before model or routing changes. Both models use exactly the same test rows. These are small synthetic checks, not estimates of production accuracy.

The dataset has 276 rows: 107 train, 21 development, 74 test and 74 quarantine. Existing messages were retained. Semantic families of new paraphrases/typos were grouped first; connected components of character 3-5-gram TF-IDF cosine similarity >= 0.48 then merged lexical neighbours across the entire dataset. Whole families were reserved for development or test. Training neighbours of the historical test set, and other rows that would cross split boundaries, are quarantined rather than silently trained on. The conservative quarantine substantially reduces training coverage, particularly greetings; more independent training families are needed before another candidate. Frozen group/split columns make reruns reproducible.

Only development macro F1 selected between the original word TF-IDF features and a word-plus-character FeatureUnion, keeping balanced logistic regression (C=4). Development scores: word 0.598, word+character 0.629. No confidence thresholds were tuned. The test set was used once for comparison and rejection; it must not be used to tune a replacement. Future iterative improvement needs a new untouched confirmation set.

No new labels: company capability questions and definitions both use `faq`, with verified-content routing distinguishing their answers. Context-only replies belong in endpoint conversation evaluations rather than unconditional single-message intent labels.

## Results

| Intent | Baseline precision | Baseline recall | Candidate precision | Candidate recall | Support |
|---|---:|---:|---:|---:|---:|
| book_viewing | 0.818 | 0.900 | 0.727 | 0.800 | 10 |
| contact_agent | 0.643 | 0.900 | 0.875 | 0.700 | 10 |
| faq | 1.000 | 0.100 | 0.474 | 0.900 | 10 |
| greeting | 1.000 | 0.700 | 0.000 | 0.000 | 10 |
| out_of_scope | 1.000 | 0.600 | 0.429 | 0.300 | 10 |
| property_details | 0.588 | 0.909 | 0.500 | 0.636 | 11 |
| search_property | 0.722 | 1.000 | 0.867 | 1.000 | 13 |

Macro F1: **0.702 baseline -> 0.572 candidate**. Accuracy: 0.743 -> 0.635. FAQ recall improves, but greeting, out-of-scope, and property-detail regressions prevent promotion.

## Confusion matrices

Rows = actual labels; columns = predicted labels. Label order: `book_viewing, contact_agent, faq, greeting, out_of_scope, property_details, search_property`.

Baseline

```text
  9   0   0   0   0   1   0
  0   9   0   0   0   1   0
  0   4   1   0   0   3   2
  0   0   0   7   0   0   3
  1   1   0   0   6   2   0
  1   0   0   0   0  10   0
  0   0   0   0   0   0  13
```

Candidate

```text
  8   0   0   0   1   1   0
  2   7   0   0   0   1   0
  0   0   9   0   0   1   0
  0   1   4   0   3   2   0
  0   0   4   0   3   2   1
  1   0   2   0   0   7   1
  0   0   0   0   0   0  13
```

## Remaining classifier mistakes

The JSON report contains every error, full classification reports, label order, split counts and artifact hashes. Examples:

- "How many bedrooms does that property have?": expected `property_details`, predicted `faq`.
- "Does the first one come furnished?": expected `property_details`, predicted `book_viewing`.
- "Book me a site visit": expected `book_viewing`, predicted `out_of_scope`.
- "Can I WhatsApp the property agent?": expected `contact_agent`, predicted `book_viewing`.
- "Where is the buyer guide?": expected `faq`, predicted `property_details`.
- "Hello": expected `greeting`, predicted `out_of_scope`.
- "Good morning": expected `greeting`, predicted `property_details`.
- "Good evening": expected `greeting`, predicted `property_details`.
- "Greetings": expected `greeting`, predicted `faq`.
- "How are you today?": expected `greeting`, predicted `out_of_scope`.

## Routing and endpoint validation

The original missing-ID path already worked in the 38-test baseline suite; no unconditional classifier-independent ID loop was found locally. Added forced-classifier tests demonstrate that pending questions still accept alternative clues even when the classifier returns greeting, FAQ, search, contact or out-of-scope. A deployed widget that drops `search_query` on empty results can still lose the pending question: its source is not in this repository.

Fixed short currency requests to reuse a known listing, ambiguous ?that one? to retain the displayed option order, ordinal selections to resume the original question, and successful resolution to clear completed pending state. Bare ?no? without pending context asks a focused question. Narrow service typo normalization still requires explicit company service evidence and does not infer land acquisition availability from buying assistance or definitions.

43/43 ASGI POST `/chat` regressions pass with the retained baseline, covering moderation, FAQ authority/outages, search, service/definition boundaries, missing IDs, links/titles/locations, word/numeric/ordinal choices, currency conversion, subject changes and separate visitors. Candidate: 40/43; it also fails greeting routing and preservation of a noncurrency pending question. External HTTP services and Gemini are controlled fixtures in this local verification.

## Reproduce and deploy separately

```powershell
python training/train.py
python -m unittest discover -s tests/local -v
```

Training writes `artifacts/intent_classifier.candidate.joblib` and `artifacts/intent_candidate_metadata.json`; it does not overwrite the active model. The retained active artifact is `artifacts/intent_classifier.joblib`; backup is `artifacts/intent_classifier.baseline.joblib`. Label mapping is the fitted pipeline's `classes_`, also exported in metadata. Artifacts follow the existing `.gitignore`; preserve/copy them explicitly when packaging. `PRINBOT_INTENT_MODEL` optionally points local tests to a candidate; leave it unset in normal operation.

`python training/train.py --promote` is a guarded local promotion command: it requires improved held-out macro F1 and all endpoint regressions passing against the candidate before copying it to the active path. This candidate fails the evaluation gate and must not be deployed.

For a separately approved deployment of these routing changes, package the backend with the retained active artifact, retain the existing environment and start command, restart the API to clear the cached model, and smoke-test the website?s context round trip. No request/response fields, server sessions or new required environment variables were introduced. Do not deploy the rejected candidate. No deployment actions were taken.
