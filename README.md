# Property Sales Chatbot

A Python chatbot that checks language, classifies intent, retrieves property
records, and optionally uses Gemini to write replies from those records.

| Path | Purpose |
| --- | --- |
| `training/data/intents.csv` | 276 grouped synthetic visitor messages across seven intents, with frozen train/dev/test/quarantine splits. |
| `training/data/intents_template.csv` | Blank two-column template for collecting more examples. |
| `training/notebooks/train_intent_classifier.ipynb` | Google Colab workflow for training and exporting. |
| `training/train.py` | Shared training script and evaluation logic. |
| `backend/app/moderation/` | Phrase rules for profanity, directed abuse and explicit threats. |
| `backend/app/intent/` | Classifier loading and confidence scores. |
| `backend/app/retrieval/` | Exact filters and TF-IDF ranking over property descriptions. |
| `backend/app/faq.py` | Validated FAQ endpoint loading and question matching. |
| `backend/app/generation/` | Gemini REST integration and template fallback. |
| `artifacts/` | Baseline model and evaluation metadata. |

## Train in Google Colab

1. Upload this ZIP to the root of Google Drive.
2. Extract the ZIP locally and upload or open
   `training/notebooks/train_intent_classifier.ipynb` in Colab.
3. Run the cells in order. The notebook extracts the archive into the Colab
   runtime, installs dependencies, evaluates the model, and writes the candidate
   artifact and metadata to `MyDrive/property-sales-chatbot-artifacts/`.
4. Review the candidate evaluation before promotion. `python training/train.py --promote` requires improved test macro F1 and passing endpoint regressions. The current candidate fails this gate. Load only model files you created or trust.

Training writes a candidate without replacing the active model. The latest candidate was rejected (macro F1 0.572 versus baseline 0.702); keep the existing active artifact. See [evaluation and deployment notes](training/reports/intent_evaluation.md) for per-intent metrics, confusion matrices, split policy, errors and exact commands. These synthetic scores do not estimate live accuracy.

## Run the API locally

From the extracted root, use Python 3.11 or newer in a virtual environment.

```sh
python -m pip install -r requirements.txt
python training/train.py
python -m uvicorn backend.app.main:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /chat` with this JSON body.

```json
{"message":"Show me 3-bedroom houses for sale in Tema under GH₵900,000"}
```

When `LISTINGS_URL` is unset, the default sample catalogue is fictional and
returns listing P101 for this search.
The response includes intent, moderation decision, reply source and structured
listing records. To ask about “the second one,” pass the earlier result IDs in
`previous_listing_ids`. To try “What about East Legon?”, pass the earlier search in
`previous_query`. Conversation state stays with the caller. Treat `search_query` as opaque: during
listing clarification it includes the pending question and collected clues. Always
send it back unchanged as `previous_query`, including after replies with no listings.

To enable Gemini, set `GEMINI_API_KEY` and `GEMINI_MODEL` in the server environment,
then restart. Gemini receives the current question and matched listing records.
If Gemini is unavailable, the API returns the listing details from its template.
Keep the key on the backend. See [Google's generateContent reference](https://ai.google.dev/api/generate-content).

When `FAQS_URL` is unset, local FAQ testing reads
`backend/app/retrieval/faqs.json` relative to the FAQ module. Start the API with
the variable unset:

```powershell
Remove-Item Env:FAQS_URL -ErrorAction SilentlyContinue
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

If `FAQS_URL` is set, that API is authoritative; a failed request does not fall
back to the local JSON file. Plain HTTP is accepted only for loopback hosts
during local development. The deployed content backend URL must use HTTPS.

The moderation rules cover the example phrases and common variants. Extend
their coverage using reviewed Ghanaian English and Pidgin examples. Retrieval
ranks by word overlap after filtering. Preferences phrased in unrelated words
may need semantic embeddings.


## Live website integration

Set Render environment variables:

```
LISTINGS_URL=https://jaydeladem.github.io/prince-b-realty-consult/listings.json
FAQS_URL=https://<content-backend-host>/api/v1/faqs
EXCHANGE_RATE_URL=https://prince-b-wcm-backend.onrender.com/api/v1/exchange-rates/ghs-usd
CORS_ORIGINS=https://jaydeladem.github.io
GEMINI_API_KEY=<your backend-only key>
GEMINI_MODEL=<your supported Gemini model ID>
```

`EXCHANGE_RATE_URL` is a server-side setting. The chatbot calculates a requested
USD equivalent from the listing's numeric GHS price and the returned USD-per-GHS
rate; it never asks Gemini to determine the exchange rate. A usable stale rate is
identified as such, and an unavailable rate does not prevent returning the GHS price.
Visitor-facing property prices use `GH₵` and `$`; the exchange API's `GHS`/`USD`
currency codes remain internal.

`FAQS_URL` is the full HTTPS URL of the public FAQ endpoint on the separate
website content backend; it is independent of `LISTINGS_URL`. The endpoint must
return a JSON array of published records with `id`, `category`, `question`,
`answer` and boolean `featured` fields. The chatbot fetches FAQs with an
8-second timeout and validates the response. It returns approved FAQ answers
directly, asks for clarification on uncertain matches, and keeps property
searches available if the FAQ service is unavailable. Set the placeholder host
to the content backend's actual public hostname in the existing chatbot Render
service.

The live catalogue is fetched for each request with an 8-second timeout, a 2 MB
limit and record validation. `LISTINGS_URL` selects live mode; if it is unset,
the local sample catalogue is used. A failed configured live fetch returns HTTP
503 and never falls back to fictional records. Keep the trained model artifact,
existing Render service and start command. No retraining is needed when the
catalogue changes. IDs may include letters, digits, underscores and hyphens.
Null values are unknown; only active listings appear in searches. The browser
sends `previous_query` and `previous_listing_ids`, and stores the returned
`search_query` for future requests. Never place `GEMINI_API_KEY` in website files.


## PrinBot conversation handling

The `/chat` request and response fields are unchanged. The backend accepts listing
IDs, known listing URLs, full titles, catalogue locations, property types, bedroom
counts (including words such as three-bedroom), and the existing budget filters.
A missing ID leads to alternative clues. Ambiguous results include up to three
titles, locations and links; numeric choices and ordinal references select them.
The pending question resumes once one active listing is identified. A new explicit
property search or company service/definition question clears the pending question.
Prices and USD conversion continue to use catalogue data and the exchange-rate API.

The website widget source is not present in this repository. The existing integration
contract documents `previous_query` and `previous_listing_ids`; no new fields are
required. In the separate website repository, verify that **every** response updates
both context values, even when `listings` is empty:

```javascript
context.previous_query = response.search_query;
context.previous_listing_ids = response.listings.map(item => item.id);
// Include both fields in the next POST /chat body:
const body = {message, ...context};
```

Keep `context` per visitor conversation, clear it on a new chat, and never parse,
rewrite or display `search_query`. Do not keep only the last nonempty result list.
No server session store, sticky sessions, new Render variables, start-command
changes or intent retraining are required. Existing callers sending only `message`
remain supported, but follow-ups require returning the existing context fields.

Run endpoint regressions with `python -m unittest discover -s tests/local -v`.
Tests use controlled catalogue and FAQ data and disable Gemini. The conversation
suite covers alternative clues, pending USD questions, known links and titles,
pronouns, ambiguous/no matches, subject changes, service/definition routing, separate
visitor contexts and an unavailable exchange rate.

The active model remains unchanged after the December 2026 evaluation. Short currency
follow-ups, ambiguous references, ordinal resumption and service typos are covered
by 43 endpoint regressions. See the linked report for the full comparison.
