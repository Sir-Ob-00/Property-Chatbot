import asyncio
import copy
from decimal import Decimal
from io import BytesIO
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.pop("GEMINI_API_KEY", None)
from backend.app import main, retrieval
from backend.app import faq as faq_module
from backend.app import exchange_rate as exchange_rate_module
from backend.app.generation import generate
from backend.app.exchange_rate import ExchangeRateUnavailable
from fastapi import HTTPException
from backend.app.faq import FAQUnavailable


LIVE_URL = "https://jaydeladem.github.io/prince-b-realty-consult/listings.json"
PROPERTY_BASE = "https://jaydeladem.github.io/prince-b-realty-consult/property.html?id="
records = [
    {
        "id": "house-1",
        "title": "Three-bedroom house in East Legon",
        "location": "East Legon",
        "property_type": "house",
        "bedrooms": 3,
        "price_ghs": 850000,
        "status": "active",
        "description": "Family home with a dedicated study.",
        "features": ["Covered parking"],
        "url": PROPERTY_BASE + "house-1",
    },
    {
        "id": "apartment-1",
        "title": "Spintex apartment",
        "location": "Spintex",
        "property_type": "apartment",
        "bedrooms": 2,
        "price_ghs": 420000,
        "status": "active",
        "description": "Two-bedroom apartment.",
        "features": ["Secure parking"],
        "url": PROPERTY_BASE + "apartment-1",
    },
    {
        "id": "land-1",
        "title": "Oyibi residential land",
        "location": "Oyibi",
        "property_type": "land",
        "bedrooms": None,
        "bathrooms": None,
        "price_ghs": 180000,
        "status": "active",
        "description": "Residential plot measuring 50 × 70 ft.",
        "features": ["Documentation status unknown"],
        "documentation_verified": None,
        "url": PROPERTY_BASE + "land-1",
    },
]
faq_records = [
    {
        "id": "faq-location",
        "category": "General Questions",
        "question": "Where is Prince B Realty Consult located?",
        "answer": "Our office is at Agbotui Flat, Ashaiman Roundabout, Greater Accra Region, Ghana.",
        "featured": True,
    },
    {
        "id": "faq-buying",
        "category": "Property Buying Questions",
        "question": "Can Prince B Realty Consult help me find a property to buy?",
        "answer": "Yes. Share your preferred location, budget and property requirements.",
        "featured": False,
    },
    {
        "id": "faq-inspection",
        "category": "Property Buying Questions",
        "question": "Can I inspect a property before buying it?",
        "answer": "Contact us to arrange an inspection, subject to availability and the owner's approval.",
        "featured": False,
    },
]


class IntegrationTests(unittest.TestCase):
    def post_chat(self, message, **kwargs):
        body = json.dumps({"message": message, **kwargs}, ensure_ascii=False).encode("utf-8")
        sent = []
        requests = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return requests.pop(0) if requests else {"type": "http.disconnect"}

        async def send(event):
            sent.append(event)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/chat",
            "raw_path": b"/chat",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
            "server": ("test", 8000),
            "client": ("test", 12345),
        }
        asyncio.run(main.app(scope, receive, send))
        status = next(event["status"] for event in sent if event["type"] == "http.response.start")
        response_body = b"".join(event.get("body", b"") for event in sent if event["type"] == "http.response.body")
        return status, json.loads(response_body)

    def chat(self, message, listing_records=None, **kwargs):
        with (
            patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}),
            patch.object(main, "classify", return_value=("search_property", 0.9)),
            patch.object(
                main,
                "load_listings",
                return_value=copy.deepcopy(records if listing_records is None else listing_records),
            ),
            patch.object(main, "load_faqs", return_value=copy.deepcopy(faq_records)),
        ):
            return main.chat(main.ChatRequest(message=message, **kwargs))

    def test_service_questions_use_approved_evidence_and_preserve_definition_and_search(self):
        kumasi_land = dict(records[2], id="land-kumasi", location="Kumasi", title="Kumasi land")
        with (
            patch.dict(os.environ, {"FAQS_URL": "", "LISTINGS_URL": "", "GEMINI_API_KEY": ""}),
            patch.object(main, "load_listings", return_value=[kumasi_land]),
        ):
            responses = {}
            for message in (
                "Do you offer property valuation services?",
                "Do you help clients with land acquisition?",
                "What is property valuation?",
                "Show me land for sale in Kumasi",
            ):
                status, result = self.post_chat(message)
                self.assertEqual(status, 200)
                responses[message] = result
            valuation, acquisition, definition, search = responses.values()
            self.assertEqual(valuation["intent"], "faq")
            self.assertEqual(valuation["reply"], "Yes. Property valuation: Helping clients understand the value of their properties for informed decision-making.")
            self.assertEqual(acquisition["intent"], "faq")
            self.assertIn("does not confirm", acquisition["reply"])
            self.assertIn("info@princebrealty.com", acquisition["reply"])
            self.assertFalse(acquisition["listings"])
            approved = faq_module.load_faqs()
            self.assertEqual(definition["reply"], next(r["answer"] for r in approved if r["id"] == "faq-21"))
            self.assertEqual(search["intent"], "search_property")
            self.assertEqual(search["search_query"], "Kumasi land")
            self.assertEqual(search["listings"][0]["id"], "land-kumasi")

    def test_service_availability_is_not_inferred_from_definitions_or_failed_faqs(self):
        definition = {"id": "definition", "category": "Valuation", "question": "What is property valuation?", "answer": "Property valuation is an estimate.", "featured": False}
        for available in ([definition], []):
            with patch.object(main, "load_faqs", return_value=available):
                status, result = self.post_chat("Do you offer property valuation services?")
            self.assertEqual(status, 200)
            self.assertIn("does not confirm", result["reply"])
            self.assertIn("info@princebrealty.com", result["reply"])
        with patch.object(main, "load_faqs", side_effect=FAQUnavailable()):
            status, result = self.post_chat("Do you help clients with land acquisition?")
        self.assertEqual(status, 200)
        self.assertIn("info@princebrealty.com", result["reply"])

    def test_search_and_property_link(self):
        result = self.chat("Show me a 3-bedroom house in East Legon under GH₵900,000")
        self.assertFalse(result.demo)
        self.assertEqual(result.listings[0]["id"], "house-1")
        self.assertEqual(result.listings[0]["price_ghs"], 850000)
        self.assertEqual(result.listings[0]["url"], PROPERTY_BASE + "house-1")
        self.assertEqual(result.source, "template")
        self.assertFalse(self.chat("Show me houses in East Legon under 850000").listings)

    def test_direct_listing_questions_and_unknown_details(self):
        apartment = self.chat("Tell me about apartment-1")
        self.assertEqual(apartment.listings[0]["location"], "Spintex")
        self.assertEqual(apartment.listings[0]["price_ghs"], 420000)
        self.assertIn("Secure parking", apartment.reply)

        land = self.chat("Tell me about land-1")
        self.assertIn("50 × 70 ft", land.reply)
        self.assertIn("documentation is not verified", land.reply)
        self.assertIn("Prince B Realty Consult", land.reply)
        self.assertIn("Bathrooms: unknown", land.reply)
        self.assertIsNone(land.listings[0]["bathrooms"])

    def test_explicit_usd_request_uses_calculated_amount_in_gemini_context(self):
        response = BytesIO(json.dumps({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": (
                            "The listed price is GH₵ 850,000.00, approximately $8,500. "
                            "The available exchange rate is stale (dated 2026-11-29)."
                        )
                    }]
                }
            }]
        }).encode())
        exchange = {
            "rate": Decimal("0.01"),
            "stale": True,
            "as_of": "2026-11-29T10:00:00.000Z",
        }
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "test-model"}),
            patch.object(main, "load_exchange_rate", return_value=exchange),
            patch("backend.app.generation.urlopen", return_value=response) as mocked_urlopen,
        ):
            result = self.chat("What is the USD equivalent of house-1?")

        payload = json.loads(mocked_urlopen.call_args.args[0].data)
        context = json.loads(payload["contents"][0]["parts"][0]["text"])
        enriched_listing = context["listings"][0]
        self.assertIn("GH₵ 850,000.00", result.reply)
        self.assertIn("$8,500", result.reply)
        self.assertNotIn("GHS", result.reply)
        self.assertNotIn("USD", result.reply)
        self.assertIn("2026-11-29", result.reply)
        self.assertEqual(result.source, "gemini")
        self.assertEqual(enriched_listing["usd_equivalent"], 8500)
        self.assertEqual(enriched_listing["exchange_rate_usd_per_ghs"], "0.01")
        instructions = payload["systemInstruction"]["parts"][0]["text"]
        self.assertIn("authoritative", instructions)
        self.assertIn("GHS as GH₵ and USD as $", instructions)
        self.assertIn("never calculate, replace, or estimate", instructions)

    def test_gemini_cannot_replace_the_calculated_usd_amount(self):
        response = BytesIO(json.dumps({
            "candidates": [{
                "content": {"parts": [{"text": "GH₵ 850,000.00 is about $99,999."}]}
            }]
        }).encode())
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "test-model"}),
            patch.object(main, "load_exchange_rate", return_value={
                "rate": Decimal("0.01"),
                "stale": False,
                "as_of": None,
            }),
            patch("backend.app.generation.urlopen", return_value=response),
        ):
            result = self.chat("What is the USD equivalent of house-1?")

        self.assertEqual(result.source, "template")
        self.assertIn("$8,500", result.reply)
        self.assertNotIn("99,999", result.reply)

    def test_normal_ghs_price_question_does_not_fetch_exchange_rate(self):
        with patch.object(main, "load_exchange_rate") as rate_loader:
            result = self.chat("What is the price of house-1?")

        self.assertIn("GH₵ 850,000.00", result.reply)
        rate_loader.assert_not_called()

    def test_usd_request_preserves_price_on_request_without_numeric_price(self):
        listing_records = copy.deepcopy(records)
        listing_records[0]["price_ghs"] = None
        listing_records[0]["price"] = "Price on request"
        with patch.object(main, "load_exchange_rate") as rate_loader:
            result = self.chat(
                "What is the USD equivalent of house-1?",
                listing_records=listing_records,
            )

        self.assertIn("Price on request", result.reply)
        self.assertIn("no numeric GHS price", result.reply)
        self.assertIn("dollar estimate is unavailable", result.reply)
        rate_loader.assert_not_called()

    def test_usd_request_reports_exchange_rate_outage_with_ghs_price(self):
        with patch.object(
            main,
            "load_exchange_rate",
            side_effect=ExchangeRateUnavailable("unavailable"),
        ):
            result = self.chat("What is the USD equivalent of house-1?")

        self.assertIn("GH₵ 850,000.00", result.reply)
        self.assertIn("dollar estimate is currently unavailable", result.reply)

    def test_gemini_context_includes_listing_description_and_features(self):
        response = BytesIO(json.dumps({
            "candidates": [{"content": {"parts": [{"text": "Parking is listed."}]}}]
        }).encode())
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "test-model"}),
            patch("backend.app.generation.urlopen", return_value=response) as mocked_urlopen,
        ):
            reply, source = generate("Does house-1 have parking?", [records[0]], "fallback")

        payload = json.loads(mocked_urlopen.call_args.args[0].data)
        context = json.loads(payload["contents"][0]["parts"][0]["text"])
        self.assertEqual(source, "gemini")
        self.assertEqual(reply, "Parking is listed.")
        self.assertEqual(context["listings"][0]["description"], records[0]["description"])
        self.assertEqual(context["listings"][0]["features"], records[0]["features"])

    def test_second_listing_follow_up(self):
        result = self.chat("Does the second one have parking?", previous_listing_ids=["land-1", "apartment-1"])
        self.assertEqual(result.listings[0]["id"], "apartment-1")
        self.assertIn("Secure parking", result.reply)

    def test_exact_and_paraphrased_faqs_override_classifier(self):
        exact = self.chat("Where is Prince B Realty Consult located?")
        self.assertIn("Agbotui Flat", exact.reply)
        self.assertEqual(exact.intent, "faq")
        self.assertFalse(exact.listings)

        paraphrase = self.chat("Where are you based?")
        self.assertIn("Agbotui Flat", paraphrase.reply)
        self.assertEqual(paraphrase.intent, "faq")

    def test_exact_local_faqs_precede_classifier_intent(self):
        with patch.dict(os.environ, {"FAQS_URL": ""}):
            local_faqs = faq_module.load_faqs()
            for message, faq_id in (
                ("Can I make payments in instalments?", "faq-36"),
                ("What factors affect the value of a property?", "faq-23"),
                ("  WHAT   FACTORS affect the value of a property?  ", "faq-23"),
            ):
                approved_answer = next(item["answer"] for item in local_faqs if item["id"] == faq_id)
                with (
                    patch.object(main, "classify") as classifier,
                    patch.object(main, "load_listings") as listing_loader,
                ):
                    result = main.chat(main.ChatRequest(message=message))
                self.assertEqual(result.intent, "faq")
                self.assertEqual(result.reply, approved_answer)
                classifier.assert_not_called()
                listing_loader.assert_not_called()

    def test_listing_ids_and_ordinal_followups_bypass_exact_faq_lookup(self):
        with (
            patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}),
            patch.object(main, "classify", return_value=("property_details", 0.9)),
            patch.object(main, "load_listings", return_value=copy.deepcopy(records)),
            patch.object(main, "load_faqs") as faq_loader,
        ):
            by_id = main.chat(main.ChatRequest(message="Is house-1 still available?"))
            by_ordinal = main.chat(main.ChatRequest(
                message="Does the second one have parking?",
                previous_listing_ids=["land-1", "apartment-1"],
            ))
        self.assertEqual(by_id.listings[0]["id"], "house-1")
        self.assertEqual(by_ordinal.listings[0]["id"], "apartment-1")
        self.assertIn("Secure parking", by_ordinal.reply)
        faq_loader.assert_not_called()

    def test_faq_still_answers_when_property_classifier_would_search(self):
        with (
            patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}),
            patch.object(main, "classify", return_value=("search_property", 0.9)),
            patch.object(main, "load_listings", return_value=copy.deepcopy(records)),
            patch.object(main, "load_faqs", return_value=copy.deepcopy(faq_records)),
        ):
            result = main.chat(main.ChatRequest(message="Can I inspect a property before buying it?"))
        self.assertIn("subject to availability", result.reply)
        self.assertEqual(result.intent, "faq")

    def test_uncertain_faq_match_asks_for_clarification(self):
        with (
            patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}),
            patch.object(main, "classify", return_value=("out_of_scope", 0.8)),
            patch.object(main, "load_listings", return_value=copy.deepcopy(records)),
            patch.object(main, "load_faqs", return_value=copy.deepcopy(faq_records)),
        ):
            result = main.chat(main.ChatRequest(message="What is your contact?"))
        self.assertEqual(result.intent, "out_of_scope")
        self.assertIn("I can help with properties", result.reply)

    def test_faq_api_failure_is_helpful_and_does_not_block_property_search(self):
        with (
            patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}),
            patch.object(main, "classify", return_value=("faq", 0.9)),
            patch.object(main, "load_listings", return_value=copy.deepcopy(records)),
            patch.object(main, "load_faqs", side_effect=FAQUnavailable("Unavailable")),
        ):
            faq_result = main.chat(main.ChatRequest(message="Where are you based?"))
            property_result = main.chat(main.ChatRequest(
                message="Show me a 3-bedroom house in East Legon under 900000"
            ))
        self.assertIn("FAQ information is temporarily unavailable", faq_result.reply)
        self.assertEqual(property_result.listings[0]["id"], "house-1")

    def test_moderation_precedes_faq_fetch_and_identity_uses_prinbot(self):
        with patch.object(main, "load_faqs") as load_faqs:
            result = main.chat(main.ChatRequest(message="I will kill you. Where are you based?"))
        self.assertEqual(result.moderation, "threat")
        load_faqs.assert_not_called()

        with patch.object(main, "classify", return_value=("out_of_scope", 0.9)):
            identity = self.chat("Who are you?")
        self.assertIn("Prinbot", identity.reply)
        self.assertEqual(identity.intent, "assistant_identity")

    def test_chat_routing_regressions_through_post(self):
        with patch.dict(os.environ, {"FAQS_URL": "", "LISTINGS_URL": LIVE_URL}):
            local_faqs = faq_module.load_faqs()
            valuation_answer = next(item["answer"] for item in local_faqs if item["id"] == "faq-23")
            payment_answer = next(item["answer"] for item in local_faqs if item["id"] == "faq-36")
            with patch.object(main, "load_listings", return_value=copy.deepcopy(records)):
                cases = [
                    ("Hi", "greeting"),
                    ("Are you a bot?", "assistant_identity"),
                    ("What factors affect the value of a property?", "faq"),
                    ("Can I make payments in instalments?", "faq"),
                    ("Show me a 3-bedroom house in East Legon under GH₵900,000", "search_property"),
                    ("Is house-1 still available?", "property_details"),
                    ("Can you fix my laptop?", "out_of_scope"),
                ]
                responses = {}
                for message, _ in cases:
                    status, payload = self.post_chat(
                        message,
                        previous_listing_ids=["house-1", "apartment-1", "land-1"]
                        if message == "Does the second one have parking?"
                        else [],
                    )
                    self.assertEqual(status, 200, message)
                    responses[message] = payload

                status, followup = self.post_chat(
                    "Does the second one have parking?",
                    previous_listing_ids=["house-1", "apartment-1", "land-1"],
                )
                self.assertEqual(status, 200)

        for message, expected_intent in cases:
            self.assertEqual(responses[message]["intent"], expected_intent, message)
        self.assertIn("Prinbot", responses["Are you a bot?"]["reply"])
        self.assertEqual(responses["What factors affect the value of a property?"]["reply"], valuation_answer)
        self.assertEqual(responses["Can I make payments in instalments?"]["reply"], payment_answer)
        self.assertEqual(responses["Show me a 3-bedroom house in East Legon under GH₵900,000"]["listings"][0]["id"], "house-1")
        self.assertEqual(responses["Is house-1 still available?"]["listings"][0]["id"], "house-1")
        self.assertEqual(followup["intent"], "property_details")
        self.assertEqual(followup["listings"][0]["id"], "apartment-1")
        laptop = responses["Can you fix my laptop?"]
        self.assertNotEqual(laptop["intent"], "faq")
        self.assertNotIn(laptop["reply"], [item["answer"] for item in local_faqs])

    def test_frustrated_and_profane_messages_route_through_post(self):
        with patch.dict(os.environ, {"FAQS_URL": ""}):
            local_faqs = faq_module.load_faqs()
        valuation_answer = next(item["answer"] for item in local_faqs if item["id"] == "faq-23")
        messages = [
            "Shame, Are you out of your mind, bullshit?",
            "Hi",
            "bullshit, show me a 3-bedroom house in East Legon under GH₵900,000",
            "bullshit, I want to speak to someone",
            "bullshit, What factors affect the value of a property?",
            "shame",
        ]
        with (
            patch.dict(os.environ, {"FAQS_URL": "", "LISTINGS_URL": LIVE_URL}),
            patch.object(main, "load_listings", return_value=copy.deepcopy(records)),
        ):
            responses = {}
            for message in messages:
                status, payload = self.post_chat(message)
                self.assertEqual(status, 200, message)
                responses[message] = payload

        frustration = responses[messages[0]]
        self.assertEqual(frustration["intent"], "out_of_scope")
        self.assertEqual(frustration["moderation"], "directed_abuse")
        self.assertIn("What went wrong?", frustration["reply"])
        self.assertNotIn("respectful", frustration["reply"].lower())

        self.assertEqual(responses["Hi"]["intent"], "greeting")
        self.assertEqual(responses["Hi"]["moderation"], "clean")

        property_search = responses[messages[2]]
        self.assertEqual(property_search["intent"], "search_property")
        self.assertEqual(property_search["moderation"], "mild_profanity")
        self.assertEqual(property_search["listings"][0]["id"], "house-1")

        human_request = responses[messages[3]]
        self.assertEqual(human_request["intent"], "contact_agent")
        self.assertEqual(human_request["moderation"], "mild_profanity")
        self.assertIn("contact page", human_request["reply"])

        faq_request = responses[messages[4]]
        self.assertEqual(faq_request["intent"], "faq")
        self.assertEqual(faq_request["reply"], valuation_answer)

        shame_alone = responses["shame"]
        self.assertEqual(shame_alone["moderation"], "clean")
        self.assertNotIn("respectful", shame_alone["reply"].lower())

    def test_faq_api_loader_uses_full_url_and_validates_response(self):
        response = BytesIO(json.dumps(faq_records).encode())
        response.status = 200
        response.url = "https://cms.example.com/api/v1/faqs"
        with (
            patch.dict(os.environ, {"FAQS_URL": response.url}),
            patch.object(faq_module, "urlopen", return_value=response) as mocked_urlopen,
        ):
            loaded = faq_module.load_faqs()
        self.assertEqual(loaded, faq_records)
        self.assertEqual(mocked_urlopen.call_args.args[0].full_url, response.url)
        self.assertEqual(mocked_urlopen.call_args.kwargs["timeout"], faq_module.FAQ_TIMEOUT_SECONDS)

    def test_faq_api_loader_allows_mocked_loopback_http_only(self):
        response = BytesIO(json.dumps(faq_records).encode())
        response.status = 200
        response.url = "http://127.0.0.1:3000/api/v1/faqs"
        with (
            patch.dict(os.environ, {"FAQS_URL": response.url}),
            patch.object(faq_module, "urlopen", return_value=response) as mocked_urlopen,
        ):
            self.assertEqual(faq_module.load_faqs(), faq_records)
        self.assertEqual(mocked_urlopen.call_args.args[0].full_url, response.url)

        with (
            patch.dict(os.environ, {"FAQS_URL": "http://example.com/api/v1/faqs"}),
            patch.object(faq_module, "urlopen") as mocked_urlopen,
            self.assertRaises(FAQUnavailable),
        ):
            faq_module.load_faqs()
        mocked_urlopen.assert_not_called()

    def test_local_faq_fallback_uses_module_relative_path(self):
        expected_path = Path(faq_module.__file__).resolve().parent / "retrieval" / "faqs.json"
        self.assertEqual(faq_module.DEFAULT_FAQS_PATH, expected_path)
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                with patch.dict(os.environ, {"FAQS_URL": ""}):
                    loaded = faq_module.load_faqs()
            finally:
                os.chdir(original_directory)
        office_faq = next(item for item in loaded if item["id"] == "faq-03")
        self.assertIn("Ashaiman Roundabout", office_faq["answer"])

    def test_configured_faq_endpoint_failure_does_not_fall_back_to_file(self):
        with (
            patch.dict(os.environ, {"FAQS_URL": "https://cms.example.com/api/v1/faqs"}),
            patch.object(faq_module, "urlopen", side_effect=TimeoutError),
            patch.object(faq_module, "_load_local_faqs") as local_loader,
            self.assertRaises(FAQUnavailable),
        ):
            faq_module.load_faqs()
        local_loader.assert_not_called()

    def test_faq_loader_logs_failure_categories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.json"
            with (
                patch.dict(os.environ, {"FAQS_URL": ""}),
                patch.object(faq_module, "DEFAULT_FAQS_PATH", missing_path),
                self.assertLogs("backend.app.faq", level="WARNING") as missing_logs,
                self.assertRaises(FAQUnavailable),
            ):
                faq_module.load_faqs()
            self.assertIn("local FAQ file is missing", "\n".join(missing_logs.output))

            malformed_path = Path(temporary_directory) / "malformed.json"
            malformed_path.write_text("{", encoding="utf-8")
            with (
                patch.dict(os.environ, {"FAQS_URL": ""}),
                patch.object(faq_module, "DEFAULT_FAQS_PATH", malformed_path),
                self.assertLogs("backend.app.faq", level="WARNING") as malformed_logs,
                self.assertRaises(FAQUnavailable),
            ):
                faq_module.load_faqs()
            self.assertIn("malformed JSON", "\n".join(malformed_logs.output))

        with (
            patch.dict(os.environ, {"FAQS_URL": "https://cms.example.com/api/v1/faqs"}),
            patch.object(faq_module, "urlopen", side_effect=HTTPError(
                "https://cms.example.com/api/v1/faqs", 503, "Unavailable", None, None
            )),
            self.assertLogs("backend.app.faq", level="WARNING") as http_logs,
            self.assertRaises(FAQUnavailable),
        ):
            faq_module.load_faqs()
        self.assertIn("HTTP error status=503", "\n".join(http_logs.output))

        response = BytesIO(b"{}")
        response.status = 200
        response.url = "https://cms.example.com/api/v1/faqs"
        with (
            patch.dict(os.environ, {"FAQS_URL": response.url}),
            patch.object(faq_module, "urlopen", return_value=response),
            self.assertLogs("backend.app.faq", level="WARNING") as format_logs,
            self.assertRaises(FAQUnavailable),
        ):
            faq_module.load_faqs()
        self.assertIn("unexpected response format", "\n".join(format_logs.output))

    def test_live_catalogue_failure_is_http_503(self):
        with (
            patch.object(main, "classify", return_value=("search_property", 0.9)),
            patch.object(main, "load_listings", side_effect=retrieval.CatalogueUnavailable("Catalogue unavailable")),
            self.assertRaises(HTTPException) as raised,
        ):
            main.chat(main.ChatRequest(message="Show me houses"))
        self.assertEqual(raised.exception.status_code, 503)

    def test_live_fetch_and_validation(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.url = LIVE_URL
        response.status = 200
        response.read.return_value = json.dumps(records).encode()
        with patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}), patch.object(retrieval, "urlopen", return_value=response):
            self.assertEqual(retrieval.load_listings()[0]["id"], "house-1")

        with patch.dict(os.environ, {"LISTINGS_URL": LIVE_URL}), patch.object(retrieval, "urlopen", side_effect=TimeoutError):
            with self.assertRaises(retrieval.CatalogueUnavailable):
                retrieval.load_listings()

        malformed = copy.deepcopy(records)
        malformed[0]["price_ghs"] = "850000"
        with self.assertRaises(ValueError):
            retrieval.validate_listings(malformed)

    def test_exchange_rate_loader_uses_configured_https_url_and_accepts_stale_rate(self):
        endpoint = "https://rates.example.com/api/v1/exchange-rates/ghs-usd"
        response = MagicMock()
        response.__enter__.return_value = response
        response.url = endpoint
        response.status = 200
        response.read.return_value = json.dumps({
            "base": "GHS",
            "quote": "USD",
            "rate": 0.01,
            "asOf": "2026-11-29T10:00:00.000Z",
            "stale": True,
        }).encode()
        with (
            patch.dict(os.environ, {"EXCHANGE_RATE_URL": endpoint}),
            patch.object(exchange_rate_module, "urlopen", return_value=response) as mocked_urlopen,
        ):
            loaded = exchange_rate_module.load_exchange_rate()

        self.assertEqual(loaded["rate"], Decimal("0.01"))
        self.assertTrue(loaded["stale"])
        self.assertEqual(loaded["as_of"], "2026-11-29T10:00:00.000Z")
        self.assertEqual(mocked_urlopen.call_args.args[0].full_url, endpoint)

    def test_exchange_rate_loader_reports_endpoint_outage(self):
        with (
            patch.dict(os.environ, {"EXCHANGE_RATE_URL": "https://rates.example.com/ghs-usd"}),
            patch.object(exchange_rate_module, "urlopen", side_effect=TimeoutError),
            self.assertRaises(ExchangeRateUnavailable),
        ):
            exchange_rate_module.load_exchange_rate()

    def test_local_sample_is_selected_when_url_is_unset(self):
        with patch.dict(os.environ, {"LISTINGS_URL": "", "DEMO_MODE": "false"}):
            self.assertTrue(retrieval.demo_mode())
            sample = retrieval.load_listings()
            self.assertTrue(sample)
            with patch.object(main, "classify", return_value=("search_property", 0.9)):
                result = main.chat(main.ChatRequest(message="Show me 3-bedroom houses in Tema under 900000"))
            self.assertTrue(result.demo)
            self.assertEqual(result.listings[0]["id"], "P101")

    def test_browser_cors_preflight(self):
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "OPTIONS",
            "scheme": "https",
            "path": "/chat",
            "raw_path": b"/chat",
            "query_string": b"",
            "headers": [
                (b"origin", b"https://jaydeladem.github.io"),
                (b"access-control-request-method", b"POST"),
                (b"access-control-request-headers", b"content-type"),
            ],
            "server": ("test", 443),
            "client": ("test", 12345),
        }
        for origin in (
            b"https://jaydeladem.github.io",
            b"http://127.0.0.1:8765",
            b"http://localhost:8765",
            b"https://untrusted.example",
        ):
            sent.clear()
            scope["headers"][0] = (b"origin", origin)
            asyncio.run(main.app(scope, receive, send))
            headers = dict(sent[0]["headers"])
            if origin == b"https://untrusted.example":
                self.assertEqual(sent[0]["status"], 400)
                self.assertNotIn(b"access-control-allow-origin", headers)
            else:
                self.assertEqual(sent[0]["status"], 200)
                self.assertEqual(headers[b"access-control-allow-origin"], origin)
                self.assertIn(b"POST", headers[b"access-control-allow-methods"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
