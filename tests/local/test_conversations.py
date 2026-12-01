import copy
from decimal import Decimal
import unittest
from unittest.mock import patch

import test_website_integration as integration
from test_website_integration import records, faq_records
from backend.app import main
from backend.app.exchange_rate import ExchangeRateUnavailable


class ConversationTests(unittest.TestCase):
    post_chat = integration.IntegrationTests.post_chat

    def setUp(self):
        self.data = copy.deepcopy(records)
        self.data[0].update(location="Tema", title="Three-bedroom house in Tema")
        accra = copy.deepcopy(self.data[0])
        accra.update(id="house-2", location="Accra", title="Accra family house",
                     price_ghs=950000, url="https://example.com/accra")
        self.data.append(accra)
        self.patches = [patch.object(main, "load_listings", return_value=self.data),
                        patch.object(main, "generate", side_effect=lambda q, r, f: (f, "template")),
                        patch.object(main, "load_exchange_rate", return_value={"rate": Decimal("0.1"), "stale": False}),
                        patch.object(main, "load_faqs", return_value=faq_records)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def turn(self, message, previous=None):
        kwargs = {} if previous is None else {"previous_query": previous["search_query"],
                       "previous_listing_ids": [i["id"] for i in previous["listings"]]}
        status, result = self.post_chat(message, **kwargs)
        self.assertEqual(status, 200, result)
        return result

    def test_missing_id_variants_resume_usd(self):
        for negative in ["Currently I don’t have its ID.", "I don’t know it", "I don't have the reference", "dunno", "no", "dont knwo"]:
            first = self.turn("How much is it in dollars?")
            second = self.turn(negative, first)
            self.assertIn("listing link", second["reply"])
            final = self.turn("The three-bedroom house in Tema", second)
            self.assertIn("$85,000", final["reply"])
            self.assertEqual(final["listings"][0]["id"], "house-1")

    def test_context_and_sessions(self):
        a = self.turn("Tell me about house-1")
        b = self.turn("Tell me about house-2")
        self.assertIn("$85,000", self.turn("How much is it in dollars?", a)["reply"])
        self.assertIn("$95,000", self.turn("How much is that one in dollars?", b)["reply"])
        self.assertEqual(self.turn("Does it have parking?", a)["listings"][0]["id"], "house-1")

    def test_multiple_matches_then_short_choice(self):
        first = self.turn("How much is it in dollars?")
        second = self.turn("a house", first)
        self.assertIn("Which one", second["reply"])
        self.assertIn("Tema", second["reply"])
        self.assertIn("https://", second["reply"])
        final = self.turn("2", second)
        self.assertEqual(final["listings"][0]["id"], second["listings"][1]["id"])
        self.assertIn("approximately $", final["reply"])

    def test_no_matches_and_collected_clues(self):
        first = self.turn("How much is it in dollars?")
        second = self.turn("a house", first)
        third = self.turn("in Tema", second)
        self.assertIn("$85,000", third["reply"])
        no_match = self.turn("a house in Kumasi", first)
        self.assertFalse(no_match["listings"])
        self.assertIn("another area", no_match["reply"])

    def test_subject_change_clears_pending(self):
        first = self.turn("How much is it in dollars?")
        second = self.turn("Actually, show me houses in Accra", first)
        self.assertEqual(second["intent"], "search_property")
        self.assertEqual([i["id"] for i in second["listings"]], ["house-2"])
        self.assertNotIn("$", second["reply"])
        self.assertNotIn("prinbot:", second["search_query"])

    def test_link_title_and_unavailable_rate(self):
        first = self.turn("How much is it in dollars?")
        for clue in [self.data[0]["url"], self.data[0]["title"], "house-1"]:
            with patch.object(main, "load_exchange_rate", side_effect=ExchangeRateUnavailable):
                final = self.turn(clue, first)
            self.assertIn("850,000", final["reply"])
            self.assertIn("unavailable", final["reply"])

    def test_company_services_and_definition_during_clarification(self):
        approved = copy.deepcopy(faq_records) + [{"id": "services", "question": "What services does Prince B Realty Consult offer?",
            "answer": "Property valuation: We help estimate property value.\nLand acquisition: We help clients acquire land.",
            "category": "Services", "featured": True}, {"id": "definition", "question": "What is property valuation?",
            "answer": "Property valuation estimates the monetary value of a property.", "category": "Valuation", "featured": False}]
        first = self.turn("How much is it in dollars?")
        with patch.object(main, "load_faqs", return_value=approved):
            for message in ["Do you offer property valuation services?", "Do you help clients with land acquisition?", "What is property valuation?"]:
                result = self.turn(message, first)
                self.assertEqual(result["intent"], "faq")
                self.assertNotIn("listing ID", result["reply"])


    def test_short_currency_followup_and_cleared_pending(self):
        known = self.turn("Tell me about house-1")
        for message in ["What about in dollars?", "USD please", "In dollars please"]:
            final = self.turn(message, known)
            self.assertIn("$85,000", final["reply"])
            self.assertEqual(final["intent"], "property_details")
        first = self.turn("How much is it in dollars?")
        final = self.turn("The three-bedroom house in Tema", first)
        self.assertFalse((final["search_query"] or "").startswith("prinbot:"))
        followup = self.turn("Does it have parking?", final)
        self.assertNotIn("$85,000", followup["reply"])
        self.assertEqual(followup["listings"][0]["id"], "house-1")

    def test_short_references_with_and_without_context(self):
        first = self.turn("How much is it in dollars?")
        options = self.turn("a house", first)
        ambiguous = self.turn("that one", options)
        self.assertIn("Which one", ambiguous["reply"])
        chosen = self.turn("the second one", ambiguous)
        self.assertEqual(chosen["listings"][0]["id"], options["listings"][1]["id"])
        self.assertIn("approximately $", chosen["reply"])
        for message in ["no", "that one", "the second one"]:
            result = self.turn(message)
            self.assertFalse(result["listings"])
            self.assertIn("?", result["reply"])
        known = self.turn("Tell me about house-1")
        self.assertEqual(self.turn("that one", known)["listings"][0]["id"], "house-1")

    def test_missing_id_routing_does_not_depend_on_classifier(self):
        first = self.turn("How much is it in dollars?")
        for label in ["greeting", "out_of_scope", "search_property", "faq", "contact_agent"]:
            with patch.object(main, "classify", return_value=(label, 0.99)):
                missing = self.turn("I don't have its ID", first)
                self.assertIn("listing link", missing["reply"])
                final = self.turn("The three-bedroom house in Tema", missing)
                self.assertIn("$85,000", final["reply"])

    def test_ordinal_resumes_original_non_currency_question(self):
        first = self.turn("Does it have parking?")
        options = self.turn("a house", first)
        with patch.object(main, "generate", side_effect=lambda q, r, f: (f, "template")) as generation:
            self.turn("the second one", options)
        self.assertIn("Does it have parking?", generation.call_args.args[0])

    def test_service_typos_use_company_content(self):
        from backend.app.faq import load_faqs
        approved = load_faqs()
        with patch.object(main, "load_faqs", return_value=approved):
            for message in ["Do you ofer property valuaton services?", "Do you help with land acquisiton?"]:
                result = self.turn(message)
                self.assertEqual(result["intent"], "faq")
                if "valuaton" in message:
                    self.assertTrue(result["reply"].startswith("Yes."), result)
                else:
                    self.assertIn("does not confirm", result["reply"])
