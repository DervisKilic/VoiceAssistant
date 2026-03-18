import json
import unittest
from unittest.mock import patch

import requests

from voice.llm_router import (
    classify_intent_with_llm,
    generate_fallback_reply,
    generate_fallback_reply_stream,
)


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload

    def close(self):
        return None


class _FakeStreamingResponse:
    def __init__(self, payloads, status_code=200):
        self._payloads = payloads
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_lines(self, decode_unicode=False):
        for payload in self._payloads:
            line = json.dumps(payload)
            yield line if decode_unicode else line.encode("utf-8")

    def close(self):
        return None


class LLMRouterTests(unittest.TestCase):
    @patch("voice.llm_router.requests.post")
    def test_classify_intent_with_llm_parses_json_route(self, mock_post):
        mock_post.return_value = _FakeResponse(
            {
                "message": {
                    "content": (
                        '{"intent":"weather","slots":{"location":"Göteborg","day":"imorgon"},'
                        '"confidence":0.93}'
                    )
                }
            }
        )

        route = classify_intent_with_llm("Hur blir vädret i Göteborg imorgon?")
        self.assertIsNotNone(route)
        self.assertEqual(route.intent, "weather")
        self.assertEqual(route.slots.get("location"), "Göteborg")
        self.assertEqual(route.slots.get("day"), "imorgon")
        self.assertAlmostEqual(route.confidence, 0.93, places=4)

    @patch("voice.llm_router.requests.post")
    def test_classify_intent_with_llm_handles_wrapped_json(self, mock_post):
        mock_post.return_value = _FakeResponse(
            {
                "message": {
                    "content": (
                        "Här är resultatet:\n"
                        '{"intent":"radio","slots":{"action":"channel","channel":"p3"},'
                        '"confidence":0.81}'
                    )
                }
            }
        )

        route = classify_intent_with_llm("Spela radio p3")
        self.assertIsNotNone(route)
        self.assertEqual(route.intent, "radio")
        self.assertEqual(route.slots.get("action"), "channel")
        self.assertEqual(route.slots.get("channel"), "p3")
        self.assertAlmostEqual(route.confidence, 0.81, places=4)

    @patch("voice.llm_router.requests.post")
    def test_classify_intent_with_llm_normalizes_invalid_fields(self, mock_post):
        mock_post.return_value = _FakeResponse(
            {
                "message": {
                    "content": '{"intent":"calendar","slots":"bad","confidence":"3.5"}'
                }
            }
        )

        route = classify_intent_with_llm("Lägg in ett möte")
        self.assertIsNotNone(route)
        self.assertEqual(route.intent, "unknown")
        self.assertEqual(route.slots, {})
        self.assertEqual(route.confidence, 1.0)

    @patch("voice.llm_router.requests.post")
    def test_generate_fallback_reply_returns_text(self, mock_post):
        mock_post.return_value = _FakeResponse({"message": {"content": "Det är 7 grader idag."}})

        answer = generate_fallback_reply("Hur kallt är det ute?")
        self.assertEqual(answer, "Det är 7 grader idag.")
        self.assertEqual(mock_post.call_args.kwargs["json"]["stream"], False)

    @patch("voice.llm_router.requests.post")
    def test_generate_fallback_reply_returns_none_on_network_error(self, mock_post):
        mock_post.side_effect = requests.RequestException("boom")
        self.assertIsNone(generate_fallback_reply("Hej"))

    @patch("voice.llm_router.requests.post")
    def test_generate_fallback_reply_limits_to_two_sentences(self, mock_post):
        mock_post.return_value = _FakeResponse(
            {"message": {"content": "Första meningen. Andra meningen! Tredje meningen?"}}
        )
        answer = generate_fallback_reply("Berätta något")
        self.assertEqual(answer, "Första meningen. Andra meningen!")

    @patch("voice.llm_router.requests.post")
    def test_generate_fallback_reply_stream_yields_chunks(self, mock_post):
        mock_post.return_value = _FakeStreamingResponse(
            [
                {"message": {"content": "Det "}, "done": False},
                {"message": {"content": "är 7 grader idag."}, "done": True},
            ]
        )
        chunks = []

        answer = generate_fallback_reply_stream("Hur kallt är det ute?", chunk_sink=chunks.append)

        self.assertEqual(answer, "Det är 7 grader idag.")
        self.assertEqual(chunks, ["Det ", "är 7 grader idag."])
        self.assertEqual(mock_post.call_args.kwargs["json"]["stream"], True)
        self.assertEqual(mock_post.call_args.kwargs["stream"], True)


if __name__ == "__main__":
    unittest.main()
