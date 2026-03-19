import unittest
from unittest.mock import patch

from voice.assistant import handle_command_text


class AssistantRoutingTests(unittest.TestCase):
    @patch("voice.assistant._handle_vasttrafik_command")
    def test_deterministic_vasttrafik_command_routes_without_fallback(
        self,
        mock_vasttrafik,
    ):
        handle_command_text(
            "När går nästa buss till Kungsten?",
            speaker=None,
            speak_responses=False,
        )
        mock_vasttrafik.assert_called_once()

    @patch("voice.assistant._handle_radio_command")
    def test_deterministic_known_command_skips_llm(
        self,
        mock_radio,
    ):
        handle_command_text("spela radio p2", speaker=None, speak_responses=False)

        mock_radio.assert_called_once()

    @patch("voice.assistant._handle_stop_command")
    @patch("voice.assistant._handle_vasttrafik_command")
    @patch("voice.assistant._handle_spotify_command")
    @patch("voice.assistant._handle_radio_command")
    @patch("voice.assistant._handle_weather_command")
    @patch("voice.assistant.generate_fallback_reply_stream")
    @patch("voice.assistant.classify_command_text")
    def test_route_none_uses_fallback_for_general_question(
        self,
        mock_classify,
        mock_fallback,
        mock_weather,
        mock_radio,
        mock_spotify,
        mock_vasttrafik,
        mock_stop,
    ):
        mock_classify.return_value = None
        mock_fallback.return_value = "Sveriges kung är Carl XVI Gustaf."
        responses = []

        handle_command_text(
            "Vem är sveriges kung",
            speaker=None,
            speak_responses=False,
            response_sink=responses.append,
        )

        self.assertEqual(responses, ["Sveriges kung är Carl XVI Gustaf."])
        mock_weather.assert_not_called()
        mock_radio.assert_not_called()
        mock_spotify.assert_not_called()
        mock_vasttrafik.assert_not_called()
        mock_stop.assert_not_called()

    @patch("voice.assistant._handle_radio_command")
    @patch("voice.assistant.generate_fallback_reply_stream")
    @patch("voice.assistant.classify_command_text")
    def test_route_none_keeps_deterministic_known_command(
        self,
        mock_classify,
        mock_fallback,
        mock_radio,
    ):
        mock_classify.return_value = "radio"
        mock_fallback.return_value = None

        handle_command_text("spela radio p2", speaker=None, speak_responses=False)

        mock_radio.assert_called_once()
        mock_fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
