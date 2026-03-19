import unittest

from voice.assistant import _prepare_message_for_speech


class AssistantSpeechFormattingTests(unittest.TestCase):
    def test_converts_time_tokens_to_swedish_words(self):
        message = "Nästa spårvagn går 01:10."
        spoken = _prepare_message_for_speech(message)
        self.assertEqual(spoken, "Nästa spårvagn går klockan noll ett tio.")

    def test_keeps_non_time_text_unchanged(self):
        message = "Hej där."
        spoken = _prepare_message_for_speech(message)
        self.assertEqual(spoken, message)

    def test_handles_leading_zero_minutes(self):
        message = "Avgång 13:05."
        spoken = _prepare_message_for_speech(message)
        self.assertEqual(spoken, "Avgång klockan tretton noll fem.")

    def test_handles_leading_zero_hour(self):
        message = "Avgång 01:10."
        spoken = _prepare_message_for_speech(message)
        self.assertEqual(spoken, "Avgång klockan noll ett tio.")


if __name__ == "__main__":
    unittest.main()
