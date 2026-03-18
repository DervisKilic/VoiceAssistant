import unittest

from voice.intents import classify_command_text, parse_radio_command


class IntentParsingTests(unittest.TestCase):
    def test_non_radio_question_about_swedish_king_is_not_radio(self):
        text = "vad heter sveriges kung"
        self.assertIsNone(parse_radio_command(text))
        self.assertIsNone(classify_command_text(text))

    def test_explicit_radio_command_still_parses(self):
        instruction = parse_radio_command("spela sveriges radio p2")
        self.assertIsNotNone(instruction)
        self.assertEqual(instruction.action, "channel")
        self.assertEqual(instruction.channel, "p2")


if __name__ == "__main__":
    unittest.main()
