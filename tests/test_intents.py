import unittest

from voice.intents import (
    classify_command_text,
    parse_radio_command,
    parse_vasttrafik_command,
)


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

    def test_vasttrafik_command_parses_destination_and_mode(self):
        instruction = parse_vasttrafik_command("När går nästa spårvagn till Kungsten?")
        self.assertIsNotNone(instruction)
        self.assertEqual(getattr(instruction, "destination"), "Kungsten")
        self.assertEqual(getattr(instruction, "transport_mode"), "tram")
        self.assertIsNone(getattr(instruction, "origin"))
        self.assertEqual(classify_command_text("När går nästa spårvagn till Kungsten?"), "vasttrafik")

    def test_vasttrafik_command_parses_origin_and_destination(self):
        instruction = parse_vasttrafik_command(
            "När går nästa buss från Brunnsparken till Kungsten?"
        )
        self.assertIsNotNone(instruction)
        self.assertEqual(getattr(instruction, "origin"), "Brunnsparken")
        self.assertEqual(getattr(instruction, "destination"), "Kungsten")
        self.assertEqual(getattr(instruction, "transport_mode"), "bus")

    def test_vasttrafik_command_parses_origin_only(self):
        instruction = parse_vasttrafik_command(
            "När går nästa spårvagn från Kungsten?"
        )
        self.assertIsNotNone(instruction)
        self.assertEqual(getattr(instruction, "origin"), "Kungsten")
        self.assertIsNone(getattr(instruction, "destination"))
        self.assertEqual(getattr(instruction, "transport_mode"), "tram")
        self.assertEqual(
            classify_command_text("När går nästa spårvagn från Kungsten?"),
            "vasttrafik",
        )

    def test_vasttrafik_command_accepts_sparvag_spelling(self):
        instruction = parse_vasttrafik_command("När går nästa spårvag till Kungsten?")
        self.assertIsNotNone(instruction)
        self.assertEqual(getattr(instruction, "destination"), "Kungsten")
        self.assertEqual(getattr(instruction, "transport_mode"), "tram")


if __name__ == "__main__":
    unittest.main()
