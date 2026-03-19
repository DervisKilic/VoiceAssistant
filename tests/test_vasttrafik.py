import unittest
from unittest.mock import patch

from voice.vasttrafik import (
    VasttrafikError,
    _ResolvedLocation,
    _configured_current_coordinates,
    _display_location_name,
    _extract_coordinates,
    _parse_time,
    _resolve_current_origin,
    _resolve_origin,
    _resolve_origin_from_coordinates,
    _select_stop_departure,
    _select_departure_leg,
)


class VasttrafikParsingTests(unittest.TestCase):
    def test_display_location_name_drops_municipality_suffix(self):
        self.assertEqual(_display_location_name("Kungssten, Göteborg"), "Kungssten")
        self.assertEqual(_display_location_name("Brunnsparken"), "Brunnsparken")

    def test_parse_time_accepts_seven_fractional_digits(self):
        parsed = _parse_time("2026-03-19T13:42:10.1234567+01:00")
        self.assertIsNotNone(parsed)

    def test_parse_time_accepts_timezone_without_colon(self):
        parsed = _parse_time("2026-03-19T13:42:10+0100")
        self.assertIsNotNone(parsed)

    def test_extract_coordinates_handles_common_payload_shapes(self):
        self.assertEqual(_extract_coordinates({"latitude": 57.7, "longitude": 11.9}), (57.7, 11.9))
        self.assertEqual(_extract_coordinates({"lat": 57.7, "lon": 11.9}), (57.7, 11.9))
        self.assertEqual(
            _extract_coordinates({"location": {"latitude": 57.7, "longitude": 11.9}}),
            (57.7, 11.9),
        )

    @patch("voice.vasttrafik.VASTTRAFIK_CURRENT_LON", "11.9")
    @patch("voice.vasttrafik.VASTTRAFIK_CURRENT_LAT", "57.7")
    def test_configured_current_coordinates_from_env(self):
        self.assertEqual(_configured_current_coordinates(), (57.7, 11.9))

    @patch("voice.vasttrafik._api_get")
    def test_resolve_origin_from_coordinates_uses_nearest_stop(self, mock_api_get):
        mock_api_get.return_value = {
            "results": [
                {
                    "gid": "A",
                    "name": "Stop A",
                    "straightLineDistanceInMeters": 500,
                },
                {
                    "gid": "B",
                    "name": "Stop B",
                    "straightLineDistanceInMeters": 200,
                },
            ]
        }
        resolved = _resolve_origin_from_coordinates(57.7, 11.9)
        self.assertEqual(resolved.gid, "B")
        self.assertEqual(resolved.name, "Stop B")

    @patch("voice.vasttrafik._CURRENT_ORIGIN_EXPIRES_AT", 0.0)
    @patch("voice.vasttrafik._CURRENT_ORIGIN", None)
    @patch("voice.vasttrafik._resolve_origin_from_coordinates")
    @patch("voice.vasttrafik._get_current_coordinates")
    @patch("voice.vasttrafik.VASTTRAFIK_CURRENT_LON", "11.9")
    @patch("voice.vasttrafik.VASTTRAFIK_CURRENT_LAT", "57.7")
    def test_resolve_current_origin_prefers_env_coordinates(
        self,
        mock_get_coords,
        mock_resolve_from_coords,
    ):
        mock_resolve_from_coords.return_value = _ResolvedLocation(gid="1", name="Env stop")
        resolved = _resolve_current_origin()
        self.assertEqual(resolved.name, "Env stop")
        mock_get_coords.assert_not_called()
        mock_resolve_from_coords.assert_called_once_with(57.7, 11.9)

    @patch("voice.vasttrafik._resolve_current_origin")
    def test_resolve_origin_prefers_current_location(self, mock_current_origin):
        mock_current_origin.return_value = _ResolvedLocation(gid="1", name="Current stop")
        resolved = _resolve_origin(None)
        self.assertEqual(resolved.name, "Current stop")

    @patch("voice.vasttrafik._resolve_location")
    @patch("voice.vasttrafik._resolve_current_origin")
    def test_resolve_origin_falls_back_to_default_on_current_location_error(
        self,
        mock_current_origin,
        mock_resolve_location,
    ):
        mock_current_origin.side_effect = VasttrafikError("no location")
        mock_resolve_location.return_value = _ResolvedLocation(gid="2", name="Fallback stop")
        resolved = _resolve_origin(None)
        self.assertEqual(resolved.name, "Fallback stop")
        mock_resolve_location.assert_called_once()

    @patch("voice.vasttrafik._resolve_current_origin")
    @patch("voice.vasttrafik._resolve_location")
    def test_resolve_origin_prefers_explicit_from_phrase(
        self,
        mock_resolve_location,
        mock_current_origin,
    ):
        mock_resolve_location.return_value = _ResolvedLocation(gid="3", name="Explicit stop")
        resolved = _resolve_origin("Järntorget")
        self.assertEqual(resolved.name, "Explicit stop")
        mock_current_origin.assert_not_called()

    def test_select_departure_leg_prefers_requested_mode_with_time(self):
        results = [
            {
                "tripLegs": [
                    {
                        "serviceJourney": {"line": {"transportMode": "tram"}},
                        "origin": {"plannedTime": "2026-03-19T09:00:00+01:00"},
                    },
                    {
                        "serviceJourney": {"line": {"transportMode": "bus"}},
                        "origin": {},
                    },
                    {
                        "serviceJourney": {"line": {"transportMode": "bus"}},
                        "origin": {"plannedTime": "2026-03-19T09:10:00+01:00"},
                    },
                ]
            }
        ]

        leg, departure_time = _select_departure_leg(results, requested_mode="bus")
        self.assertIsNotNone(leg)
        self.assertIsNotNone(departure_time)
        mode = (
            leg.get("serviceJourney", {})
            .get("line", {})
            .get("transportMode")
        )
        self.assertEqual(mode, "bus")

    def test_select_departure_leg_returns_leg_without_time_if_needed(self):
        results = [
            {
                "tripLegs": [
                    {
                        "serviceJourney": {"line": {"transportMode": "tram"}},
                        "origin": {},
                    }
                ]
            }
        ]

        leg, departure_time = _select_departure_leg(results, requested_mode="tram")
        self.assertIsNotNone(leg)
        self.assertIsNone(departure_time)

    def test_select_stop_departure_prefers_requested_mode(self):
        results = [
            {
                "serviceJourney": {"line": {"transportMode": "tram"}},
                "plannedTime": "2026-03-19T09:00:00+01:00",
            },
            {
                "serviceJourney": {"line": {"transportMode": "bus"}},
                "plannedTime": "2026-03-19T09:05:00+01:00",
            },
        ]
        departure, departure_time = _select_stop_departure(results, requested_mode="bus")
        self.assertIsNotNone(departure)
        self.assertIsNotNone(departure_time)
        mode = (
            departure.get("serviceJourney", {})
            .get("line", {})
            .get("transportMode")
        )
        self.assertEqual(mode, "bus")

    def test_select_stop_departure_skips_cancelled(self):
        results = [
            {
                "isCancelled": True,
                "serviceJourney": {"line": {"transportMode": "tram"}},
                "plannedTime": "2026-03-19T09:00:00+01:00",
            },
            {
                "serviceJourney": {"line": {"transportMode": "tram"}},
                "plannedTime": "2026-03-19T09:10:00+01:00",
            },
        ]
        departure, departure_time = _select_stop_departure(results, requested_mode="tram")
        self.assertIsNotNone(departure)
        self.assertIsNotNone(departure_time)
        self.assertFalse(bool(departure.get("isCancelled")))


if __name__ == "__main__":
    unittest.main()
