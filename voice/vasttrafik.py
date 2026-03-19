"""Västtrafik API helpers for next-departure queries."""

from __future__ import annotations

import base64
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

import requests

from voice.settings import (
    VASTTRAFIK_BASE_URL,
    VASTTRAFIK_CLIENT_ID,
    VASTTRAFIK_CLIENT_SECRET,
    VASTTRAFIK_CURRENT_LAT,
    VASTTRAFIK_CURRENT_LON,
    VASTTRAFIK_CURRENT_LOCATION_URL,
    VASTTRAFIK_DEFAULT_ORIGIN,
    VASTTRAFIK_DEVICE_ID,
    VASTTRAFIK_LOCATION_CACHE_SECONDS,
    VASTTRAFIK_USE_CURRENT_LOCATION,
)

STOCKHOLM_TZ = ZoneInfo("Europe/Stockholm")

_TOKEN: Optional[str] = None
_TOKEN_EXPIRES_AT = 0.0
_CURRENT_ORIGIN: Optional["_ResolvedLocation"] = None
_CURRENT_ORIGIN_EXPIRES_AT = 0.0


class VasttrafikError(Exception):
    """Raised when Västtrafik API integration fails."""


@dataclass(frozen=True)
class VasttrafikResponse:
    message: str
    resolved_origin: str
    resolved_destination: Optional[str] = None


@dataclass(frozen=True)
class _ResolvedLocation:
    gid: str
    name: str


def _normalize(value: str) -> str:
    lowered = value.strip().lower()
    normalized = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _sanitize_location_name(name: str) -> str:
    return " ".join(name.strip().split())


def _display_location_name(name: str) -> str:
    cleaned = _sanitize_location_name(name)
    if not cleaned:
        return cleaned
    if "," not in cleaned:
        return cleaned
    short_name = _sanitize_location_name(cleaned.split(",", 1)[0])
    return short_name or cleaned


def _coerce_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _extract_coordinates(payload: dict[str, Any]) -> Optional[tuple[float, float]]:
    lat = _coerce_float(payload.get("latitude"))
    lon = _coerce_float(payload.get("longitude"))
    if lat is not None and lon is not None:
        return lat, lon

    lat = _coerce_float(payload.get("lat"))
    lon = _coerce_float(payload.get("lon"))
    if lat is not None and lon is not None:
        return lat, lon

    location = payload.get("location")
    if isinstance(location, dict):
        lat = _coerce_float(location.get("latitude"))
        lon = _coerce_float(location.get("longitude"))
        if lat is not None and lon is not None:
            return lat, lon
        lat = _coerce_float(location.get("lat"))
        lon = _coerce_float(location.get("lon"))
        if lat is not None and lon is not None:
            return lat, lon

    return None


def _configured_current_coordinates() -> Optional[tuple[float, float]]:
    lat = _coerce_float(VASTTRAFIK_CURRENT_LAT)
    lon = _coerce_float(VASTTRAFIK_CURRENT_LON)
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


def _require_config() -> None:
    if VASTTRAFIK_CLIENT_ID and VASTTRAFIK_CLIENT_SECRET:
        return
    raise VasttrafikError(
        "Västtrafik API är inte konfigurerat. "
        "Sätt VASTTRAFIK_CLIENT_ID och VASTTRAFIK_CLIENT_SECRET i miljön."
    )


def _extract_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        if payload.get("errorMessage"):
            return str(payload["errorMessage"])
        if payload.get("detail"):
            return str(payload["detail"])
        if payload.get("title"):
            return str(payload["title"])

    return f"HTTP {response.status_code} från Västtrafik API."


def _request_access_token() -> str:
    global _TOKEN
    global _TOKEN_EXPIRES_AT

    now = time.time()
    if _TOKEN and now < (_TOKEN_EXPIRES_AT - 30):
        return _TOKEN

    credentials = f"{VASTTRAFIK_CLIENT_ID}:{VASTTRAFIK_CLIENT_SECRET}".encode("utf-8")
    basic = base64.b64encode(credentials).decode("ascii")
    response = requests.post(
        f"{VASTTRAFIK_BASE_URL}/token",
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={
            "grant_type": "client_credentials",
            "scope": f"device_{VASTTRAFIK_DEVICE_ID}",
        },
        timeout=10,
    )
    if not response.ok:
        raise VasttrafikError(_extract_error_message(response))

    payload = response.json()
    token = payload.get("access_token")
    expires_in = payload.get("expires_in", 300)
    if not isinstance(token, str) or not token:
        raise VasttrafikError("Kunde inte läsa access token från Västtrafik.")

    try:
        ttl = max(60, int(expires_in))
    except (TypeError, ValueError):
        ttl = 300

    _TOKEN = token
    _TOKEN_EXPIRES_AT = now + ttl
    return token


def _api_get(path: str, *, params: list[tuple[str, object]]) -> dict[str, Any]:
    token = _request_access_token()
    response = requests.get(
        f"{VASTTRAFIK_BASE_URL}/pr/v4{path}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        },
        params=params,
        timeout=12,
    )
    if not response.ok:
        raise VasttrafikError(_extract_error_message(response))

    payload = response.json()
    if not isinstance(payload, dict):
        raise VasttrafikError("Västtrafik API svarade i ett oväntat format.")
    return payload


def _pick_best_location(query: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {}

    query_norm = _normalize(query)
    exact = [
        item
        for item in results
        if _normalize(str(item.get("name", ""))) == query_norm
    ]
    if exact:
        return exact[0]

    starts_with = [
        item
        for item in results
        if _normalize(str(item.get("name", ""))).startswith(query_norm)
    ]
    if starts_with:
        return starts_with[0]

    return results[0]


def _pick_nearest_location(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {}

    def _distance(item: dict[str, Any]) -> float:
        value = _coerce_float(item.get("straightLineDistanceInMeters"))
        if value is None:
            return float("inf")
        return value

    sorted_results = sorted(results, key=_distance)
    return sorted_results[0] if sorted_results else {}


def _resolve_origin_from_coordinates(latitude: float, longitude: float) -> _ResolvedLocation:
    payload = _api_get(
        "/locations/by-coordinates",
        params=[
            ("latitude", latitude),
            ("longitude", longitude),
            ("types", "stoparea"),
            ("types", "metastation"),
            ("limit", 8),
            ("offset", 0),
        ],
    )
    raw_results = payload.get("results")
    results = raw_results if isinstance(raw_results, list) else []
    location_items = [item for item in results if isinstance(item, dict)]
    if not location_items:
        raise VasttrafikError("Kunde inte hitta närmaste hållplats från din nuvarande position.")

    best = _pick_nearest_location(location_items)
    gid = best.get("gid")
    name_value = best.get("name")
    if not isinstance(gid, str) or not gid or not isinstance(name_value, str) or not name_value:
        raise VasttrafikError("Kunde inte läsa närmaste hållplats från din nuvarande position.")

    return _ResolvedLocation(gid=gid, name=name_value)


def _get_current_coordinates() -> tuple[float, float]:
    response = requests.get(VASTTRAFIK_CURRENT_LOCATION_URL, timeout=8)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise VasttrafikError("Kunde inte läsa nuvarande position.")
    coordinates = _extract_coordinates(payload)
    if coordinates is None:
        raise VasttrafikError("Kunde inte läsa latitud/longitud för nuvarande position.")
    return coordinates


def _resolve_location(name: str) -> _ResolvedLocation:
    cleaned = _sanitize_location_name(name)
    payload = _api_get(
        "/locations/by-text",
        params=[
            ("q", cleaned),
            ("types", "stoparea"),
            ("types", "metastation"),
            ("limit", 8),
            ("offset", 0),
        ],
    )
    raw_results = payload.get("results")
    results = raw_results if isinstance(raw_results, list) else []
    if not results:
        raise VasttrafikError(f"Jag kunde inte hitta hållplatsen \"{cleaned}\".")

    best = _pick_best_location(cleaned, [item for item in results if isinstance(item, dict)])
    gid = best.get("gid")
    name_value = best.get("name")
    if not isinstance(gid, str) or not gid or not isinstance(name_value, str) or not name_value:
        raise VasttrafikError(f"Kunde inte läsa hållplatsdata för \"{cleaned}\".")

    return _ResolvedLocation(gid=gid, name=name_value)


def _resolve_current_origin() -> _ResolvedLocation:
    global _CURRENT_ORIGIN
    global _CURRENT_ORIGIN_EXPIRES_AT

    now = time.time()
    if _CURRENT_ORIGIN and now < _CURRENT_ORIGIN_EXPIRES_AT:
        return _CURRENT_ORIGIN

    coordinates = _configured_current_coordinates()
    if coordinates is None:
        coordinates = _get_current_coordinates()
    resolved = _resolve_origin_from_coordinates(coordinates[0], coordinates[1])
    _CURRENT_ORIGIN = resolved
    _CURRENT_ORIGIN_EXPIRES_AT = now + VASTTRAFIK_LOCATION_CACHE_SECONDS
    return resolved


def _resolve_origin(origin_name: Optional[str]) -> _ResolvedLocation:
    if origin_name and _sanitize_location_name(origin_name):
        return _resolve_location(origin_name)

    if VASTTRAFIK_USE_CURRENT_LOCATION:
        try:
            return _resolve_current_origin()
        except (requests.RequestException, VasttrafikError):
            pass

    fallback = _sanitize_location_name(VASTTRAFIK_DEFAULT_ORIGIN)
    if fallback:
        return _resolve_location(fallback)

    raise VasttrafikError(
        "Kunde inte bestämma startplats. Ange en startplats eller sätt "
        "VASTTRAFIK_DEFAULT_ORIGIN i miljön."
    )


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    candidate = value.strip()
    if not candidate:
        return None
    if " " in candidate and "T" not in candidate:
        candidate = candidate.replace(" ", "T", 1)
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"

    # Normalize timezone offset without colon, e.g. +0100 -> +01:00
    offset_match = re.search(r"([+-]\d{2})(\d{2})$", candidate)
    if offset_match and ":" not in candidate[offset_match.start() :]:
        candidate = (
            candidate[: offset_match.start()]
            + f"{offset_match.group(1)}:{offset_match.group(2)}"
        )

    # Python 3.9 may reject >6 fractional second digits.
    frac_match = re.match(r"^(.*\.\d{6})\d+([+-]\d{2}:\d{2})?$", candidate)
    if frac_match:
        candidate = f"{frac_match.group(1)}{frac_match.group(2) or ''}"

    try:
        return datetime.fromisoformat(candidate)
    except ValueError:
        return None


def _extract_first_transit_leg(results: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    for journey in results:
        if not isinstance(journey, dict):
            continue
        trip_legs = journey.get("tripLegs")
        if not isinstance(trip_legs, list):
            continue
        for leg in trip_legs:
            if not isinstance(leg, dict):
                continue
            service_journey = leg.get("serviceJourney")
            if isinstance(service_journey, dict):
                return leg
    return None


def _transport_mode_from_leg(leg: dict[str, Any]) -> str:
    service_journey = leg.get("serviceJourney")
    if not isinstance(service_journey, dict):
        return ""
    line = service_journey.get("line")
    if not isinstance(line, dict):
        return ""
    mode = line.get("transportMode")
    return mode if isinstance(mode, str) else ""


def _extract_departure_time_from_leg(leg: dict[str, Any]) -> Optional[datetime]:
    origin_call = leg.get("origin") if isinstance(leg.get("origin"), dict) else {}
    for key in ("estimatedOtherwisePlannedTime", "estimatedTime", "plannedTime"):
        parsed = _parse_time(origin_call.get(key))
        if parsed:
            return parsed

    for key in (
        "estimatedOtherwisePlannedDepartureTime",
        "estimatedDepartureTime",
        "plannedDepartureTime",
    ):
        parsed = _parse_time(leg.get(key))
        if parsed:
            return parsed

    return None


def _transport_mode_from_departure(departure: dict[str, Any]) -> str:
    service_journey = departure.get("serviceJourney")
    if not isinstance(service_journey, dict):
        return ""
    line = service_journey.get("line")
    if not isinstance(line, dict):
        return ""
    mode = line.get("transportMode")
    return mode if isinstance(mode, str) else ""


def _extract_departure_time_from_departure(
    departure: dict[str, Any],
) -> Optional[datetime]:
    for key in ("estimatedOtherwisePlannedTime", "estimatedTime", "plannedTime"):
        parsed = _parse_time(departure.get(key))
        if parsed:
            return parsed
    return None


def _select_stop_departure(
    results: list[dict[str, Any]],
    requested_mode: Optional[str],
) -> tuple[Optional[dict[str, Any]], Optional[datetime]]:
    first_matching_without_time: Optional[dict[str, Any]] = None
    first_any_without_time: Optional[dict[str, Any]] = None
    first_any_with_time: Optional[tuple[dict[str, Any], datetime]] = None

    for departure in results:
        if not isinstance(departure, dict):
            continue
        if departure.get("isCancelled") is True:
            continue

        mode = _transport_mode_from_departure(departure)
        has_mode_match = not requested_mode or not mode or mode == requested_mode
        departure_time = _extract_departure_time_from_departure(departure)

        if has_mode_match and departure_time:
            return departure, departure_time

        if departure_time and first_any_with_time is None:
            first_any_with_time = (departure, departure_time)

        if has_mode_match and first_matching_without_time is None:
            first_matching_without_time = departure

        if first_any_without_time is None:
            first_any_without_time = departure

    if first_any_with_time:
        return first_any_with_time
    if first_matching_without_time is not None:
        return first_matching_without_time, None
    if first_any_without_time is not None:
        return first_any_without_time, None
    return None, None


def _select_departure_leg(
    results: list[dict[str, Any]],
    requested_mode: Optional[str],
) -> tuple[Optional[dict[str, Any]], Optional[datetime]]:
    # Priority:
    # 1) matching mode + time
    # 2) any mode + time
    # 3) matching mode without time
    # 4) any transit leg
    first_matching_without_time: Optional[dict[str, Any]] = None
    first_any_without_time: Optional[dict[str, Any]] = None
    first_any_with_time: Optional[tuple[dict[str, Any], datetime]] = None

    for journey in results:
        if not isinstance(journey, dict):
            continue
        trip_legs = journey.get("tripLegs")
        if not isinstance(trip_legs, list):
            continue

        for leg in trip_legs:
            if not isinstance(leg, dict):
                continue
            service_journey = leg.get("serviceJourney")
            if not isinstance(service_journey, dict):
                continue

            leg_mode = _transport_mode_from_leg(leg)
            has_mode_match = not requested_mode or not leg_mode or leg_mode == requested_mode
            departure_time = _extract_departure_time_from_leg(leg)

            if has_mode_match and departure_time:
                return leg, departure_time

            if departure_time and first_any_with_time is None:
                first_any_with_time = (leg, departure_time)

            if has_mode_match and first_matching_without_time is None:
                first_matching_without_time = leg

            if first_any_without_time is None:
                first_any_without_time = leg

    if first_any_with_time:
        return first_any_with_time
    if first_matching_without_time is not None:
        return first_matching_without_time, None
    if first_any_without_time is not None:
        return first_any_without_time, None
    return None, None


def _transport_mode_to_swedish(mode: str) -> str:
    if mode == "tram":
        return "spårvagn"
    if mode == "bus":
        return "buss"
    return "avgång"


def get_next_departure_summary(
    *,
    destination_name: Optional[str] = None,
    origin_name: Optional[str] = None,
    transport_mode: Optional[str] = None,
) -> VasttrafikResponse:
    """Return a Swedish summary for the next matching Västtrafik departure.

    If destination_name is omitted, this returns the next departure from origin.
    """
    _require_config()
    requested_mode = transport_mode if transport_mode in {"bus", "tram"} else None

    destination_clean = _sanitize_location_name(destination_name or "")
    if destination_clean:
        origin = _resolve_origin(origin_name)
        destination = _resolve_location(destination_clean)
        origin_display = _display_location_name(origin.name)
        destination_display = _display_location_name(destination.name)

        params: list[tuple[str, object]] = [
            ("originGid", origin.gid),
            ("destinationGid", destination.gid),
            ("limit", 6),
            ("includeNearbyStopAreas", "true"),
        ]
        if requested_mode:
            params.append(("transportModes", requested_mode))

        payload = _api_get("/journeys", params=params)
        raw_results = payload.get("results")
        results = raw_results if isinstance(raw_results, list) else []
        if not results:
            mode_label = _transport_mode_to_swedish(transport_mode or "")
            raise VasttrafikError(
                f"Jag hittade ingen {mode_label} från {origin_display} till {destination_display} just nu."
            )

        leg, departure_time = _select_departure_leg(
            [item for item in results if isinstance(item, dict)],
            requested_mode=requested_mode,
        )
        if not leg:
            raise VasttrafikError(
                "Jag hittade ingen kollektivtrafikavgång i svaret från Västtrafik."
            )

        origin_call = leg.get("origin") if isinstance(leg.get("origin"), dict) else {}
        service_journey = (
            leg.get("serviceJourney") if isinstance(leg.get("serviceJourney"), dict) else {}
        )
        line = (
            service_journey.get("line")
            if isinstance(service_journey.get("line"), dict)
            else {}
        )
        line_name = (
            line.get("designation")
            or line.get("shortName")
            or line.get("name")
            or service_journey.get("number")
        )
        direction = service_journey.get("direction")
        origin_stop = (
            origin_call.get("stopPoint")
            if isinstance(origin_call.get("stopPoint"), dict)
            else {}
        )
        platform = origin_stop.get("platform")

        mode_from_line = line.get("transportMode")
        effective_mode = requested_mode or (
            mode_from_line if isinstance(mode_from_line, str) else ""
        )
        noun = _transport_mode_to_swedish(effective_mode)

        if departure_time:
            local_time = departure_time.astimezone(STOCKHOLM_TZ).strftime("%H:%M")
            message_parts = [
                f"Nästa {noun} till {destination_display} från {origin_display} går {local_time}."
            ]
        else:
            message_parts = [
                f"Jag hittade nästa {noun} till {destination_display} från {origin_display}, "
                "men kunde inte läsa exakt avgångstid."
            ]

        details: list[str] = []
        if isinstance(line_name, str) and line_name.strip():
            details.append(f"linje {line_name.strip()}")
        if isinstance(direction, str) and direction.strip():
            details.append(f"mot {direction.strip()}")
        if details:
            message_parts.append(f"Det är {' '.join(details)}.")
        if isinstance(platform, str) and platform.strip():
            message_parts.append(f"Avgångsläge: {platform.strip()}.")

        return VasttrafikResponse(
            message=" ".join(message_parts),
            resolved_origin=origin.name,
            resolved_destination=destination.name,
        )

    # No destination specified: return next departure from origin stop.
    origin = _resolve_origin(origin_name)
    origin_display = _display_location_name(origin.name)
    payload = _api_get(
        f"/stop-areas/{origin.gid}/departures",
        params=[
            ("limit", 20),
            ("offset", 0),
            ("timeSpanInMinutes", 120),
            ("maxDeparturesPerLineAndDirection", 2),
        ],
    )
    raw_results = payload.get("results")
    results = [item for item in raw_results if isinstance(item, dict)] if isinstance(raw_results, list) else []
    if not results:
        mode_label = _transport_mode_to_swedish(transport_mode or "")
        raise VasttrafikError(f"Jag hittade ingen {mode_label} från {origin_display} just nu.")

    departure, departure_time = _select_stop_departure(results, requested_mode=requested_mode)
    if not departure:
        raise VasttrafikError(f"Jag hittade ingen { _transport_mode_to_swedish(transport_mode or '') } från {origin_display} just nu.")

    service_journey = (
        departure.get("serviceJourney")
        if isinstance(departure.get("serviceJourney"), dict)
        else {}
    )
    line = service_journey.get("line") if isinstance(service_journey.get("line"), dict) else {}
    line_name = (
        line.get("designation")
        or line.get("shortName")
        or line.get("name")
        or service_journey.get("number")
    )
    direction = service_journey.get("direction")
    stop_point = (
        departure.get("stopPoint")
        if isinstance(departure.get("stopPoint"), dict)
        else {}
    )
    platform = stop_point.get("platform")
    mode_from_line = line.get("transportMode")
    effective_mode = requested_mode or (mode_from_line if isinstance(mode_from_line, str) else "")
    noun = _transport_mode_to_swedish(effective_mode)

    if departure_time:
        local_time = departure_time.astimezone(STOCKHOLM_TZ).strftime("%H:%M")
        message_parts = [f"Nästa {noun} från {origin_display} går {local_time}."]
    else:
        message_parts = [
            f"Jag hittade nästa {noun} från {origin_display}, men kunde inte läsa exakt avgångstid."
        ]

    details = []
    if isinstance(line_name, str) and line_name.strip():
        details.append(f"linje {line_name.strip()}")
    if isinstance(direction, str) and direction.strip():
        details.append(f"mot {direction.strip()}")
    if details:
        message_parts.append(f"Det är {' '.join(details)}.")
    if isinstance(platform, str) and platform.strip():
        message_parts.append(f"Avgångsläge: {platform.strip()}.")

    return VasttrafikResponse(
        message=" ".join(message_parts),
        resolved_origin=origin.name,
    )
