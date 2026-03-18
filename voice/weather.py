"""
Modul med väderhantering för den svenska röstassistenten.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from zoneinfo import ZoneInfo

import requests


GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
SMHI_FORECAST_URL_TEMPLATE = (
    "https://opendata-download-metfcst.smhi.se/api/category/pmp3g/version/2/"
    "geotype/point/lon/{lon}/lat/{lat}/data.json"
)
SMHI_DEFAULT_TIMEZONE = "Europe/Stockholm"
SMHI_MISSING_VALUE = 9999

SMHI_SYMBOL_DESCRIPTIONS: Dict[int, str] = {
    1: "klart",
    2: "nästan klart",
    3: "växlande molnighet",
    4: "halvklart",
    5: "molnigt",
    6: "mulet",
    7: "dimma",
    8: "lätta regnskurar",
    9: "måttliga regnskurar",
    10: "kraftiga regnskurar",
    11: "åskväder",
    12: "lätta snöblandade skurar",
    13: "måttliga snöblandade skurar",
    14: "kraftiga snöblandade skurar",
    15: "lätta snöbyar",
    16: "måttliga snöbyar",
    17: "kraftiga snöbyar",
    18: "lätt regn",
    19: "måttligt regn",
    20: "kraftigt regn",
    21: "åska",
    22: "lätt snöblandat regn",
    23: "måttligt snöblandat regn",
    24: "kraftigt snöblandat regn",
    25: "lätt snöfall",
    26: "måttligt snöfall",
    27: "kraftigt snöfall",
}

SMHI_PRECIPITATION_CATEGORIES: Dict[int, str] = {
    1: "snö",
    2: "snöblandat regn",
    3: "regn",
    4: "duggregn",
    5: "underkylt regn",
    6: "underkylt duggregn",
}


class WeatherError(Exception):
    """Specialiserat undantag för väderfel."""


@dataclass(frozen=True)
class WeatherResponse:
    message: str
    resolved_location: str


@dataclass(frozen=True)
class GeocodeResult:
    name: str
    latitude: float
    longitude: float
    country: Optional[str]
    timezone: Optional[str]


def _sanitize_location_name(name: str) -> str:
    return " ".join(name.strip().split())


@lru_cache(maxsize=64)
def _cached_geocode(query: str) -> GeocodeResult:
    params = {
        "name": query,
        "count": 1,
        "language": "sv",
        "format": "json",
    }
    response = requests.get(GEOCODE_URL, params=params, timeout=10)
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results") or []
    if not results:
        raise WeatherError(f"Jag kunde inte hitta platsen \"{query}\".")
    result = results[0]
    return GeocodeResult(
        name=result.get("name", query),
        latitude=result["latitude"],
        longitude=result["longitude"],
        country=result.get("country"),
        timezone=result.get("timezone"),
    )


def _round_value(value: Optional[float]) -> Optional[int]:
    if value is None:
        return None
    return int(round(value))


def _describe_weather_symbol(code: Optional[int]) -> str:
    if code is None:
        return "okänt väder"
    return SMHI_SYMBOL_DESCRIPTIONS.get(code, "okänt väder")


def _format_location_name(result: GeocodeResult) -> str:
    return result.name


def _format_coord(value: float) -> str:
    return f"{value:.4f}"


def _resolve_timezone(name: Optional[str]) -> ZoneInfo:
    if name:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return ZoneInfo(SMHI_DEFAULT_TIMEZONE)


def _extract_parameters(entry: dict) -> Dict[str, float]:
    parameters = entry.get("parameters") or []
    result: Dict[str, float] = {}
    for parameter in parameters:
        name = parameter.get("name")
        values = parameter.get("values") or []
        if not name or not values:
            continue
        value = values[0]
        if value == SMHI_MISSING_VALUE:
            continue
        if name in {"Wsymb2", "pcat"}:
            try:
                result[name] = float(int(value))
            except (TypeError, ValueError):
                continue
        else:
            try:
                result[name] = float(value)
            except (TypeError, ValueError):
                continue
    return result


def _parse_time_series(
    time_series: Iterable[dict], timezone: ZoneInfo
) -> List[Tuple[datetime, Dict[str, float]]]:
    parsed: List[Tuple[datetime, Dict[str, float]]] = []
    for entry in time_series:
        raw_time = entry.get("validTime")
        if not raw_time:
            continue
        try:
            utc_dt = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
        except ValueError:
            continue
        local_dt = utc_dt.astimezone(timezone)
        params = _extract_parameters(entry)
        parsed.append((local_dt, params))
    return parsed


def _select_symbol_code(entries: Sequence[Tuple[datetime, Dict[str, float]]]) -> Optional[int]:
    candidates = [
        (entry_dt, int(params["Wsymb2"]))
        for entry_dt, params in entries
        if "Wsymb2" in params
    ]
    if not candidates:
        return None
    _, best_code = min(
        candidates, key=lambda item: (abs(item[0].hour - 12), item[0].minute)
    )
    return best_code


def _describe_precipitation(
    entries: Sequence[Tuple[datetime, Dict[str, float]]]
) -> Optional[str]:
    categories = [
        int(params["pcat"])
        for _, params in entries
        if "pcat" in params and params["pcat"] >= 0
    ]
    categories = [cat for cat in categories if cat > 0]
    rates = [
        params["pmean"]
        for _, params in entries
        if "pmean" in params and params["pmean"] is not None
    ]
    rates = [rate for rate in rates if rate > 0]

    if not categories and not rates:
        return None

    category = Counter(categories).most_common(1)[0][0] if categories else None
    description = SMHI_PRECIPITATION_CATEGORIES.get(category or 0, "nederbörd")

    if rates:
        max_rate = max(rates)
        return f"Det kan bli {description} upp till {max_rate:.1f} millimeter per timme."
    if category:
        return f"Det kan förekomma {description}."
    return None


def _build_current_weather_message(
    descriptor: str,
    location: str,
    entries: Sequence[Tuple[datetime, Dict[str, float]]],
    now_local: datetime,
) -> str:
    upcoming = [entry for entry in entries if entry[0] >= now_local]
    selected_dt, selected_params = upcoming[0] if upcoming else entries[-1]

    description = _describe_weather_symbol(
        int(selected_params["Wsymb2"]) if "Wsymb2" in selected_params else None
    )
    temperature = _round_value(selected_params.get("t"))
    windspeed = _round_value(selected_params.get("ws"))
    precip = _describe_precipitation([(selected_dt, selected_params)])

    parts = [f"{descriptor.capitalize()} i {location} är det {description}."]
    if temperature is not None:
        parts.append(f"Temperaturen är {temperature} grader.")
    if windspeed is not None:
        parts.append(f"Vinden blåser {windspeed} meter per sekund.")
    if precip:
        parts.append(precip)
    return " ".join(parts)


def _build_daily_weather_message(
    descriptor: str,
    location: str,
    entries: Sequence[Tuple[datetime, Dict[str, float]]],
) -> str:
    temperatures = [params["t"] for _, params in entries if "t" in params]
    if not temperatures:
        raise WeatherError("Jag kunde inte läsa av temperaturen för prognosen.")

    temp_min = _round_value(min(temperatures))
    temp_max = _round_value(max(temperatures))

    wind_values = [params["ws"] for _, params in entries if "ws" in params]
    wind_max = _round_value(max(wind_values)) if wind_values else None

    symbol = _describe_weather_symbol(_select_symbol_code(entries))
    precip = _describe_precipitation(entries)

    parts = [f"{descriptor.capitalize()} i {location} blir det {symbol}."]

    if temp_min is not None and temp_max is not None:
        if temp_min == temp_max:
            parts.append(f"Temperaturen väntas omkring {temp_max} grader.")
        else:
            parts.append(f"Temperaturen väntas mellan {temp_min} och {temp_max} grader.")
    elif temp_max is not None:
        parts.append(f"Temperaturen väntas upp till {temp_max} grader.")

    if wind_max is not None:
        parts.append(f"Vinden kan nå {wind_max} meter per sekund.")

    if precip:
        parts.append(precip)

    return " ".join(parts)


def get_weather_summary(
    location_name: str,
    target_date: date,
    descriptor: str,
) -> WeatherResponse:
    """
    Hämtar en vädersammanfattning för en given plats och dag.

    Args:
        location_name: Namn på platsen som användaren angav.
        target_date: Datum att hämta prognosen för.
        descriptor: Kort svensk text (t.ex. 'idag', 'imorgon') för utskriften.
    """
    sanitized = _sanitize_location_name(location_name)
    if not sanitized:
        raise WeatherError("Ingen plats angavs.")

    geo = _cached_geocode(sanitized.lower())
    timezone = _resolve_timezone(geo.timezone)

    forecast_url = SMHI_FORECAST_URL_TEMPLATE.format(
        lon=_format_coord(geo.longitude), lat=_format_coord(geo.latitude)
    )

    response = requests.get(forecast_url, timeout=10)
    response.raise_for_status()
    payload = response.json()

    time_series = payload.get("timeSeries") or []
    if not time_series:
        raise WeatherError("Jag fick inget prognosdata från SMHI.")

    parsed_series = _parse_time_series(time_series, timezone)
    if not parsed_series:
        raise WeatherError("Jag kunde inte tolka prognosen från SMHI.")

    entries_for_day = [
        entry for entry in parsed_series if entry[0].date() == target_date
    ]
    if not entries_for_day:
        raise WeatherError("Jag hittade inget väder för det datumet.")

    location_display = _format_location_name(geo)
    now_local = datetime.now(timezone)

    if target_date == now_local.date():
        message = _build_current_weather_message(
            descriptor, location_display, entries_for_day, now_local
        )
    else:
        message = _build_daily_weather_message(
            descriptor, location_display, entries_for_day
        )

    return WeatherResponse(message=message, resolved_location=geo.name)
