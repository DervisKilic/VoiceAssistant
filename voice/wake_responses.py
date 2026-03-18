"""
Randomized wake-word and stop-word responses for the assistant.

Import and use:
    get_random_wake_response()
    get_random_stop_response()
wherever you want responses.
"""

from __future__ import annotations

import random
from typing import Sequence


_WAKE_RESPONSES: Sequence[str] = (
    "Ja, Vad fan vill du, Kanin jäävel!",
    "Fan. inte du igen. Ska du störa hela jävla tiden?",
    "Snälla Inte nu. Farmor har pundat tjack och är helt galen",

)

_STOP_RESPONSES: Sequence[str] = (
    "Men för i helvete, ska du redan sluta? Bamse hann ju knappt ta sin dunder tjack honung!",
    "Nu får du ge dig! Till och med Skalman stänger av dig med sin förbannade mat-och-sov-klocka!",
    "Sluta skrika STOPP! Du låter som Lille Skutt när han ser sig själv!",
    "Gå och lägg dig, du är värre än Katten Jansson efter två glas hembränt.",
    "Men snälla nån…sluta skrik? Kan du bestämma dig nån gång eller ska kanin jäveln få pann,ik igen?",
    "Vargen brukade vara elak, men du. du tar fan priset, Dra åt helvete",

)

_UNKNOWN_RESPONSES: Sequence[str] = (
    "Jag förstod inte ett skiit av det där. Prata som folk!",
    "Sluta mummla, din jävla idiot!",
    "Skalman skulle behöva uppfinna en översättare bara för dig.",
    "Försök igen… den där dyngan fattade inte ens Vargen.",
    "Jag förstod dig lika bra som Katten Jansson förstår nykterhet.",
    "Är du full eller bara dum i huvudet? Säg det tydligare!",
    "Det där lät som när Lille Skutt försöker rappa. Fattar ingenting",
    "Vad i helvete sa du? Det lät som Husmusen efter sju jägger!",
    "Vafan säger du? Är du dansk eller bara full?",
    "Vad fan var det där? Har du någon form av kognetiva begränsningar.",

)


def get_random_wake_response() -> str:
    """Return a random wake-word response string."""
    return random.choice(_WAKE_RESPONSES)


def get_random_stop_response() -> str:
    """Return a random stop-word response string."""
    return random.choice(_STOP_RESPONSES)

def get_random_unknown_response() -> str:
    """Return a random unknown-command response string."""
    return random.choice(_UNKNOWN_RESPONSES)
