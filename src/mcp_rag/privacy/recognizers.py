"""Extra Presidio recognizers for what v0.3 missed (v0.8).

Measured on the Gretel finance set (docs/pii-results.md), the v0.3
setup caught only 54% of street addresses and none of the SWIFT codes,
PINs or most bank account numbers. Presidio has no address recognizer
at all, and these values are just letters and digits without context.

Each recognizer is a regex. The risky ones (a bare 8-letter word or a
4-digit number is usually *not* PII) start with a low score, under
MIN_SCORE, and only count when a context word is near ("SWIFT", "PIN",
"account"): Presidio's context enhancer raises the score then.
"""

import ipaddress

from presidio_analyzer import Pattern, PatternRecognizer

# Street types: common UK/US forms plus the USPS standard suffix list
# (real US addresses use "Forks", "Lodge", "Villages", "Tunnel" ...).
STREET_TYPES = "|".join(
    sorted(
        set(
            """Street St Avenue Ave Road Rd Lane Ln Drive Dr Boulevard Blvd Way Court Ct Place Pl Square Sq
            Terrace Motorway Highway Hwy Parkway Pkwy Circle Cir Crescent Close Row Gardens Grove Hill Hills
            Park Parks Trail Plaza Alley Mews Walk Wharf Quay Expressway Freeway Turnpike Pike Loop Run Path
            Point Points Ridge Ridges Alley Annex Arcade Bayou Beach Bend Bluff Bluffs Bottom Branch Bridge
            Brook Brooks Burg Burgs Bypass Camp Canyon Cape Causeway Center Centers Circles Cliff Cliffs Club
            Common Commons Corner Corners Course Courts Cove Coves Creek Crest Crossing Crossroad Curve Dale
            Dam Divide Drives Estate Estates Extension Extensions Fall Falls Ferry Field Fields Flat Flats
            Ford Fords Forest Forge Forges Fork Forks Fort Freeway Garden Gateway Glen Glens Green Greens
            Groves Harbor Harbors Haven Heights Hollow Inlet Island Islands Isle Junction Junctions Key Keys
            Knoll Knolls Lake Lakes Land Landing Lanes Light Lights Lock Locks Lodge Manor Manors Meadow
            Meadows Mill Mills Mission Mount Mountain Mountains Neck Orchard Oval Overpass Pass Passage
            Pine Pines Plain Plains Port Ports Prairie Radial Ramp Ranch Rapid Rapids Rest Roads Route Shoal
            Shoals Shore Shores Skyway Spring Springs Spur Spurs Squares Station Stravenue Stream Streets
            Summit Terrace Throughway Trace Track Trafficway Trailer Tunnel Underpass Union Unions Valley
            Valleys Via Viaduct View Views Village Villages Ville Vista Walks Wall Ways Well Wells""".split()
        ),
        key=len,
        reverse=True,  # longest first, so "Villages" wins over "Village"
    )
)
UNIT = r"(?:,?\s+(?:Apt\.?|Apartment|Suite|Ste\.?|Unit|Flat|Floor|#)\s*[A-Za-z0-9-]+)?"


def extra_recognizers() -> list[PatternRecognizer]:
    return [
        PatternRecognizer(
            supported_entity="STREET_ADDRESS",
            patterns=[
                # "123 Main Street", "030 Campbell Motorway, Apt. 4", "9 W. 12th St"
                Pattern(
                    "number + street name + street type",
                    rf"\b\d{{1,6}}[A-Za-z]?\s+(?:[A-Z][a-zA-Z'.-]*\s+|\d{{1,3}}(?:st|nd|rd|th)\s+){{1,4}}(?:{STREET_TYPES})\b\.?{UNIT}",
                    0.6,
                ),
                # "PO Box 1234"
                Pattern("post office box", r"\bP\.?\s?O\.?\s+Box\s+\d{1,6}\b", 0.6),
            ],
        ),
        PatternRecognizer(
            supported_entity="SWIFT_CODE",
            patterns=[
                # with a digit or the XXX branch code it is rarely an ordinary word
                Pattern("swift/bic with digit", r"\b[A-Z]{6}(?=[A-Z0-9]*\d|[A-Z0-9]{2}XXX)[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b", 0.5),
                Pattern("swift/bic letters only", r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b", 0.05),
            ],
            context=["swift", "bic", "bank identifier"],
        ),
        PatternRecognizer(
            supported_entity="ACCOUNT_NUMBER",
            patterns=[
                # UK BBAN: 4-letter bank code + 6-digit sort code + 8-digit account
                Pattern("uk bban", r"\b[A-Z]{4}\d{14}\b", 0.5),
                Pattern("account digits", r"\b(?:[A-Z]{2,4}\d{2})?\d{6,18}\b", 0.05),
            ],
            context=["account", "acct", "a/c", "routing", "aba", "sort code", "bban", "iban", "member", "customer"],
        ),
        PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            patterns=[
                # "+1-800-123-4567", "+44 20 7946 0958": international format, even
                # when the phone library rejects the number as not assigned
                Pattern("international phone", r"(?<![\w+])\+\d{1,3}[\s.-]?\(?\d{1,4}\)?(?:[\s.-]?\d{2,4}){2,4}\b", 0.5)
            ],
            name="InternationalPhoneRecognizer",
        ),
        PatternRecognizer(
            supported_entity="PIN",
            patterns=[Pattern("pin digits", r"\b\d{4,6}\b", 0.05)],
            context=["pin", "passcode", "security code", "cvv", "cvc"],
        ),
        Ipv6Recognizer(),
    ]


class Ipv6Recognizer(PatternRecognizer):
    """IPv6 addresses, checked with Python's parser (a time like 12:30:45 is not one)."""

    def __init__(self):
        super().__init__(
            supported_entity="IP_ADDRESS",
            patterns=[Pattern("ipv6 candidate", r"(?<![\w:])[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:]+(?![\w:])", 0.6)],
            name="Ipv6Recognizer",
        )

    def validate_result(self, pattern_text: str) -> bool:
        try:
            ipaddress.IPv6Address(pattern_text)
        except ValueError:
            return False
        return pattern_text.count(":") >= 3


# Entity types added to DEFAULT_ENTITIES by the "presidio+" setup.
EXTRA_ENTITIES = (
    "STREET_ADDRESS",
    "SWIFT_CODE",
    "ACCOUNT_NUMBER",
    "PIN",
    "US_SSN",
    "US_BANK_NUMBER",
    "US_PASSPORT",
    "US_ITIN",
    "UK_NHS",
    "CRYPTO",
    "MAC_ADDRESS",
)
