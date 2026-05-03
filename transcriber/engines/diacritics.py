"""Romanian diacritics conversion utilities."""

# Modern (Unicode) to legacy (Windows-1250 compatible) mappings
MODERN_TO_LEGACY = {
    "ș": "ş",  # U+0219 -> s with cedilla
    "Ș": "Ş",  # U+0218 -> S with cedilla
    "ț": "ţ",  # U+021B -> t with cedilla
    "Ț": "Ţ",  # U+021A -> T with cedilla
}

LEGACY_TO_MODERN = {v: k for k, v in MODERN_TO_LEGACY.items()}


def to_legacy(text: str) -> str:
    """Convert modern Romanian diacritics to legacy (cedilla) forms."""
    for modern, legacy in MODERN_TO_LEGACY.items():
        text = text.replace(modern, legacy)
    return text


def to_modern(text: str) -> str:
    """Convert legacy Romanian diacritics to modern (comma-below) forms."""
    for legacy, modern in LEGACY_TO_MODERN.items():
        text = text.replace(legacy, modern)
    return text


def has_modern_diacritics(text: str) -> bool:
    """Check if text contains modern Romanian diacritics."""
    return any(char in text for char in MODERN_TO_LEGACY)


def has_legacy_diacritics(text: str) -> bool:
    """Check if text contains legacy Romanian diacritics."""
    return any(char in text for char in LEGACY_TO_MODERN)
