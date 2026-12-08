from typing import Optional, Tuple


DEFAULT_MEMORY_MATCH_THRESHOLD = 0.4


# Optional per-object thresholds. Keys are stripped, lowercase descriptions.
OBJECT_THRESHOLD_OVERRIDES = {}

def _normalize_name(text: Optional[str]) -> str:
    if text is None:
        return ""
    return str(text).strip().lower()


def get_memory_match_threshold(object_name: Optional[str], fallback_threshold: Optional[float] = None) -> Tuple[float, str]:
    normalized_name = _normalize_name(object_name)
    if fallback_threshold is None:
        fallback_threshold = DEFAULT_MEMORY_MATCH_THRESHOLD

    if normalized_name in OBJECT_THRESHOLD_OVERRIDES:
        return float(OBJECT_THRESHOLD_OVERRIDES[normalized_name]), f"object:{normalized_name}"

    return float(fallback_threshold), "default"
