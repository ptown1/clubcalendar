"""Extract time mentions from an email and its OCR'd posters."""
from AI.find_time import ParsedTime, find_all_times as parse_times


def find_all_times(text: str, *, poster_text: str = "") -> list[ParsedTime]:
    matches = parse_times(text)
    for poster in poster_text.split("\n\n"):
        if poster.strip():
            # Run the existing bare-hour fallback independently for each poster.
            matches.extend(parse_times(" ".join(poster.splitlines())))
    return matches
