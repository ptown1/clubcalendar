"""Extract date mentions from an email and its OCR'd posters."""
from AI.find_date import ParsedDate, find_all_dates as parse_dates


def find_all_dates(text: str, sent_date=None, *, poster_text: str = "",
                   local_timezone="America/New_York") -> list[ParsedDate]:
    matches = parse_dates(text, sent_date, local_timezone=local_timezone)
    for poster in poster_text.split("\n\n"):
        if poster.strip():
            # OCR wraps phrases such as "November 12" across lines.
            matches.extend(parse_dates(" ".join(poster.splitlines()), sent_date,
                                       local_timezone=local_timezone))
    return matches
