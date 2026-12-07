"""Classify an in-person event announcement using the local trained model."""
import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

if __package__:
    from .find_date import find_all_dates
    from .find_time import find_all_times
else:
    from find_date import find_all_dates
    from find_time import find_all_times

MODEL = Path(__file__).with_name("event_classifier.json")


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+\.\w+", " linktoken ", text)
    text = re.sub(r"\b\d{1,2}(?::\d{2})?\s*[ap]\.?m\b", " clocktime ", text)
    return re.findall(r"[a-z]+|\d+", re.sub(r"\d+", " numbertoken ", text))


def fields(email):
    body = re.split(r"this email was (?:instantly )?sent to all college listservs",
                    email.get("Body", ""), maxsplit=1, flags=re.I)[0]
    return tokens(email.get("Subject", "")), tokens(body)


def features(subject, body):
    result = set()
    for prefix, words in [("", body), ("", subject), ("title ", subject)]:
        result.update(prefix + word for word in words)
        result.update(prefix + a + " " + b for a, b in zip(words, words[1:]))
    return result


def email_features(email):
    terms = features(*fields(email))
    text = email.get("Subject", "") + "\n" + email.get("Body", "")
    dates = email.get("extracted_dates")
    if dates is None:
        dates = [vars(d) for d in find_all_dates(text, email.get("Date"))]
    times = email.get("extracted_times")
    if times is None:
        times = [vars(t) for t in find_all_times(text)]

    # Capped counts capture scheduling detail without memorizing calendar dates.
    for name, matches in (("date", dates), ("time", times)):
        terms.add(f"schedule:{name}-count={min(3, len(matches))}")
    if dates and times:
        terms.add("schedule:date-and-time")
    for d in dates:
        terms.add("schedule:relative-date" if d["relative"] else "schedule:absolute-date")
    for t in times:
        terms.add("schedule:ambiguous-time" if t["ambiguous"] else "schedule:unambiguous-time")
        if t["tz"]:
            terms.add("schedule:time-zone")
    return terms


def predict(model, email):
    terms = email_features(email) if model.get("uses_extracted_dates_times") else features(*fields(email))
    score = model["intercept"] + math.fsum(model["weights"].get(t, 0) for t in terms)
    return score >= 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--body", default="")
    parser.add_argument("--date", help="Email send timestamp (RFC 2822), for relative dates")
    args = parser.parse_args()
    model = json.loads(MODEL.read_text())
    print(json.dumps({"is_event": predict(model, {"Subject": args.subject, "Body": args.body,
                                                 "Date": args.date})}))
