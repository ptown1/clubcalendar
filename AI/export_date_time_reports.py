"""Export email-level reports for the rule requiring both a date and a time."""

import json
from pathlib import Path


def main():
    data = Path(__file__).with_name("data")
    emails = json.loads((data / "emails.json").read_text(encoding="utf-8"))
    records = json.loads((data / "events.json").read_text(encoding="utf-8"))
    labels = {record["email_id"]: record["is_event"] for record in records}
    ids = {email["email_id"] for email in emails}
    if (ids != labels.keys() or len(ids) != len(emails) or len(labels) != len(records)
            or any(type(label) is not bool for label in labels.values())):
        raise ValueError("Expected one boolean event label per unique email ID")

    mistakes = []
    timed_non_events = []
    for email in emails:
        actual = labels[email["email_id"]]
        predicted = bool(email["extracted_dates"] and email["extracted_times"])
        row = dict(email, labeled_is_event=actual, predicted_is_event=predicted)
        if predicted != actual:
            mistakes.append(row)
        if email["extracted_times"] and not actual:
            timed_non_events.append(row)

    for name, rows in [("date_time_rule_misclassifications", mistakes),
                       ("non_events_with_times", timed_non_events)]:
        path = data / f"{name}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(rows)} emails")


if __name__ == "__main__":
    main()
