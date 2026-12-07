"""Enrich AI/data/emails.json. Run with python -m AI.add_email_dates_times."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from AI.find_date import find_all_dates
from AI.find_time import find_all_times


def main():
    path = Path(__file__).with_name("data") / "emails.json"
    emails = json.loads(path.read_text(encoding="utf-8"))
    for email in emails:
        text = email["Subject"] + "\n" + email["Body"]
        dates = find_all_dates(text, email["Date"], local_timezone="America/New_York")
        email["extracted_dates"] = [asdict(match) for match in dates]
        email["extracted_times"] = [asdict(match) for match in find_all_times(text)]

    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as temp:
        pending = Path(temp.name)
    try:
        with pending.open("w", encoding="utf-8") as output:
            json.dump(emails, output, ensure_ascii=False, indent=2)
            output.write("\n")
        pending.chmod(path.stat().st_mode)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)

    print(f"Updated {len(emails)} emails.")


if __name__ == "__main__":
    main()
