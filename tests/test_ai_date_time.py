import unittest
from datetime import date, datetime
from zoneinfo import ZoneInfo

from AI.find_date import find_all_dates
from AI.find_time import find_all_times


class EmailDateTimeTests(unittest.TestCase):
    def test_local_date_rollover(self):
        sent = "Wed, 04 Nov 2026 01:28:02 +0000"
        self.assertEqual(find_all_dates("tomorrow", sent)[0].to_date(), date(2026, 11, 4))
        self.assertEqual(find_all_dates("tomorrow", sent, local_timezone="UTC")[0].day, 5)
        summer = datetime(2026, 7, 2, 4, 15, tzinfo=ZoneInfo("UTC"))
        self.assertEqual(find_all_dates("today", summer)[0].day, 2)
        self.assertEqual(find_all_dates("today", date(2026, 7, 2))[0].day, 2)

    def test_event_now_and_countdowns(self):
        sent = "Fri, 04 Dec 2026 04:45:00 +0000"  # Dec 3, 11:45 pm in New York
        text = "Happening now! Another session starts in 30 minutes."
        self.assertEqual([d.to_date() for d in find_all_dates(text, sent)],
                         [date(2026, 12, 3), date(2026, 12, 4)])
        self.assertEqual([d.day for d in find_all_dates(text, sent, local_timezone="UTC")],
                         [4, 4])
        self.assertEqual(find_all_dates(text), [])

    def test_registration_language(self):
        sent = date(2026, 12, 3)
        for text in ("Register now!", "Sign up right now", "Register for the workshop now!",
                     "Registration starts now", "Registration opens in 30 minutes"):
            with self.subTest(text=text):
                self.assertEqual(find_all_dates(text, sent), [])
        self.assertEqual([d.day for d in find_all_dates("Register now for a workshop tomorrow", sent)],
                         [4])

    def test_weekday_in_range(self):
        for text in ("December 5 through Tuesday, December 8, 2026",
                     "Sessions start Saturday, December 5, and run through Tuesday, December 8."):
            with self.subTest(text=text):
                self.assertEqual([d.to_date() for d in find_all_dates(text, date(2026, 12, 3))],
                                 [date(2026, 12, day) for day in range(5, 9)])

    def test_shared_month_and_year(self):
        for text in ("November 2, 9, 16, 23 & 30, 2026", "2, 9, 16, 23 and 30 November 2026"):
            self.assertEqual([d.to_date() for d in find_all_dates(text)],
                             [date(2026, 11, n) for n in (2, 9, 16, 23, 30)])

    def test_inclusive_ranges(self):
        for text in ("2–14 January 2027", "Jan. 2nd through 14th, 2027",
                     "1/2/27-1/14/27"):
            self.assertEqual([d.to_date() for d in find_all_dates(text)],
                             [date(2027, 1, n) for n in range(2, 15)])
        self.assertEqual([d.to_date() for d in find_all_dates("Dec 31 to Jan 2, 2027")],
                         [date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 2)])
        self.assertEqual([d.day for d in find_all_dates("Feb 28–Mar 1, 2028")], [28, 29, 1])

    def test_clock_range_after_date(self):
        self.assertEqual([d.day for d in find_all_dates("Dec 1, 6-8 pm")], [1])

    def test_clock_spacing(self):
        for text in ("5 :00 PM – 8: 00 PM", "5 ; 00 PM – 8 ;00 PM"):
            self.assertEqual([(t.hour, t.minute) for t in find_all_times(text)], [(17, 0), (20, 0)])
        match, = find_all_times("11 : 30 - 1 : 00 PM")
        self.assertEqual((match.hour, match.minute), (11, 30))
        match, = find_all_times("6 :30 pm")
        self.assertEqual(match.text, "6 :30 pm")
