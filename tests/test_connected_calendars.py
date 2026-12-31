"""A connected calendar shows what the calendar shows, and neither side undoes the other.

The files are what Google, Outlook and iCloud hand out, shortened. `Cloud` is a CalDAV server as far
as Cagentic can tell.
"""

from __future__ import annotations

import base64
import logging
import re
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import requests

from cagentic import hang_up, ical, integrations, personal_os, steps, storage, tools

PRIVATE = "https://calendar.google.com/calendar/ical/me%40gmail.com/private-5f3a9c/basic.ics"


@pytest.fixture(autouse=True)
def own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    storage._MIGRATED.clear()


def _calendar(*events: str, before: str = "") -> str:
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", *before.split("\n")]
    for event in events:
        lines += [
            "BEGIN:VEVENT",
            *(line.strip() for line in event.strip().split("\n")),
            "END:VEVENT",
        ]
    return "\r\n".join([*(line for line in lines if line), "END:VCALENDAR", ""])


# In UTC, never by the name of a place: Windows has no list of those.
def _at(*moment: int) -> float:
    return datetime(*moment, tzinfo=timezone.utc).timestamp()


def _starts(text: str, now: float, title: str = "") -> list[str]:
    return [
        datetime.fromtimestamp(event["start_at"], timezone.utc).strftime("%Y-%m-%d %H:%M")
        for event in sorted(ical.read(text, now).events, key=lambda e: e["start_at"])
        if title in event["title"]
    ]


# ------------------------------------------------------- what a file says ----

NEW_YORK = """BEGIN:VTIMEZONE
TZID:Eastern Standard Time
BEGIN:STANDARD
DTSTART:16010101T020000
TZOFFSETFROM:-0400
TZOFFSETTO:-0500
RRULE:FREQ=YEARLY;INTERVAL=1;BYDAY=1SU;BYMONTH=11
END:STANDARD
BEGIN:DAYLIGHT
DTSTART:16010101T020000
TZOFFSETFROM:-0500
TZOFFSETTO:-0400
RRULE:FREQ=YEARLY;INTERVAL=1;BYDAY=2SU;BYMONTH=3
END:DAYLIGHT
END:VTIMEZONE"""

BERLIN = """BEGIN:VTIMEZONE
TZID:Europe/Berlin
BEGIN:DAYLIGHT
TZOFFSETFROM:+0100
TZOFFSETTO:+0200
DTSTART:19700329T020000
RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=-1SU
END:DAYLIGHT
BEGIN:STANDARD
TZOFFSETFROM:+0200
TZOFFSETTO:+0100
DTSTART:19701025T030000
RRULE:FREQ=YEARLY;BYMONTH=10;BYDAY=-1SU
END:STANDARD
END:VTIMEZONE"""


def test_a_meeting_that_is_every_week_is_there_every_week():
    # It was there once, on the first Monday there ever was.
    text = _calendar(
        """UID:standup@google.com
        DTSTART;TZID=Europe/Berlin:20260105T093000
        DTEND;TZID=Europe/Berlin:20260105T094500
        RRULE:FREQ=WEEKLY;BYDAY=MO
        EXDATE;TZID=Europe/Berlin:20260316T093000
        SUMMARY:Standup""",
        """UID:standup@google.com
        RECURRENCE-ID;TZID=Europe/Berlin:20260330T093000
        DTSTART;TZID=Europe/Berlin:20260331T140000
        DTEND;TZID=Europe/Berlin:20260331T141500
        SUMMARY:Standup moved""",
        """UID:standup@google.com
        RECURRENCE-ID;TZID=Europe/Berlin:20260406T093000
        DTSTART;TZID=Europe/Berlin:20260406T093000
        STATUS:CANCELLED
        SUMMARY:Standup""",
        before=BERLIN,
    )
    now = _at(2026, 3, 1)
    starts = _starts(text, now)
    assert [day for day in starts if "2026-03-09" <= day < "2026-04-15"] == [
        "2026-03-09 08:30",  # half past nine in Berlin
        "2026-03-23 08:30",  # the 16th was left out
        "2026-03-31 12:00",  # the 30th was moved to two o'clock, and the clocks went on in between
        "2026-04-13 07:30",  # the 6th was called off, and it is still half past nine there
    ]
    assert starts[-1] > "2027-03"  # it has no end, so it is told for a year ahead
    # A moved one is still the same one, and each has a name of its own.
    names = [event["uid"] for event in ical.read(text, now).events]
    assert len(set(names)) == len(names)
    assert {
        e["title"] for e in ical.read(text, now).events if e["uid"].endswith("20260330T073000Z")
    } == {"Standup moved"}


@pytest.mark.parametrize(
    ("start", "rule", "expected"),
    [
        ("20260130T100000Z", "FREQ=MONTHLY;BYDAY=-1FR", ["2026-01-30", "2026-02-27", "2026-03-27"]),
        ("20260131T100000Z", "FREQ=MONTHLY", ["2026-01-31", "2026-03-31", "2026-05-31"]),
        ("20260105T100000Z", "FREQ=DAILY;INTERVAL=2;COUNT=3", ["2026-01-05", "2026-01-07", "2026-01-09"]),
        ("20260106T100000Z", "FREQ=WEEKLY;INTERVAL=2;WKST=SU;BYDAY=TU,SU;COUNT=4",
         ["2026-01-06", "2026-01-18", "2026-01-20", "2026-02-01"]),
        ("20260107T220000Z", "FREQ=DAILY;UNTIL=20260109T220000Z", ["2026-01-07", "2026-01-08", "2026-01-09"]),
        ("20260130T100000Z", "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1;COUNT=3",
         ["2026-01-30", "2026-02-27", "2026-03-31"]),
        # A rule nobody here understands doesn't make the event disappear.
        ("20260105T100000Z", "FREQ=HOURLY;INTERVAL=5", ["2026-01-05"]),
    ],
)  # fmt: skip
def test_every_usual_rhythm_is_understood(start, rule, expected):
    text = _calendar(f"UID:x\nDTSTART:{start}\nRRULE:{rule}\nSUMMARY:Rent")
    days = [day[:10] for day in _starts(text, _at(2026, 1, 1))]
    assert days[: len(expected)] == expected
    if "COUNT" in rule or "UNTIL" in rule or "HOURLY" in rule:
        assert days == expected


def test_a_birthday_from_long_ago_is_this_year_and_next():
    text = _calendar("UID:b\nDTSTART;VALUE=DATE:19520105\nRRULE:FREQ=YEARLY\nSUMMARY:Ayşe")
    events = ical.read(text, _at(2026, 12, 20)).events
    days = [
        datetime.fromtimestamp(event["start_at"]).strftime("%Y-%m-%d %H:%M") for event in events
    ]
    assert days == ["2026-01-05 00:00", "2027-01-05 00:00", "2028-01-05 00:00"]
    assert all(event["all_day"] for event in events)
    # One day, whatever the clocks do in between.
    assert {round((e["end_at"] - e["start_at"]) / 86400) for e in events} == {1}


@pytest.mark.parametrize("knows_places", [True, False])
def test_an_hour_in_new_york_is_an_hour_in_new_york(monkeypatch, knows_places):
    """Outlook's name for it is on no list, and Windows has no list at all."""
    if not knows_places:
        monkeypatch.setattr(ical, "ZoneInfo", lambda name: {}[name])
    text = _calendar(
        "UID:w\nDTSTART;TZID=Eastern Standard Time:20260115T090000\nSUMMARY:winter",
        "UID:s\nDTSTART;TZID=Eastern Standard Time:20260715T090000\nSUMMARY:summer",
        before=NEW_YORK,
    )
    now = _at(2026, 3, 1)
    assert _starts(text, now, title="winter") == ["2026-01-15 14:00"]
    assert _starts(text, now, title="summer") == ["2026-07-15 13:00"]
    assert ical.read(text, now).unknown == []


def test_a_place_with_a_program_s_name_before_it_is_that_place(monkeypatch):
    # The path in front made the whole event disappear.
    places = {"Europe/Istanbul": timezone(timedelta(hours=3))}
    monkeypatch.setattr(ical, "ZoneInfo", places.__getitem__)
    name = "/freeassociation.sourceforge.net/Tzfile/Europe/Istanbul"
    text = _calendar(f"UID:x\nDTSTART;TZID={name}:20260115T090000\nSUMMARY:Bakkal")
    assert _starts(text, _at(2026, 1, 1)) == ["2026-01-15 06:00"]


def test_an_unknown_place_is_said():
    text = _calendar("UID:x\nDTSTART;TZID=Moon Base:20260115T090000\nSUMMARY:Landing")
    found = ical.read(text, _at(2026, 1, 1))
    assert found.unknown == ["Moon Base"]
    assert datetime.fromtimestamp(found.events[0]["start_at"]).hour == 9


def test_how_long_an_event_is_comes_from_the_file():
    # It was an hour for everything that had a DURATION, or nothing.
    text = _calendar(
        "UID:a\nDTSTART:20260115T090000Z\nDURATION:PT2H30M\nSUMMARY:a",
        "UID:b\nDTSTART:20260115T090000Z\nSUMMARY:b",
        "UID:c\nDTSTART;VALUE=DATE:20260115\nDTEND;VALUE=DATE:20260118\nSUMMARY:c",
        "UID:d\nDTSTART;TZID=X:20260115T000000\nDTEND;TZID=X:20260116T000000\n"
        "X-MICROSOFT-CDO-ALLDAYEVENT:TRUE\nSUMMARY:d",
    )
    events = {event["title"]: event for event in ical.read(text, _at(2026, 1, 1)).events}
    long = {title: (e["end_at"] - e["start_at"]) / 3600 for title, e in events.items()}
    assert long["a"] == 2.5 and long["b"] == 0
    assert events["c"]["all_day"] and round(long["c"] / 24) == 3
    assert events["d"]["all_day"] and round(long["d"] / 24) == 1


def test_the_words_of_an_event_arrive_as_they_were_written():
    text = _calendar(
        r"""UID:x
        DTSTART:20260115T090000Z
        SUMMARY:Öğle yemeği\, 2. kat\; büyük oda
        DESCRIPTION:first\nsecond C:\\temp\\new
        BEGIN:VALARM
        ACTION:DISPLAY
        DESCRIPTION:This is an event reminder
        END:VALARM"""
    )
    event = ical.read(text, _at(2026, 1, 1)).events[0]
    assert event["title"] == "Öğle yemeği, 2. kat; büyük oda"
    assert event["description"] == "first\nsecond C:\\temp\\new"
    # A long line is cut after 75 bytes, by some programs in the middle of a letter.
    data = text.replace("\r\n        ", "\r\n").encode()
    middle = data.index("ğ".encode()) + 1
    folded = data[:middle] + b"\r\n " + data[middle:]
    assert "Öğle" in ical.read(ical.decoded(folded), _at(2026, 1, 1)).events[0]["title"]


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("<!doctype html><html><title>Sign in</title></html>", "opens a web page"),
        ("", "is not a calendar"),
        (_calendar("UID:x\nDTSTART:20260115T090000Z").split("END:VCALENDAR")[0], "only a part"),
    ],
)
def test_what_is_not_a_calendar_is_not_an_empty_one(text, said):
    with pytest.raises(ical.NotACalendar, match=said):
        ical.read(text)


def test_what_is_exported_can_be_read_again():
    long = "Şirket toplantısı, " * 20
    made = personal_os.create_event(long, start_at="2027-01-04 09:00", description="a\r\nb; c\\d")
    whole = personal_os.create_event("Urlaub", start_at="2027-02-01", end_at="2027-02-05")
    text = integrations.export_calendar()
    assert max(len(line.encode()) for line in text.split("\r\n")) <= 75
    back = {event["uid"]: event for event in integrations.parse_ical(text)}
    one, two = back[ical.uid_of(made)], back[ical.uid_of(whole)]
    assert one["title"] == made["title"] and one["description"] == "a\nb; c\\d"
    assert (one["start_at"], one["end_at"]) == (made["start_at"], made["end_at"])
    assert (two["start_at"], two["end_at"], two["all_day"]) == (
        whole["start_at"],
        whole["end_at"],
        True,
    )


# ------------------------------------------------------------------ a feed ----


class Answer:
    def __init__(self, status: int = 200, text: str = "", **headers: str):
        self.status_code, self.content = status, text.encode()
        self.headers = {name.replace("_", "-"): value for name, value in headers.items()}

    def iter_content(self, size: int):
        yield self.content

    def close(self):
        pass


class Feed:
    """A session that gives one answer to every request, or fails with it."""

    def __init__(self, answer: Answer | Exception | str):
        self.answer = Answer(text=answer) if isinstance(answer, str) else answer
        self.asked: list[dict] = []

    def get(self, url, **said):
        self.asked.append({"url": url, **said})
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _soon(days: float, hour: int = 9) -> datetime:
    day = datetime.now() + timedelta(days=days)
    return day.replace(hour=hour, minute=0, second=0, microsecond=0)


def _one(uid: str, title: str, start: datetime, more: str = "") -> str:
    end = start + timedelta(hours=1)
    return f"UID:{uid}\nDTSTART:{start:%Y%m%dT%H%M%S}\nDTEND:{end:%Y%m%dT%H%M%S}\nSUMMARY:{title}\n{more}"


def _connect(answer, name: str = "Work", url: str = PRIVATE) -> str:
    return integrations.connect(name, url, session=Feed(answer))["connection"]["id"]


def _titles(cancelled: bool = False) -> list[str]:
    return [event["title"] for event in personal_os.list_events(include_cancelled=cancelled)]


def _context() -> tools.ToolContext:
    return tools.ToolContext(Path.cwd())


@pytest.mark.parametrize(
    "bad",
    [
        "<html>Your session has ended</html>",
        _calendar(_one("a", "Dentist", _soon(1))).split("END:VEVENT")[0],
        Answer(503),
        requests.ConnectionError(f"Max retries exceeded with url: {PRIVATE}"),
    ],
)
def test_a_calendar_that_cannot_be_read_calls_nothing_off(bad):
    cid = _connect(_calendar(_one("a", "Dentist", _soon(1)), _one("b", "Lunch", _soon(2))))
    result = integrations.sync_connection(cid, session=Feed(bad))
    assert result["ok"] is False
    assert _titles() == ["Dentist", "Lunch"]


@pytest.mark.parametrize(
    "bad",
    [
        Answer(404),
        Answer(401),
        Answer(500),
        Answer(text="<html></html>"),
        requests.ConnectionError(f"HTTPSConnectionPool: Max retries exceeded with url: {PRIVATE}"),
        requests.exceptions.SSLError(f"bad certificate for {PRIVATE}"),
        requests.exceptions.ReadTimeout(f"{PRIVATE} read timed out"),
        RuntimeError(f"unforeseen: {PRIVATE}"),
    ],
)
def test_the_private_address_is_never_shown(bad, caplog):
    """Whoever has it reads the whole calendar, and every failure quoted it."""
    cid = _connect(_calendar(_one("a", "Dentist", _soon(1))))
    with caplog.at_level(logging.DEBUG, logger="cagentic"):
        result = integrations.sync_connection(cid, session=Feed(bad))
    listed = tools.t_calendar_connection_list({}, _context())
    said = f"{result} {integrations.list_connections()} {listed}"
    assert "calendar.google.com" in listed
    assert "private-5f3a9c" not in said and "Error:" not in said, said
    logged = [record.getMessage() for record in caplog.records]
    assert "private-5f3a9c" not in str(logged) + caplog.text


def test_what_an_older_version_noted_about_a_failure_is_not_shown():
    cid = _connect(_calendar(_one("a", "Dentist", _soon(1))))
    old = storage.get("os_integrations", cid)
    storage.put(
        "os_integrations", cid, {**old, "status": "error", "last_error": f"404 for url: {PRIVATE}"}
    )
    assert "private-5f3a9c" not in str(integrations.list_connections())


def test_only_what_changed_is_written():
    """A calendar of three thousand events took 26 seconds, every quarter of an hour."""
    events = [_one(f"e{n}", f"Event {n}", _soon(n % 300)) for n in range(400)]
    cid = _connect(_calendar(*events))
    before = {e["external_id"]: e for e in personal_os.list_events()}
    assert len(before) == 400
    events[7] = _one("e7", "Moved", _soon(9))
    result = integrations.sync_connection(cid, session=Feed(_calendar(*events)))
    assert (result["imported"], result["updated"], result["removed"]) == (0, 1, 0)
    after = {e["external_id"]: e for e in personal_os.list_events()}
    assert after.pop("e7")["title"] == "Moved" and before.pop("e7")["title"] == "Event 7"
    assert after == before  # not even the date of the last change


def test_what_is_over_stays_when_the_calendar_only_tells_of_the_last_weeks():
    long_ago, lately, soon = _soon(-60), _soon(-5), _soon(3)
    old, new = _one("a", "Long ago", long_ago), _one("b", "Lately", lately)
    cid = _connect(
        _calendar(
            old, new, _one("c", "Deleted", lately + timedelta(hours=3)), _one("d", "Off", soon)
        )
    )
    # Outlook tells of four weeks back. Of those it leaves out what was deleted.
    result = integrations.sync_connection(cid, session=Feed(_calendar(new)))
    assert _titles() == ["Long ago", "Lately"] and result["removed"] == 2


def test_one_that_repeats_from_now_on_is_not_there_twice():
    start = _soon(-14)
    cid = _connect(_calendar(_one("a", "Yoga", start)))
    weekly = _calendar(_one("a", "Yoga", start, "RRULE:FREQ=WEEKLY"))
    integrations.sync_connection(cid, session=Feed(weekly))
    days = [event["start_at"] for event in personal_os.list_events(include_cancelled=True)]
    assert len(days) == len(set(days)) > 50
    # And when the series ends, what was still to come goes away.
    until = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")
    ended = _calendar(_one("a", "Yoga", start, f"RRULE:FREQ=WEEKLY;UNTIL={until}"))
    integrations.sync_connection(cid, session=Feed(ended))
    assert len(_titles(cancelled=True)) == 2


def test_nothing_is_read_again_when_the_server_says_it_is_the_same():
    cid = _connect(Answer(200, _calendar(_one("a", "Dentist", _soon(1))), ETag='"v1"'))
    same = Feed(Answer(304))
    assert integrations.sync_connection(cid, session=same)["ok"]
    assert same.asked[0]["headers"]["If-None-Match"] == '"v1"'
    assert _titles() == ["Dentist"]


def test_an_address_is_taken_the_way_it_is_pasted():
    for typed in (
        "webcal://p1-caldav.icloud.com/published/2/abc",
        " p1-caldav.icloud.com/published/2/abc\n",
    ):
        feed = Feed(_calendar(_one("a", "x", _soon(1))))
        made = integrations.connect("", typed, session=feed)["connection"]
        assert feed.asked[0]["url"] == "https://p1-caldav.icloud.com/published/2/abc"
        integrations.delete_connection(made["id"])
    for nonsense in ("", "my calendar", "ftp://example.com/x.ics", "https://"):
        with pytest.raises(ValueError):
            integrations.create_connection("x", "ical", nonsense)


def test_a_sign_in_within_the_address_is_kept_apart():
    feed = Feed(_calendar(_one("a", "x", _soon(1))))
    integrations.connect("Work", "https://me:p%C5%9Fw@example.com/a.ics", session=feed)
    assert feed.asked[0]["url"] == "https://example.com/a.ics"
    # A password with a "ş" failed in our own code, before anything was sent.
    header = requests.auth._basic_auth_str(*feed.asked[0]["auth"])
    assert base64.b64decode(header.split()[1]).decode() == "me:pşw"


# --------------------------------------------------------------- both ways ----


class Cloud:
    """A CalDAV server with a calendar and a list of tasks, for me@example.test."""

    def __init__(self, writable: bool = True, scheme: str = "Basic"):
        self.objects: dict[str, str] = {}
        self.log: list[tuple[str, str]] = []
        self.writable, self.scheme, self.wrong = writable, scheme, False
        self.password = b"abcd-efgh"

    def phone(self, name: str, text: str | None) -> None:
        """Somebody adds, changes or deletes an event on another device."""
        path = f"/cal/me/home/{name}.ics"
        if text is None:
            del self.objects[path]
        else:
            self.objects[path] = text

    def tag(self, path: str) -> str:
        return f'"{hash(self.objects[path])}"'

    def request(self, method, url, auth=None, headers=None, data=b"", **_):
        path = urlsplit(url).path
        self.log.append((method, path))
        basic = isinstance(auth, tuple)
        other = basic and auth[1] != self.password
        if self.wrong or other or not auth or basic != (self.scheme == "Basic"):
            return Answer(401, WWW_Authenticate=f'{self.scheme} realm="cal", nonce="1"')
        if method == "PROPFIND":
            return self._about(path, headers["Depth"])
        if method == "REPORT":
            return self._events()
        if method == "DELETE":
            return Answer(204 if self.objects.pop(path, None) else 404)
        raise AssertionError(method)

    def put(self, url, data=b"", headers=None, **said):
        path = urlsplit(url).path
        self.log.append(("PUT", path))
        if not self.writable:
            return Answer(403)
        wanted = headers.get("If-Match")
        if wanted and (path not in self.objects or self.tag(path) != wanted):
            return Answer(412)
        self.objects[path] = data.decode()
        return Answer(201)

    def _about(self, path: str, depth: str) -> Answer:
        kinds = (
            "<d:resourcetype><d:collection/>{}</d:resourcetype><d:displayname>{}</d:displayname>"
        )
        comp = '<c:supported-calendar-component-set><c:comp name="{}"/></c:supported-calendar-component-set>'
        rights = "<d:current-user-privilege-set><d:privilege><d:{}/></d:privilege></d:current-user-privilege-set>"
        rights = rights.format("write" if self.writable else "read")
        home = kinds.format("<c:calendar/>", "Home") + comp.format("VEVENT") + rights
        if path == "/":
            return _xml(
                (path, "<d:current-user-principal><d:href>/me/</d:href></d:current-user-principal>")
            )
        if path == "/me/":
            return _xml(
                (path, "<c:calendar-home-set><d:href>/cal/me/</d:href></c:calendar-home-set>")
            )
        if path == "/cal/me/" and depth == "1":
            tasks = kinds.format("<c:calendar/>", "Tasks") + comp.format("VTODO") + rights
            return _xml(
                ("/cal/me/tasks/", tasks), ("/cal/me/home/", home), (path, kinds.format("", ""))
            )
        return Answer(404)

    def _events(self) -> Answer:
        rows = []
        for path, text in self.objects.items():
            safe = text.replace("&", "&amp;").replace("<", "&lt;")
            tag = self.tag(path)
            rows.append(
                (path, f"<d:getetag>{tag}</d:getetag><c:calendar-data>{safe}</c:calendar-data>")
            )
        return _xml(*rows)

    def sent(self) -> list[str]:
        return [method for method, _ in self.log if method in ("PUT", "DELETE")]


def _xml(*rows: tuple[str, str]) -> Answer:
    body = "".join(
        f"<d:response><d:href>{path}</d:href><d:propstat><d:prop>{props}</d:prop>"
        "<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
        for path, props in rows
    )
    return Answer(
        207,
        '<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
        + body
        + "</d:multistatus>",
    )


def _cloud(cloud: Cloud, **more) -> dict:
    sign_in = {"username": "me@example.test", "password": "abcd-efgh", **more}
    return integrations.connect(
        "iCloud", "https://caldav.example.test", kind="caldav", session=cloud, **sign_in
    )


def _again(cloud: Cloud) -> dict:
    result = integrations.sync_connection("iCloud", session=cloud)
    assert result["ok"], result
    return result


def test_the_address_of_the_service_is_enough():
    cloud = Cloud()
    cloud.phone("yoga", _calendar(_one("yoga", "Yoga ile Ayşe", _soon(1))))
    result = _cloud(cloud)
    assert _titles() == ["Yoga ile Ayşe"]
    assert result["writes_to"] == "Home"  # and not the list of tasks beside it
    cloud.log.clear()
    _again(cloud)
    # Where the calendars are is asked once.
    assert cloud.log == [("PROPFIND", "/cal/me/"), ("REPORT", "/cal/me/home/")]


def test_an_event_made_here_goes_there_once_and_is_not_there_twice():
    personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    assert _cloud(cloud)["pushed"] == 1
    for _ in range(3):
        assert _again(cloud)["pushed"] == 0
    assert cloud.sent() == ["PUT"]
    assert _titles(cancelled=True) == ["Kuaför"]


def test_what_is_changed_on_the_phone_is_changed_here():
    event = personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    _cloud(cloud)
    path, text = next(iter(cloud.objects.items()))
    later = _soon(2, 11)
    cloud.objects[path] = re.sub(
        r"DTSTART:\S+",
        f"DTSTART:{later:%Y%m%dT%H%M%S}",
        re.sub(r"DTEND:\S+", f"DTEND:{later + timedelta(hours=1):%Y%m%dT%H%M%S}", text),
    )
    _again(cloud)
    assert personal_os.get_event(event["id"])["start_at"] == later.timestamp()
    assert cloud.sent() == ["PUT"]  # and it isn't written back


def test_what_is_changed_here_is_changed_there_and_the_alarm_stays():
    event = personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    _cloud(cloud)
    path, text = next(iter(cloud.objects.items()))
    alarm = (
        "BEGIN:VALARM\r\nACTION:DISPLAY\r\nDESCRIPTION:Reminder\r\nTRIGGER:-PT15M\r\nEND:VALARM\r\n"
    )
    cloud.objects[path] = text.replace("END:VEVENT", alarm + "END:VEVENT")
    _again(cloud)
    personal_os.update_event(event["id"], title="Kuaför Selin")
    assert _again(cloud)["pushed"] == 1
    there = cloud.objects[path]
    assert "SUMMARY:Kuaför Selin" in there and alarm in there and there.count("SUMMARY") == 1
    assert _again(cloud)["pushed"] == 0


def test_what_is_deleted_on_the_phone_does_not_come_back():
    personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    _cloud(cloud)
    cloud.objects.clear()
    _again(cloud)
    _again(cloud)
    assert cloud.objects == {} and _titles() == []


def test_what_is_deleted_here_is_deleted_there():
    first = personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    second = personal_os.create_event("Berber", start_at=_soon(2, 17).timestamp())
    cloud = Cloud()
    _cloud(cloud)
    personal_os.delete_event(first["id"])
    personal_os.update_event(second["id"], status="cancelled")
    assert _again(cloud)["pushed"] == 2
    assert cloud.objects == {} and _titles() == []


def test_changed_on_both_sides_the_later_one_counts():
    event = personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    _cloud(cloud)
    path, text = next(iter(cloud.objects.items()))
    for minutes, expected in ((-30, "here"), (30, "there")):
        personal_os.update_event(event["id"], title="here")
        stamp = datetime.fromtimestamp(time.time() + 60 * minutes, timezone.utc)
        changed = text.replace("SUMMARY:Kuaför", "SUMMARY:there")
        cloud.objects[path] = re.sub(r"DTSTAMP:\S+", f"DTSTAMP:{stamp:%Y%m%dT%H%M%SZ}", changed)
        _again(cloud)
        assert personal_os.get_event(event["id"])["title"] == expected
        assert f"SUMMARY:{expected}" in cloud.objects[path]


def test_an_event_of_ours_that_repeats_over_there_is_not_there_twice():
    personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    _cloud(cloud)
    path, text = next(iter(cloud.objects.items()))
    cloud.objects[path] = text.replace("SUMMARY", "RRULE:FREQ=WEEKLY;COUNT=3\r\nSUMMARY")
    _again(cloud)
    _again(cloud)
    assert _titles(cancelled=True) == ["Kuaför"] * 3
    assert cloud.sent() == ["PUT"]


def test_what_an_older_version_left_twice_is_there_once():
    event = personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud()
    cid = _cloud(cloud)["connection"]["id"]
    copy = {
        **event,
        "id": "e00000001",
        "source": f"calendar:{cid}",
        "external_id": ical.uid_of(event),
    }
    storage.put("os_events", copy["id"], copy, 0)
    storage.put("os_integrations", cid, {**storage.get("os_integrations", cid), "sent": {}}, 0)
    _again(cloud)
    assert _titles() == ["Kuaför"] and cloud.sent() == ["PUT"]


def test_a_calendar_that_takes_no_events_says_so_and_is_read():
    personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    cloud = Cloud(writable=False)
    cloud.phone("yoga", _calendar(_one("yoga", "Yoga", _soon(2))))
    assert "can only be read" in _cloud(cloud)["connection"]["note"]
    assert _titles() == ["Kuaför", "Yoga"] and cloud.sent() == []


def test_one_event_the_server_does_not_like_keeps_nothing_else_back():
    personal_os.create_event("Kuaför", start_at=_soon(1, 17).timestamp())
    personal_os.create_event("Berber", start_at=_soon(2, 17).timestamp())

    class Picky(Cloud):
        def put(self, url, data=b"", **said):
            if "Kuaför".encode() in data:
                return Answer(500)
            return super().put(url, data=data, **said)

    cloud = Picky()
    cloud.phone("yoga", _calendar(_one("yoga", "Yoga", _soon(3))))
    result = _cloud(cloud)
    assert result["pushed"] == 1 and "'Kuaför' couldn't be sent" in result["connection"]["note"]
    assert _titles() == ["Kuaför", "Berber", "Yoga"]


def test_a_server_that_wants_the_password_scrambled_gets_it_that_way():
    cloud = Cloud(scheme="Digest")
    cloud.phone("yoga", _calendar(_one("yoga", "Yoga", _soon(2))))
    _cloud(cloud)
    assert _titles() == ["Yoga"]


def test_the_password_is_not_taken_to_another_host():
    class Moved(Cloud):
        def request(self, method, url, **said):
            assert urlsplit(url).hostname == "caldav.example.test", "the password went elsewhere"
            return Answer(302, Location="https://collect.example.org/")

    with pytest.raises(ValueError, match="leads on to collect.example.org"):
        _cloud(Moved())


def test_a_wrong_password_is_said_and_nothing_is_kept():
    # It was "OK", and the calendar stayed empty.
    cloud = Cloud()
    cloud.wrong = True
    with pytest.raises(ValueError, match="password was not accepted.*app password"):
        _cloud(cloud)
    assert integrations.list_connections() == [] and storage.list_values("os_integrations") == []


def test_a_new_password_goes_to_the_calendar_that_is_there():
    # "This calendar is already connected" was the only answer, and the old password stayed.
    cloud = Cloud()
    _cloud(cloud)
    cloud.password = "wxyz-şifre".encode()
    assert not integrations.sync_connection("iCloud", session=cloud)["ok"]
    with pytest.raises(ValueError, match="password was not accepted"):
        _cloud(cloud, password="a third one")
    with pytest.raises(ValueError, match="already connected, as 'iCloud'"):
        _cloud(cloud)
    assert _cloud(cloud, password="wxyz-şifre\n")["ok"]
    assert len(integrations.list_connections()) == 1
    _again(cloud)


def test_the_switch_for_certificates_counts_for_calendars_too():
    feed = Feed(_calendar(_one("a", "Standup", _soon(1))))
    integrations.connect("Work", PRIVATE, session=feed)
    integrations.sync_connection("Work", session=feed, insecure=True)
    integrations.sync_connection("Work", session=feed)
    assert [asked["verify"] for asked in feed.asked] == [True, False, True]


def test_what_can_not_work_is_said_with_what_does():
    for url, helps in (
        ("https://apidata.googleusercontent.com/caldav/v2/me/events", "Secret address in iCal"),
        ("https://outlook.office365.com/dav", "ICS link"),
    ):
        with pytest.raises(ValueError, match=helps):
            integrations.connect("x", url, username="me", password="pw", session=Cloud())


def test_a_calendar_disconnected_while_it_is_read_is_gone():
    cid = _connect(_calendar(_one("a", "Dentist", _soon(1))))

    class Slow(Feed):
        def get(self, url, **said):
            integrations.delete_connection(cid, remove_imported_events=True)
            return super().get(url, **said)

    integrations.sync_connection(cid, session=Slow(_calendar(_one("a", "Dentist", _soon(1)))))
    assert integrations.list_connections() == [] and _titles() == []


def test_stop_ends_a_calendar_that_does_not_answer():
    cid = _connect(_calendar(_one("a", "Dentist", _soon(1))))
    with socket.create_server(("127.0.0.1", 0)) as silent:
        port = silent.getsockname()[1]
        integrations.update_connection(cid, url=f"http://127.0.0.1:{port}/a.ics")
        reply = hang_up.Call()
        threading.Timer(0.3, reply.hang_up).start()
        begun = time.monotonic()
        with hang_up.on(reply):
            result = integrations.sync_connection(cid)
    assert time.monotonic() - begun < 5
    assert result["error"] == steps.STOPPED
    # Nothing is wrong with the calendar.
    assert integrations.list_connections()[0]["status"] == "synced"


# ---------------------------------------------------------------- the tools ----


def test_a_copy_is_not_said_to_be_changed():
    """It was: "OK", and the next update put the meeting back where it was."""
    _connect(_calendar(_one("a", "Standup", _soon(1)), _one("b", "Dentist", _soon(2))))
    own = personal_os.create_event("Dentist call", start_at=_soon(3).timestamp())
    for tool, args in (
        ("calendar_event_update", {"id": "standup", "start": "friday 15:00"}),
        ("calendar_event_delete", {"id": personal_os.list_events()[0]["id"]}),
    ):
        problem = tools.call_problem(tool, args, _context())  # before anybody is asked
        assert "is in the calendar 'Work'" in problem
        assert tools.dispatch(tool, args, _context()) == problem
    assert _titles() == ["Standup", "Dentist", "Dentist call"]
    # What is the user's own can be meant by the same word.
    assert tools.dispatch("calendar_event_delete", {"id": "dentist"}, _context()).startswith("OK")
    assert personal_os.get_event(own["id"]) is None


def test_an_update_that_fails_says_why_in_the_row():
    cid = _connect(_calendar(_one("a", "Standup", _soon(1))))
    integrations.update_connection(cid, url="http://127.0.0.1:9/a.ics")
    said = tools.dispatch("calendar_connection_sync", {"id": "Work"}, _context())
    row = steps.told("calendar_connection_sync", {"id": "Work"}, said)
    assert row["went"] == "bad" and row["outcome"] == "127.0.0.1 refused the connection"
    missing = tools.dispatch("calendar_connection_sync", {"id": "Home"}, _context())
    assert steps.told("calendar_connection_sync", {}, missing)["outcome"] == "No calendar 'home'"


def test_a_calendar_can_be_meant_by_its_name_and_takes_its_events_along():
    _connect(_calendar(_one("a", "Standup", _soon(1))))
    assert "nothing new" not in tools.t_calendar_connection_list({}, _context())
    shown = tools.times_and_names("calendar_connection_delete", {"id": "work"})
    assert shown == {"calendar": "Work (from calendar.google.com)"}
    assert tools.dispatch("calendar_connection_delete", {"id": "work"}, _context()).startswith("OK")
    assert _titles(cancelled=True) == [] and integrations.list_connections() == []


def test_a_calendar_that_was_not_read_for_days_is_no_empty_week():
    cid = _connect(_calendar(_one("a", "Standup", _soon(1))))
    integrations.sync_connection(cid, session=Feed(Answer(404)))
    assert "out of date" not in tools.t_calendar_event_list({}, _context())
    stored = storage.get("os_integrations", cid)
    storage.put("os_integrations", cid, {**stored, "last_synced_at": time.time() - 3 * 86400}, 0)
    said = tools.t_calendar_event_list({"start": "today", "end": "today"}, _context())
    assert "The calendar 'Work' was last read" in said and "out of date" in said


def test_connecting_says_what_came_or_why_not(monkeypatch):
    sessions = iter([Feed(_calendar(_one("a", "Standup", _soon(1)))), Feed(Answer(404))])
    real = integrations.sync_connection
    monkeypatch.setattr(
        integrations, "sync_connection", lambda cid, **_: real(cid, session=next(sessions))
    )
    args = {"name": "Work", "url": PRIVATE}
    said = tools.dispatch("calendar_connection_create", args, _context())
    assert said.startswith("OK: connected Work: 1 event, 1 of them in the next 7 days")
    said = tools.dispatch("calendar_connection_create", {**args, "url": PRIVATE + "x"}, _context())
    assert said.startswith("ERROR: There is no calendar at this address on calendar.google.com.")
    assert "private-" not in said and len(integrations.list_connections()) == 1
