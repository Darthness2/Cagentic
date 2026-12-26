"""A connected mailbox: signing in to the right server and saying what is wrong, and an inbox that
stays in step with the mail. `MailServer` is an IMAP server as far as Cagentic can tell."""

from __future__ import annotations

import imaplib
import json
import logging
import shutil
import ssl
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from imap_stand_in import Mail, MailServer, mail

from cagentic import hang_up, imap, inbox, integrations, proactive, steps, storage, tools

ME = "me@example.test"


@pytest.fixture(autouse=True)
def own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    storage._MIGRATED.clear()


@pytest.fixture
def server():
    with MailServer() as one:
        yield one


@pytest.fixture
def far_away(monkeypatch):
    """The stand-in runs on this computer, where nobody is in between. Treat it as one elsewhere."""
    monkeypatch.setattr(imap.Server, "here", property(lambda self: False))


def _connect(server: MailServer, password: str = "app-password", who: str = ME, **more) -> dict:
    return inbox.connect(who, password, host="127.0.0.1", port=server.port, **more)


def _items() -> dict[str, dict]:
    return {item["title"]: item for item in inbox.list_items(include_archived=True)}


# --------------------------------------------------- who hears the password ----


def test_a_server_has_to_prove_who_it_is_before_it_hears_the_password(monkeypatch):
    # Python's mail client takes any certificate, unless it is told which ones count.
    asked = []

    def connect(host, port, *, ssl_context, timeout):
        asked.append((host, ssl_context.verify_mode, ssl_context.check_hostname))
        raise ConnectionRefusedError

    monkeypatch.setattr(imaplib, "IMAP4_SSL", connect)
    with pytest.raises(integrations.Problem):
        inbox.connect("me@gmail.com", "abcd efgh ijkl mnop")
    assert asked == [("imap.gmail.com", ssl.CERT_REQUIRED, True)]
    with pytest.raises(integrations.Problem):  # `/set insecure_ssl true`
        inbox.connect("me@gmail.com", "abcd efgh ijkl mnop", insecure=True)
    assert asked[1] == ("imap.gmail.com", ssl.CERT_NONE, False)


def test_a_server_with_a_certificate_of_its_own_hears_nothing(tmp_path, far_away):
    if not (openssl := shutil.which("openssl")):
        pytest.skip("no openssl to make a certificate with")
    key, own = str(tmp_path / "key.pem"), str(tmp_path / "own.pem")
    made = f"req -x509 -newkey rsa:2048 -nodes -keyout {key} -out {own} -days 2 -subj /CN=localhost"
    if subprocess.run([openssl, *made.split()], capture_output=True).returncode:
        pytest.skip("this openssl makes none")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(own, key)
    with MailServer(tls=context) as server:
        with pytest.raises(integrations.Problem, match="certificate of 127.0.0.1 was not accepted"):
            _connect(server)
        assert server.sign_ins == 0 and server.heard == []
        assert _connect(server, insecure=True)["ok"]


def test_a_password_is_never_sent_in_the_open(server, far_away):
    with pytest.raises(integrations.Problem, match="no secure connection, so your password wasn't"):
        _connect(server)
    assert server.sign_ins == 0


def test_a_program_on_this_computer_needs_no_certificate(server):
    # Proton's Bridge signs for itself, and DavMail offers no encryption at all.
    assert _connect(server)["ok"]


# -------------------------------------------------------- what is typed in ----


@pytest.mark.parametrize(
    "address, host, found",
    [
        ("me@gmail.com", "", "imap.gmail.com"),
        ("me@icloud.com", "", "imap.mail.me.com"),
        ("me@yahoo.co.uk", "", "imap.mail.yahoo.com"),
        ("me@gmx.de", "", "imap.gmx.net"),
        ("me@gmx.com", "", "imap.gmx.com"),
        ("me@web.de", "", "imap.web.de"),
        ("me@t-online.de", "", "secureimap.t-online.de"),
        ("me@my-firm.test", "imap.gmail.com", "imap.gmail.com"),
        ("me@gmail.com", "gmail.com", "imap.gmail.com"),  # what a model writes
        ("me@gmail.com", "smtp.gmail.com", "imap.gmail.com"),
        ("me@example.test", "imaps://Mail.Example.test:994/", "mail.example.test"),
        ("me@example.test", "", "imap.example.test"),
    ],
)
def test_the_server_is_found_by_the_address(address, host, found):
    assert imap.servers(address, host)[0].host == found


def test_the_port_can_stand_behind_the_server():
    assert imap.servers(ME, "mail.example.test:994")[0].port == 994
    assert imap.servers("me@proton.me")[0][:2] == ("127.0.0.1", 1143)


def test_the_usual_names_of_a_server_are_tried(monkeypatch):
    tried = []

    def connected(server, check):
        tried.append(server.host)
        if server.host != "mail.example.test":
            raise OSError
        return "a client"

    monkeypatch.setattr(imap, "_connected", connected)
    client, server = imap._open(imap.servers(ME), True)
    assert (client, server.host) == ("a client", "mail.example.test")
    assert tried == ["imap.example.test", "mail.example.test"]


def test_passwords_can_have_any_letters(server):
    # The error named the letter that couldn't be sent, which was a letter of the password.
    server.people = {"turk@example.test": "şifreğ1", "de@example.test": 'pa"ss\\w ord'}
    assert _connect(server, "şifreğ1", "turk@example.test")["ok"]
    assert _connect(server, 'pa"ss\\w ord\n', "de@example.test")["ok"]


def test_an_app_password_works_the_way_google_shows_it(server):
    # Copied from there it has spaces in it that aren't the ones of the keyboard.
    server.people[ME] = "abcdefghijklmnop"
    assert _connect(server, "abcd\xa0efgh\xa0ijkl\xa0mnop")["ok"]
    server.people[ME] = "love hate blue Fish"
    assert _connect(server, "love hate blue Fish")["again"]


def test_a_folder_can_have_any_name(server):
    server.folders |= {"Sent Mail": [mail(1)], "B&APw-ro/&- more": [mail(2)]}
    assert _connect(server, folder="Sent Mail")["imported"] == 1
    assert _connect(server, folder="Büro/& more")["imported"] == 1
    with pytest.raises(integrations.Problem) as told:
        _connect(server, folder="Gesendet")
    assert str(told.value) == (
        "There is no folder 'Gesendet' in this mailbox. It has 'INBOX', 'Sent Mail', 'Büro/& more'."
    )


def test_the_name_of_a_folder_is_no_command(server):
    with pytest.raises(integrations.Problem, match="There is no folder"):
        _connect(server, folder='INBOX"\r\nA9 LOGOUT\r\nA10 SELECT "INBOX')
    assert [line.split()[0] for line in server.heard].count("LOGOUT") == 1  # our own, at the end


def test_apple_wants_the_name_before_the_at(server, monkeypatch):
    monkeypatch.setattr(imap, "servers", lambda *_: [_Me("127.0.0.1", server.port)])
    server.people = {"me": "abcd-efgh-ijkl-mnop"}
    assert inbox.connect("me@icloud.com", "abcd-efgh-ijkl-mnop")["ok"]
    assert inbox._connections()[0]["username"] == "me"
    server.people = {"me@icloud.com": "abcd-efgh-ijkl-mnop"}
    assert inbox.connect("me@icloud.com", "abcd-efgh-ijkl-mnop")["again"]
    assert inbox._connections()[0]["username"] == "me@icloud.com"


class _Me(imap.Server):
    class _Host(str):
        def endswith(self, *_):
            return True

    def __new__(cls, host, port):
        return super().__new__(cls, cls._Host(host), port)


# ------------------------------------------------------------ what is wrong ----


def test_a_mailbox_that_cannot_be_read_is_not_kept(server):
    with pytest.raises(integrations.Problem) as told:
        _connect(server, "wrong")
    assert str(told.value) == (
        "The user name or the password was not accepted by 127.0.0.1. Many providers want a "
        "password here that is only for mail programs, an app password. You get one on their "
        "website."
    )
    assert inbox.list_email_connections() == []


def test_the_words_of_the_server_are_passed_on_when_they_say_more(server):
    server.refusal = "NO [ALERT] Too many simultaneous connections. (Failure)"
    with pytest.raises(integrations.Problem, match='says: "Too many simultaneous connections."$'):
        _connect(server, "wrong")
    server.refusal = "BAD Error in LOGIN me@example.test wrong"  # some repeat what they were sent
    with pytest.raises(integrations.Problem) as told:
        _connect(server, "wrong")
    assert "says" not in str(told.value)


@pytest.mark.parametrize(
    "address, words",
    [
        ("me@gmail.com", "Google didn't accept the password. It wants an app password here"),
        ("me@icloud.com", "Apple didn't accept the password. It wants an app-specific password"),
        ("me@gmx.de", "GMX didn't accept the password. It lets mail programs in only after"),
        ("me@t-online.de", "T-Online didn't accept the password. It wants its separate password"),
    ],
)
def test_what_the_provider_wants_is_said(address, words):
    refused = imap.Refused(imap.servers(address)[0], "Application-specific password required: x")
    assert inbox._why(refused, "", address).startswith(words)
    assert "says" not in inbox._why(refused, "", address)


def test_mail_that_no_program_can_read_is_said_before_anybody_is_asked():
    # Outlook.com takes no passwords since September 2024.
    ctx = tools.ToolContext(Path.cwd())
    for address in ("me@hotmail.com", "me@outlook.de", "me@live.com"):
        problem = tools.call_problem("email_connection_create", {"username": address}, ctx)
        assert problem.startswith("ERROR: Microsoft lets no other program read mail")
    missing = tools.call_problem("email_connection_create", {"username": "me@gmail.com"}, ctx)
    assert missing.startswith("ERROR: The password of the mailbox is needed. Google wants an app")
    fine = {"username": "me@gmail.com", "password": "x"}
    assert tools.call_problem("email_connection_create", fine, ctx) == ""


@pytest.mark.parametrize(
    "error, words",
    [
        (ConnectionRefusedError(), "mail.example.test refused the connection."),
        (TimeoutError(), "mail.example.test doesn't answer."),
        (imaplib.IMAP4.abort("unexpected response: b'220 smtp'"), "What answers at mail.exam"),
        (imaplib.IMAP4.abort("socket error: EOF"), "The connection to mail.example.test broke off"),
        (imap.NoServer(), "The mail server for example.test wasn't found."),
        (KeyError("app-password"), "Something went wrong in Cagentic while reading the mail (KeyE"),
    ],
)
def test_no_error_of_python_reaches_the_person(error, words, caplog):
    with caplog.at_level(logging.WARNING):
        said = inbox._why(error, "mail.example.test", ME)
    assert said.startswith(words)
    assert "app-password" not in said + caplog.text


def test_no_password_is_sent_after_a_stop(server):
    server.late = 0.4  # twice: a secure connection is tried first
    call = hang_up.Call()
    threading.Timer(0.1, call.hang_up).start()
    with hang_up.on(call), pytest.raises(integrations.Problem):
        _connect(server)
    time.sleep(1.2)
    assert server.sign_ins == 0 and not any("app-password" in line for line in server.heard)


def test_stop_ends_the_wait_for_a_server_that_says_nothing(server):
    # It was waited for until the server had been silent for fifteen seconds.
    server.silent = True
    call = hang_up.Call()
    threading.Timer(0.3, call.hang_up).start()
    began = time.monotonic()
    with hang_up.on(call), pytest.raises(integrations.Problem) as told:
        _connect(server)
    assert time.monotonic() - began < 3
    assert str(told.value) == steps.STOPPED


# ------------------------------------------------------- in step with the mail ----


def test_mail_that_was_read_on_the_phone_is_read_here(server):
    server.folders["INBOX"] = box = [mail(1, "One"), mail(2, "Two")]
    cid = _connect(server)["connection"]["id"]
    assert inbox.unread_count() == 2
    box[0].seen = True
    assert inbox.sync_email_connection(cid)["connection"]["unread"] == 1
    assert {title: item["status"] for title, item in _items().items()} == {
        "One": "read",
        "Two": "new",
    }
    box[0].seen = False  # marked as unread again, to come back to it
    inbox.sync_email_connection(cid)
    assert _items()["One"]["status"] == "new"


def test_what_was_noted_on_a_mail_stays(server):
    # Every look put the priority back to none and the tags to "email".
    server.folders["INBOX"] = [mail(1, "One"), mail(2, "Two")]
    cid = _connect(server)["connection"]["id"]
    inbox.update_item(_items()["One"]["id"], priority=3, tags=["taxes"])
    inbox.update_item(_items()["Two"]["id"], status="done")
    again = inbox.sync_email_connection(cid)
    assert (again["imported"], again["updated"]) == (0, 2)
    assert (_items()["One"]["priority"], _items()["One"]["tags"]) == (3, ["taxes"])
    assert _items()["Two"]["status"] == "done"


def test_a_mail_behind_the_newest_ones_is_not_taken_for_read(server, monkeypatch):
    monkeypatch.setattr(inbox, "_NEWEST", 2)
    server.folders["INBOX"] = box = [mail(1), mail(2)]
    made = _connect(server)
    box += [mail(3), mail(4)]
    result = inbox.sync_email_connection(made["connection"]["id"])
    assert result["connection"]["detail"].startswith("4 unread, checked today at ")
    assert [item["status"] for item in _items().values()] == ["new"] * 4
    server.validity = (
        8  # the mailbox was moved and its numbers begin anew: nothing is known by them
    )
    box[0].uid = 9
    inbox.sync_email_connection(made["connection"]["id"])
    assert inbox.unread_count() == 4


def test_mail_from_an_older_version_is_known_again(server):
    server.folders["INBOX"] = [mail(1, "One")]
    cid = _connect(server)["connection"]["id"]
    old = {key: value for key, value in _items()["One"].items() if key not in ("uid", "counted")}
    gone = old | {"id": "xold", "external_id": "<read-long-ago@example.test>", "title": "Old"}
    storage.put(inbox.ITEM_NS, old["id"], old, time.time())
    storage.put(inbox.ITEM_NS, "xold", gone, time.time())
    assert inbox.sync_email_connection(cid)["imported"] == 0
    assert {title: item["status"] for title, item in _items().items()} == {
        "One": "new",
        "Old": "read",
    }


def test_mail_read_long_ago_leaves_the_list(server):
    server.folders["INBOX"] = box = [mail(1, "Old"), mail(2, "Kept"), mail(3, "Waits")]
    for one in box:
        one.came = "03-Jan-2026 10:00:00 +0000"
    cid = _connect(server)["connection"]["id"]
    inbox.update_item(_items()["Kept"]["id"], priority=2)
    box[0].seen = box[1].seen = True
    inbox.sync_email_connection(cid)
    assert set(_items()) == {"Kept", "Waits"}


def test_odd_mail_does_not_keep_out_the_rest(server):
    server.folders["INBOX"] = [
        mail(1, "An ordinary one"),
        Mail(2, "Subject: Toplantı yarın\nFrom: Ayşe <a@x.test>"),
        Mail(3, "Subject: Büro\nFrom: Jörg <a@x.test>".encode("latin-1")),
        Mail(4, "Subject: Şirket\nFrom: Işık <a@x.test>".encode("cp1254")),
        Mail(5, b"Subject: =?utf-8?q?Two_?=\n =?utf-8?q?lines?=\nFrom: undisclosed-recipients:;"),
        Mail(6, b"X-Nothing: 1"),
        Mail(7, b"Subject: \x1b]0;red\x07 \xe2\x80\xaeflip\nFrom: @@ <<\nMessage-ID: ["),
    ]
    assert _connect(server)["imported"] == 7
    assert {(item["title"], item["sender"]) for item in _items().values()} == {
        ("An ordinary one", "Ada <ada@example.test>"),
        ("Toplantı yarın", "Ayşe <a@x.test>"),
        ("Büro", "Jörg <a@x.test>"),
        ("Şirket", "Işık <a@x.test>"),
        ("Two lines", "undisclosed-recipients:;"),
        ("(no subject)", "Unknown sender"),
        ("]0;red flip", _items()["]0;red flip"]["sender"]),
    }
    assert inbox.sync_email_connection(inbox._connections()[0]["id"])["imported"] == 0


@pytest.mark.parametrize("uid_last", [False, True])
def test_it_says_when_a_mail_arrived_not_when_it_claims_to_be_from(server, uid_last):
    server.uid_last = uid_last
    head = "Subject: Buy\nFrom: a@x.test\nDate: Tue, 19 Jan 2038 03:14:07 +0000"
    server.folders["INBOX"] = [Mail(5, head, came="24-Dec-2026 10:00:00 +0300")]
    _connect(server)
    came = datetime.fromtimestamp(_items()["Buy"]["received_at"], timezone.utc)
    assert came.strftime("%Y-%m-%d %H:%M") == "2026-12-24 07:00"


def test_a_date_without_a_zone_is_in_utc():
    head = imap._parsed(b"Date: Tue, 14 Jul 2026 10:00:00 -0000\r\n\r\n")
    said = datetime.fromtimestamp(imap._came(b"", head), timezone.utc)
    assert said.strftime("%Y-%m-%d %H:%M") == "2026-07-14 10:00"


def test_a_large_inbox_is_read_in_a_moment(server):
    # 50 mails beside 3000 items took three seconds, each of them looked for in all the others.
    server.folders["INBOX"] = [mail(uid) for uid in range(1, 51)]
    items = [inbox.InboxItem(id=f"x{n:08}", title=f"T{n}", status="read") for n in range(3000)]
    storage.edit_all(
        inbox.ITEM_NS,
        lambda _: ([(item.id, json.dumps(item.to_dict()), 1.0) for item in items], []),
    )
    began = time.monotonic()
    assert _connect(server)["imported"] == 50
    assert time.monotonic() - began < 1.5


# --------------------------------------------- a password that has changed ----


def test_a_new_password_goes_to_the_mailbox_that_is_there(server):
    server.folders["INBOX"] = [mail(1, "One")]
    cid = _connect(server, name="Work mail")["connection"]["id"]
    server.people[ME] = "new-one"
    result = inbox.sync_email_connection(cid)
    assert result["error"].endswith("type the new one in Settings > Tools.")
    again = _connect(server, "new-one")
    assert again["again"] and again["connection"]["name"] == "Work mail"
    assert [item["id"] for item in inbox.list_email_connections()] == [cid]
    assert inbox.sync_email_connection(cid)["ok"]


def test_a_refused_password_is_not_tried_every_quarter_of_an_hour(server):
    # Ninety-six wrong sign-ins a day, and some providers lock the account after a few.
    cid = _connect(server)["connection"]["id"]
    server.people[ME] = "new-one"
    inbox.sync_email_connection(cid)
    now = time.time()
    assert inbox.due_email_connections(now + 3600) == []
    assert len(inbox.due_email_connections(now + 7 * 3600)) == 1
    server.people[ME] = "app-password"
    inbox.sync_email_connection(cid)
    assert len(inbox.due_email_connections(now + 3600)) == 1


def test_a_clock_that_was_wrong_does_not_end_the_looking(server):
    cid = _connect(server)["connection"]["id"]
    storage.amend(inbox.CONNECTION_NS, cid, {"last_attempt_at": time.time() + 9e6})
    assert len(inbox.due_email_connections()) == 1


def test_the_monitor_looks_and_heeds_the_switch_for_certificates(monkeypatch):
    asked = []
    monkeypatch.setattr(inbox, "sync_due_email", lambda **kw: asked.append(kw) or [])
    monkeypatch.setattr(integrations, "sync_due", lambda **kw: asked.append(kw) or [])
    proactive.ProactiveMonitor({"insecure_ssl": True}).sync()
    proactive.ProactiveMonitor({}).sync()
    assert asked == [{"insecure": True}] * 2 + [{"insecure": False}] * 2


# --------------------------------------------------------- through the tools ----


def _call(name: str, **args) -> str:
    return tools.dispatch(name, args, tools.ToolContext(Path.cwd()))


def test_connecting_says_what_came_and_what_is_not_read(server):
    server.folders["INBOX"] = [mail(uid) for uid in range(1, 53)]
    said = _call(
        "email_connection_create",
        username=ME,
        password="app-password",
        host=f"127.0.0.1:{server.port}",
    )
    assert said.splitlines() == [
        f"OK: connected {ME}: 52 unread",
        "The newest 50 are in the inbox.",
        "It is read again every 15 minutes.",
        "Who wrote, when and about what is read, never the text of a mail.",
    ]
    assert "app-password" not in json.dumps(inbox.list_email_connections())
    server.folders["INBOX"].append(mail(60, "Fresh"))
    assert _call("email_connection_sync", id="example") == f"OK: {ME}: 1 new, 53 unread"
    listed = _call("email_connection_list")
    assert f"{ME}  (127.0.0.1:{server.port}: 53 unread, checked today at " in listed


def test_a_mistake_is_told_and_nothing_is_connected(server):
    said = _call(
        "email_connection_create",
        username=ME,
        password="wrong",
        host="127.0.0.1",
        port=str(server.port),
    )
    assert said.startswith("ERROR: The user name or the password was not accepted by 127.0.0.1.")
    assert said.endswith("on their website. Nothing was connected.")
    row = steps.told("email_connection_create", {"username": ME}, said)
    assert row["outcome"].startswith("The user name or the password was not accepted by 127")
    assert "an app password" in row["body"]["text"], "what to do about it opens under the step"
    assert _call("email_connection_list").startswith("(no mailboxes are connected)\n[")


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("email_connection_create", {}),
        ("email_connection_create", {"username": "me@gmail.com"}),
        ("calendar_connection_create", {"name": "Work"}),
        ("email_connection_list", {}),
        ("calendar_connection_list", {}),
        ("inbox_list", {}),
        ("calendar_event_list", {}),
    ],
)
def test_the_model_sends_people_to_the_settings_with_a_password(name, args):
    """Asked to connect a mailbox, it asked for the password in the chat, where it stays, and where
    a model in the cloud reads it."""
    ctx = tools.ToolContext(Path.cwd())
    said = tools.call_problem(name, args, ctx) or _call(name, **args)
    assert "Settings > Tools, 'Add a" in said and "don't ask for a password" in said
    row = steps.told(name, args, said)
    assert "Tell them so" not in str(row), "that is said to the model, not to the person"


def test_a_mailbox_that_can_not_be_connected_is_not_sent_to_the_settings():
    ctx = tools.ToolContext(Path.cwd())
    said = tools.call_problem("email_connection_create", {"username": "me@hotmail.com"}, ctx)
    assert "Hotmail" in said and "Settings" not in said


def test_disconnecting_takes_its_mail_along(server):
    # What had been put off stayed, and so did everything from the five hundredth on.
    server.folders["INBOX"] = [mail(1), mail(2)]
    _connect(server, name="Work mail")
    inbox.create_item("Call the bank")
    inbox.update_item(_items()["Mail 1"]["id"], snoozed_until=time.time() + 9999)
    said = _call("email_connection_delete", id="work mail")
    assert said.startswith("OK: disconnected Work mail\nIts emails are gone from the inbox here.")
    left = [item["title"] for item in storage.list_values(inbox.ITEM_NS)]
    assert left == ["Call the bank"]


def test_nothing_new_is_not_said_about_mail_nobody_reads(server):
    assert "No mailbox is connected" in _call("inbox_list")
    server.folders["INBOX"] = [mail(1, "One")]
    cid = _connect(server, name="Work mail")["connection"]["id"]
    listed = _call("inbox_list")
    assert "One — Ada <ada@example.test> (today at " in listed and "[No mailbox" not in listed
    server.people = {}
    inbox.sync_email_connection(cid)
    assert "so newer mail is missing here" not in _call("inbox_list")  # read a moment ago
    storage.amend(inbox.CONNECTION_NS, cid, {"last_synced_at": time.time() - 5 * 86400})
    assert "[The mailbox 'Work mail' was last checked on " in _call("inbox_list")


def test_the_card_names_the_mailbox_and_hides_the_password(server):
    from cagentic.permissions import describe_request

    _connect(server, name="Work mail")
    cid = inbox.list_email_connections()[0]["id"]
    shown = describe_request("email_connection_delete", {"id": cid})
    assert f"Work mail (at 127.0.0.1:{server.port})" in shown and cid not in shown
    asked = {"username": ME, "password": "app-password"}
    assert "app-password" not in describe_request("email_connection_create", asked)
