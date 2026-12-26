"""A mail server as far as Cagentic can tell, on this computer: the part of IMAP that reads mail."""

from __future__ import annotations

import base64
import contextlib
import re
import socketserver
import ssl
import threading
import time


class Mail:
    def __init__(self, uid: int, head: str | bytes, *, seen: bool = False, came: str = "") -> None:
        self.uid = uid
        head = head.encode() if isinstance(head, str) else head
        self.head = b"\r\n".join(line.strip(b"\r") for line in head.strip(b"\n").split(b"\n"))
        self.seen = seen
        self.came = came or time.strftime("%d-%b-%Y %H:%M:%S +0000", time.gmtime())


def mail(uid: int, subject: str = "", sender: str = "Ada <ada@example.test>", **more) -> Mail:
    head = f"Subject: {subject or f'Mail {uid}'}\nFrom: {sender}\nMessage-ID: <{uid}@example.test>"
    return Mail(uid, head, **more)


class MailServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port: int = 0, *, tls: ssl.SSLContext | None = None) -> None:
        super().__init__(("127.0.0.1", port), _Talk)
        self.port = self.server_address[1]
        self.tls = tls
        self.starttls: ssl.SSLContext | None = None
        self.greeting = "* OK [CAPABILITY {can}] ready"
        self.late = 0.0  # seconds before that
        self.people = {"me@example.test": "app-password"}
        self.refusal = "NO [AUTHENTICATIONFAILED] Invalid credentials (Failure)"
        self.folders: dict[str, list[Mail]] = {"INBOX": []}
        self.validity = 7
        self.silent = False  # after the greeting: a server that never answers again
        self.uid_last = False  # some servers name the message behind its text
        self.heard: list[str] = []
        self.sign_ins = 0

    def __enter__(self) -> MailServer:
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
        self.server_close()

    def handle_error(self, request, client_address) -> None:
        pass  # it was hung up on

    def finish_request(self, request, client_address) -> None:
        if self.tls is not None:
            request.settimeout(5)
            request = self.tls.wrap_socket(request, server_side=True)
        super().finish_request(request, client_address)


class _Talk(socketserver.StreamRequestHandler):
    server: MailServer

    def say(self, line: str | bytes) -> None:
        self.wfile.write((line.encode() if isinstance(line, str) else line) + b"\r\n")

    def handle(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self._handle()

    def _command(self) -> list[bytes] | None:
        """One command in its words, with what is quoted or sent as a literal as one of them."""
        line, words = self.rfile.readline(), []
        if not line:
            return None
        while True:
            line = line.rstrip(b"\r\n")
            literal = re.search(rb"\{(\d+)\+?\}$", line)
            text = line[: literal.start()] if literal else line
            for quoted, plain in re.findall(rb'"((?:[^"\\]|\\.)*)"|([^\s"]+)', text):
                words.append(plain or re.sub(rb"\\(.)", rb"\1", quoted))
            if not literal:
                return words
            if not literal.group().endswith(b"+}"):
                self.say("+ go ahead")
            words.append(self.rfile.read(int(literal.group(1))))
            line = self.rfile.readline()

    def _handle(self) -> None:
        server = self.server
        can = "IMAP4rev1 AUTH=PLAIN" + (" STARTTLS LOGINDISABLED" if server.starttls else "")
        time.sleep(server.late)
        self.say(server.greeting.format(can=can))
        box: list[Mail] = []
        while (words := self._command()) is not None:
            if not words:
                continue
            tag, verb = words[0].decode(), words[1].decode().upper() if len(words) > 1 else ""
            if verb == "UID":
                verb = "UID " + words.pop(2).decode().upper()
            rest = words[2:]
            server.heard.append(" ".join([verb, *(w.decode("utf-8", "replace") for w in rest)]))
            if server.silent:
                time.sleep(30)
            if verb == "CAPABILITY":
                self.say("* CAPABILITY " + can)
                self.say(f"{tag} OK done")
            elif verb == "STARTTLS":
                self.say(f"{tag} OK go")
                self.request = server.starttls.wrap_socket(self.request, server_side=True)
                self.rfile, self.wfile = self.request.makefile("rb"), self.request.makefile("wb", 0)
            elif verb in ("LOGIN", "AUTHENTICATE"):
                server.sign_ins += 1
                if verb == "AUTHENTICATE":
                    self.say("+ ")
                    rest = base64.b64decode(self.rfile.readline()).split(b"\0")[1:]
                who, password = (part.decode("utf-8") for part in rest)
                right = who in server.people and server.people[who] == password
                self.say(f"{tag} " + ("OK signed in" if right else server.refusal))
            elif verb in ("SELECT", "EXAMINE"):
                name = rest[0].decode()
                if len(rest) != 1:
                    self.say(f"{tag} BAD Could not parse command")
                elif (name.upper() if name.upper() == "INBOX" else name) not in server.folders:
                    self.say(f"{tag} NO [NONEXISTENT] Unknown Mailbox: {name} (Failure)")
                else:
                    box = server.folders[name.upper() if name.upper() == "INBOX" else name]
                    self.say(f"* {len(box)} EXISTS")
                    self.say(f"* OK [UIDVALIDITY {server.validity}] valid")
                    self.say(f"{tag} OK [READ-ONLY] done")
            elif verb == "LIST":
                for name in server.folders:
                    self.say(f'* LIST (\\HasNoChildren) "/" "{name}"')
                self.say(f"{tag} OK done")
            elif verb == "UID SEARCH":
                self.say(" ".join(["* SEARCH", *(str(m.uid) for m in box if not m.seen)]))
                self.say(f"{tag} OK done")
            elif verb == "UID FETCH":
                asked = {int(uid) for uid in rest[0].split(b",")}
                for number, one in enumerate(box, 1):
                    if one.uid in asked:
                        self._fetched(number, one)
                self.say(f"{tag} OK done")
            elif verb == "LOGOUT":
                self.say("* BYE bye")
                self.say(f"{tag} OK done")
                return
            else:
                self.say(f"{tag} BAD Unknown command")

    def _fetched(self, number: int, one: Mail) -> None:
        text = one.head + b"\r\n\r\n"
        named = f"UID {one.uid}"
        about = f'INTERNALDATE "{one.came}" RFC822.SIZE {len(text) + 5000}'
        first, last = ("", " " + named) if self.server.uid_last else (named + " ", "")
        part = "BODY[HEADER.FIELDS (SUBJECT FROM DATE MESSAGE-ID)]"
        self.wfile.write(
            f"* {number} FETCH ({first}{about} {part} {{{len(text)}}}\r\n".encode()
            + text
            + f"{last})\r\n".encode()
        )
