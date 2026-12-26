"""Finding a chat, a setting or an action, and what comes along when something is copied.

The search over everything found only the letters it was given: a project did not lead to its
chats, "landlrd" found nothing, and "garden week 12" opened a chat at week 1.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cagentic import projects, sessions, storage
from cagentic.gateway import Gateway


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path


def seed(*said: str, title: str = "Seeded", project: str = "", updated_at: float = 1000.0) -> str:
    chat = sessions.make("test-model", title=title, project_id=project)
    chat["messages"] = [
        {"role": ("user", "assistant")[i % 2], "content": text} for i, text in enumerate(said)
    ]
    chat["updated_at"] = updated_at
    sessions.save(chat, touch=False)
    return chat["id"]


def found(query: str) -> dict:
    return Gateway.search_chats(None, query)  # type: ignore[arg-type]


# -- the search over everything ----------------------------------------------------------------


def test_a_projects_name_finds_its_chats(home):
    project = projects.create("Guitar practice")
    inside = seed("Which chords first?", "G and C.", title="Chords", project=project["id"])
    seed("Which paint?", "White.", title="Kitchen")
    assert [c["id"] for c in sessions.search("guitar")] == [inside]
    # With a word that was said, and under the project's new name.
    assert found("guitar chords")["results"][0]["snippet"] == "Which chords first?"
    projects.save({**project, "name": "Ukulele"})
    assert sessions.search("guitar") == []
    assert [c["id"] for c in sessions.search("ukulele")] == [inside]


def test_the_next_key_reads_only_the_chat_that_changed(home, monkeypatch):
    """Each key that is pressed is a search, and each read every chat with all its pictures."""
    pears, plums = seed("Pears?", "Ripe."), seed("Plums?", "Ripe.")
    assert found("ripe")["results"]
    read, text = [], storage.text
    monkeypatch.setattr(storage, "text", lambda space, key: read.append(key) or text(space, key))
    monkeypatch.setattr(storage, "texts", lambda space: pytest.fail("read them all again"))
    assert len(found("ripe p")["results"]) == 2 and not found("ripest")["results"]
    assert read == []
    chat = sessions.load(plums)
    chat["messages"].append({"role": "user", "content": "And damsons?"})
    sessions.save(chat)
    read.clear()
    assert [c["id"] for c in found("damsons")["results"]] == [plums]
    assert read == [plums]
    sessions.delete(pears)
    assert [c["id"] for c in found("ripe")["results"]] == [plums]


def test_a_search_leads_to_the_message_that_has_all_the_words(home):
    weeks = []
    for week in range(1, 20):
        weeks += [f"What about week {week}?", f"Week {week}: water the garden. Rows 12 cm apart."]
    seed(*weeks, title="Planning the garden")
    [hit] = found("garden week 12")["results"]
    assert hit["snippet"] == "Week 12: water the garden. Rows 12 cm apart."
    # What the title says already decides nothing: only the question has the rest.
    seed("Plan a garden", "Gladly, a garden.", "And beans?", title="The garden")
    assert found("garden beans")["results"][0]["snippet"] == "And beans?"


def test_without_a_message_that_has_them_all_the_one_with_most_wins(home):
    seed("red kite", "a red paper kite", "blue string", "red string, paper tail", title="Kites")
    [hit] = found("red paper tail blue")["results"]
    assert hit["snippet"] == "red string, paper tail"


def test_an_excerpt_is_cut_between_words(home):
    said = (
        "The boiler was installed in nineteen ninety-seven, and the landlord promised in writing "
        "that the heating would be replaced before the winter, with somebody at home all day."
    )
    seed("hi", said)
    [hit] = found("landlord heating")["results"]
    cut = hit["snippet"]
    assert cut.startswith("…") and cut.endswith("…")
    assert "landlord promised in writing that the heating" in cut
    assert set(cut.strip("…").split()) <= set(said.split())
    assert len(cut) < 160
    # Nothing to cut between: a language without spaces, and accents that fold into two letters.
    seed("hi", "漢" * 200 + "字" + "漢" * 200, title="Kanji")
    assert found("字")["results"][0]["snippet"] == "…" + "漢" * 30 + "字" + "漢" * 60 + "…"
    seed("hi", "Größe über Straße " * 9 + "Ende", title="Maße")
    assert found("strasse ende")["results"][0]["snippet"].endswith("Straße Ende")


@pytest.mark.parametrize(
    ("typed", "word", "same"),
    [
        ("landlrd", "landlord", True),  # missing
        ("landlorrd", "landlord", True),  # too many
        ("lanldord", "landlord", True),  # swapped
        ("lamdlord", "landlord", True),  # wrong
        ("andlord", "landlord", True),
        ("landlords", "landlord", True),
        ("mortage", "mortgages", True),  # the start of a longer word
        ("tarm", "tram", True),
        ("lnadlrod", "landlord", False),  # twice
        ("apple", "application", False),
        ("tram", "grammar", False),
        ("tram", "tr", False),
    ],
)
def test_one_slip_in_a_word_is_forgiven_and_two_are_not(typed, word, same):
    assert sessions.one_slip(typed, word) is same


def test_a_word_typed_with_a_slip_is_found_when_nothing_else_is(home):
    letter = seed("From the landlord", "The heating is replaced.", title="A letter")
    answer = found("landlrd heating")
    assert answer["close"] is True
    assert [(r["id"], r["words"]) for r in answer["results"]] == [(letter, "landlord heating")]
    assert answer["results"][0]["snippet"] == "From the landlord"
    assert found("landlord")["close"] is False
    # Short words and numbers are what they are: "2025" is not a slip of "2026".
    seed("In 2026 we ran", title="Run")
    assert found("rum")["results"] == found("2025")["results"] == []
    assert found("nothing like it") == {"query": "nothing like it", "results": [], "close": False}
    # What was typed as it is written wins, and then nothing close is mixed in.
    exact = seed("landlrd", title="Typo")
    assert [r["id"] for r in found("landlrd")["results"]] == [exact]
