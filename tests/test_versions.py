"""Every version of a question and its reply stays with the chat (cagentic/versions.py)."""

from __future__ import annotations

import copy

from cagentic import versions


def user(text: str, name: str = "") -> dict:
    return {"role": "user", "content": text, "_id": name or text}


def reply(text: str) -> dict:
    return {"role": "assistant", "content": text}


def said(messages: list[dict]) -> list[str]:
    return [m["content"] for m in messages]


def text_of(message: dict) -> str:
    return message["content"]


def again(chat: list[dict], at: int, *new: dict) -> list[dict]:
    """The chat once its message at *at* was edited or its reply made anew."""
    return versions.keep(chat[at:], [*chat[:at], *new], at)


CHAT = [{"role": "system", "content": "prompt"}, user("one"), reply("1"), user("two"), reply("2")]


def test_a_regenerated_reply_keeps_every_earlier_one() -> None:
    chat = CHAT
    for n, words in enumerate(("2, again", "2, once more")):
        chat = again(chat, 3, user("two", f"two-{n}"), reply(words))
    assert said(chat) == ["prompt", "one", "1", "two", "2, once more"]
    assert versions.places(chat[3], text_of) == {
        "reply": {"n": 3, "of": 3, "back": 1, "on": None},
    }
    first = versions.show(chat, 3, 0)
    assert said(first) == ["prompt", "one", "1", "two", "2"]
    assert versions.places(first[3], text_of)["reply"] == {"n": 1, "of": 3, "back": None, "on": 1}
    # There and back again is the chat as it was.
    back = versions.show(first, 3, 2)
    assert said(back) == said(chat)
    assert versions.places(back[3], text_of) == versions.places(chat[3], text_of)
    # A new one made from an earlier version comes last, and none is lost.
    fourth = again(first, 3, user("two", "two-4"), reply("2, at last"))
    assert versions.places(fourth[3], text_of)["reply"] == {"n": 4, "of": 4, "back": 2, "on": None}
    assert [versions.show(fourth, 3, n)[4]["content"] for n in range(4)] == [
        "2",
        "2, again",
        "2, once more",
        "2, at last",
    ]


def test_an_edited_question_keeps_the_whole_conversation_that_followed() -> None:
    chat = again(CHAT, 1, user("uno"), reply("I"))
    assert said(chat) == ["prompt", "uno", "I"]
    assert versions.places(chat[1], text_of) == {
        "question": {"n": 2, "of": 2, "back": 0, "on": None}
    }
    assert versions.show(chat, 1, 0)[1:3] != CHAT[1:3], "it knows of the other version"
    assert said(versions.show(chat, 1, 0)) == said(CHAT)


def test_a_question_that_was_edited_and_then_asked_again_has_arrows_for_both() -> None:
    chat = again(CHAT, 3, user("two", "2b"), reply("2b"))
    chat = again(chat, 3, user("deux", "2c"), reply("2c"))
    chat = again(chat, 3, user("deux", "2d"), reply("2d"))
    assert versions.places(chat[3], text_of) == {
        "reply": {"n": 2, "of": 2, "back": 2, "on": None},
        # To the newest reply that the other wording got, not to its first.
        "question": {"n": 2, "of": 2, "back": 1, "on": None},
    }
    back = versions.show(chat, 3, 1)
    assert said(back)[3:] == ["two", "2b"]
    assert versions.places(back[3], text_of) == {
        "reply": {"n": 2, "of": 2, "back": 0, "on": None},
        "question": {"n": 1, "of": 2, "back": None, "on": 3},
    }


def test_a_question_comes_back_as_it_was_left() -> None:
    """With its first reply, from which the chat had gone on, and not with its newest one: what was
    said after it seemed to be gone."""
    chat = again(CHAT, 3, user("two", "2b"), reply("2b"))
    chat = [*versions.show(chat, 3, 0), user("three"), reply("3")]
    chat = again(chat, 3, user("deux"), reply("II"))
    back = versions.places(chat[3], text_of)["question"]["back"]
    assert said(versions.show(chat, 3, back))[3:] == ["two", "2", "three", "3"]


def test_versions_inside_a_version_come_back_with_it() -> None:
    inner = again(CHAT, 3, user("two", "2b"), reply("2b"))
    outer = again(inner, 1, user("uno"), reply("I"))
    assert versions.show(outer, 1, 0)[3] == inner[3]


def test_a_chat_goes_on_in_the_version_that_is_shown() -> None:
    chat = again(CHAT, 3, user("two", "2b"), reply("2b"))
    chat = versions.show(chat, 3, 0) + [user("three"), reply("3")]
    other = versions.show(chat, 3, 1)
    assert said(other)[3:] == ["two", "2b"]
    assert said(versions.show(other, 3, 0))[3:] == ["two", "2", "three", "3"]


def test_nothing_is_changed_in_place_and_a_wrong_number_is_refused() -> None:
    before = copy.deepcopy(CHAT)
    chat = again(CHAT, 3, user("two", "2b"), reply("2b"))
    kept = copy.deepcopy(chat)
    versions.show(chat, 3, 0)
    assert before == CHAT and kept == chat
    assert versions.show(chat, 3, 2) is None and versions.show(chat, 3, -1) is None
    assert versions.places(CHAT[1], text_of) == {}


def test_the_version_with_a_message_in_it_comes_up_from_inside_another() -> None:
    inner = again(CHAT, 3, user("two", "2b"), reply("2b"))
    outer = again(inner, 1, user("uno"), reply("I"))
    kept = copy.deepcopy(outer)
    assert [said(part)[-1] for part in versions.every(outer)] == ["I", "2b", "2"]
    found = versions.reveal(outer, lambda m: m["content"] == "2")
    assert said(found)[1:] == ["one", "1", "two", "2"]
    assert said(versions.show(versions.show(found, 3, 1), 1, 1))[1:] == ["uno", "I"]
    assert versions.reveal(outer, lambda m: m["content"] == "I") is outer
    assert versions.reveal(outer, lambda m: m["content"] == "gone") is None
    assert outer == kept
