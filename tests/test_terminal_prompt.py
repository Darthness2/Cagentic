"""The line where a message is typed: its menu, its keys, and what is pasted into it."""

from __future__ import annotations

import pytest
from prompt_toolkit.application.current import create_app_session, set_app
from prompt_toolkit.document import Document
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput

from cagentic.prompt import _build_pt_session


@pytest.mark.parametrize(
    "typed, opens",
    [
        ("/", True),
        ("/co", True),
        ("look at @no", True),
        ('look at @"my fi', True),
        ("hello", False),
        ("/cd proj", False),
        ("write to me@example.com", False),
    ],
)
def test_the_menu_opens_while_a_command_or_a_path_is_typed(typed, opens):
    """The first screen says "Type / for commands", and typing it showed nothing until Tab.

    prompt_toolkit opens no menu while typing as long as the up key searches the history by how
    a line begins, so that search is only on where there is nothing to complete.
    """
    with create_app_session(input=DummyInput(), output=DummyOutput()):  # there is no terminal here
        session, why = _build_pt_session(persist_history=False)
    assert session is not None, why
    line = session.default_buffer
    with set_app(session.app):
        line.reset(Document(typed))
        assert line.complete_while_typing() is opens
        assert line.enable_history_search() is not opens
