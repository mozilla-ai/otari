import time

import pytest

from otari_agent.domain import evaluators
from otari_agent.domain.evaluators import (
    _command_segments,
    _contains_subsequence,
    _strip_comments_and_heredoc_bodies,
    evaluate_command,
    tokenize_commands,
)
from otari_agent.domain.types import CommandEvidence, CommandGate, Outcome


def _gate(**overrides: object) -> CommandGate:
    defaults: dict[str, object] = {
        "runs": ("pre_tool_use.command",),
        "id": "no-force-push",
        "enforcement": "required",
        "forbidden": ("git push --force", "git push -f"),
        "message": "Force-pushing is not allowed.",
    }
    defaults.update(overrides)
    return CommandGate(**defaults)  # type: ignore[arg-type]


def _pnpm_gate() -> CommandGate:
    return _gate(id="use-pnpm", forbidden=("npm install",), message="Use pnpm, not npm.")


def test_pass_when_no_forbidden_command_run() -> None:
    result = evaluate_command(_gate(), CommandEvidence(commands=("git status", "npm test")))
    assert result.outcome is Outcome.PASS
    assert not result.outcome.is_blocking


def test_fail_when_a_forbidden_phrase_matches() -> None:
    result = evaluate_command(_gate(), CommandEvidence(commands=("git push --force",)))
    assert result.outcome is Outcome.FAIL
    assert "git push --force" in (result.detail or "")


def test_unknown_when_evidence_was_not_collected() -> None:
    result = evaluate_command(_gate(), None)
    assert result.outcome is Outcome.UNKNOWN
    assert result.outcome.is_blocking, "unknown must block a required gate, never pass silently"


def test_not_applicable_when_evidence_is_an_explicit_empty_list() -> None:
    """An empty commands list is what a PreToolUse edit call or a Stop event

    submits: evidence was collected and there is no command to report, not
    "checked, none forbidden". A required gate must not read this as a clean
    pass, since nothing was actually checked.
    """
    result = evaluate_command(_gate(), CommandEvidence(commands=()))
    assert result.outcome is Outcome.NOT_APPLICABLE
    assert not result.outcome.is_blocking


def test_advisory_gate_does_not_block_required() -> None:
    gate = _gate(enforcement="advisory")
    result = evaluate_command(gate, CommandEvidence(commands=("git push --force",)))
    assert result.outcome is Outcome.FAIL
    assert result.enforcement == "advisory"


# --- The two false-positive bugs a raw substring check would have had ------


def test_pnpm_is_not_flagged_by_a_forbidden_npm_phrase() -> None:
    """'pnpm install' contains the substring 'npm ' but not the token 'npm'."""
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("pnpm install",)))
    assert result.outcome is Outcome.PASS


def test_npm_invocation_is_flagged() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("npm install",)))
    assert result.outcome is Outcome.FAIL


def test_force_with_lease_is_not_flagged_by_a_forbidden_force_phrase() -> None:
    """--force-with-lease is the safer alternative this gate should allow,

    not a string containing the substring "--force".
    """
    gate = _gate(forbidden=("git push --force",))
    result = evaluate_command(gate, CommandEvidence(commands=("git push --force-with-lease",)))
    assert result.outcome is Outcome.PASS


# --- Contiguous-subsequence matching, not anchored to position 0 -----------


def test_sudo_prefixed_command_is_still_matched() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("sudo npm install",)))
    assert result.outcome is Outcome.FAIL


def test_extra_trailing_flags_do_not_prevent_a_match() -> None:
    gate = _gate(forbidden=("git push --force",))
    result = evaluate_command(gate, CommandEvidence(commands=("git push --force --no-verify",)))
    assert result.outcome is Outcome.FAIL


# --- Segments: &&, ;, |, || separate simple commands ------------------------


def test_compound_command_with_and_operator_is_caught() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("cd frontend && npm install",)))
    assert result.outcome is Outcome.FAIL


def test_piped_command_is_caught() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("echo hi | npm install",)))
    assert result.outcome is Outcome.FAIL


def test_quoted_argument_containing_operator_text_is_not_split() -> None:
    """A quoted argument that happens to contain '&&' is one token, not a

    segment boundary: shlex tokenizes it as a single argument before this
    ever looks for separators, so a comment or commit message mentioning the
    forbidden phrase is not itself a forbidden invocation of it.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=('git commit -m "npm && build"',)))
    assert result.outcome is Outcome.PASS


def test_unbalanced_quotes_do_not_crash_and_still_match_bare_words() -> None:
    """A command shlex cannot tokenize falls back to a whitespace split.

    The old fallback kept it as one opaque token, which could never equal a
    forbidden phrase: `npm install "unterminated` silently passed a required
    gate forbidding `npm`. A whitespace split still finds a phrase spelled as
    bare words, and a token that carries the stray quote (`"--force`) still
    does not equal the phrase's own `--force`.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    assert evaluate_command(gate, CommandEvidence(commands=('npm install "unterminated',))).outcome is (Outcome.FAIL)

    force_gate = _gate(forbidden=("git push --force",))
    assert evaluate_command(force_gate, CommandEvidence(commands=('git push "--force',))).outcome is (Outcome.PASS)


def test_a_heredoc_inside_a_quoted_substitution_stays_in_its_own_command() -> None:
    heredoc = 'git commit -m "$(cat <<\'EOF\'\na lone " quote\nEOF\n)"'
    assert _command_segments(heredoc) == [["git", "commit", "-m", "$(cat <<'EOF'\n)"]]
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(heredoc,))).outcome is Outcome.PASS


@pytest.mark.parametrize(
    "command",
    [
        "cd frontend&&npm install",
        "npm install;",
        "npm install&",
        ";npm install",
        "(npm install)",
        "ls|npm install",
        "cd web && (npm install)",
    ],
)
def test_a_separator_glued_to_a_word_still_splits(command: str) -> None:
    """Every one of these fails open without _normalize_separators: shlex only
    isolates a separator that whitespace already surrounds, so the operator
    stays glued to the word beside it ('install;', '(npm') and matches no
    phrase. A trailing ';' is the common one, not an evasion.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm install",), message="Use pnpm, not npm.")
    assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is Outcome.FAIL


def test_a_redirect_ampersand_is_not_a_separator() -> None:
    """'2>&1' joins a descriptor to a target; splitting there would cut one
    command into two segments at a point no shell does.
    """
    assert _command_segments("npm install 2>&1") == [["npm", "install", "2>&1"]]
    assert _command_segments("npm install &>out") == [["npm", "install", "&>out"]]


def test_a_comment_after_a_metacharacter_is_still_a_comment() -> None:
    """'ls;# npm install' is entirely a comment to Bash. Treating only
    whitespace as ending a word left the commented-out text to match as if it
    were a real command, blocking a safe command.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm install",), message="Use pnpm, not npm.")
    for command in ("ls;# npm install", "ls &# npm install", "ls|# npm install"):
        assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is Outcome.PASS


@pytest.mark.parametrize(
    "command",
    [
        "echo $(ls)#; npm install",
        "echo $(ls)#x; npm install",
        "echo a$(ls)b#; npm install",
        "cat <(ls)#; npm install",
        "tee >(cat)#; npm install",
        "diff <(ls) <(ls)#; npm install",
        "echo $( (ls) )#; npm install",
        "echo $(echo $((1)))#; npm install",
        "echo $(f() { :; }; f)#; npm install",
        "echo $(cat <<'EOF'\nx\nEOF\n)#; npm install",
        "echo $(#c\nls)#; npm install",
        "echo $(echo $(ls)#)#; npm install",
    ],
)
def test_a_hash_right_after_a_substitution_is_not_a_comment(command: str) -> None:
    """Bash reads `$(...)`, `<(...)` and `>(...)` as part of the word around them, so `$(ls)#` is one word and
    the command after it runs. Reading that `#` as a comment hid the command from the gate.
    """
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.FAIL


@pytest.mark.parametrize(
    "command",
    [
        "echo $(ls) # npm install",
        "cat <(ls) #; npm install",
        "(ls)#; npm install",
        "echo $( (ls)#; npm install\n)",
        "echo ${x:-$(ls)} # npm install",
    ],
)
def test_a_comment_after_a_substitution_or_a_subshell_is_still_a_comment(command: str) -> None:
    """A `#` after whitespace, or after the `)` that closes a subshell, starts a comment, in a substitution too."""
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.PASS


# --- _command_segments / _contains_subsequence: direct unit coverage -------


def test_command_segments_splits_on_control_operators() -> None:
    assert _command_segments("npm install && git push --force") == [
        ["npm", "install"],
        ["git", "push", "--force"],
    ]


def test_command_segments_keeps_a_quoted_operator_as_one_token() -> None:
    assert _command_segments('echo "a && b"') == [["echo", "a && b"]]


def test_command_segments_falls_back_to_a_whitespace_split_on_unbalanced_quotes() -> None:
    assert _command_segments('git push "--force') == [["git", "push", '"--force']]


def test_contains_subsequence_finds_the_phrase_anywhere() -> None:
    assert _contains_subsequence(["sudo", "npm", "install"], ["npm"]) is True
    assert _contains_subsequence(["npm", "install"], ["npm", "run"]) is False


def test_contains_subsequence_requires_contiguous_order() -> None:
    assert _contains_subsequence(["git", "push", "--force"], ["push", "git"]) is False


def test_contains_subsequence_rejects_an_empty_phrase() -> None:
    assert _contains_subsequence(["npm", "install"], []) is False


# --- Shell comments: word-boundary-aware, not shlex's own comments=True ----


def test_strip_comments_and_heredoc_bodies_cases() -> None:
    cases = [
        ("npm install # don't use yarn", "npm install "),
        ('npm install # a comment with a stray " quote', "npm install "),
        ('git commit -m "fix #123"', 'git commit -m "fix #123"'),
        ("curl https://x.com/#frag && git push --force", "curl https://x.com/#frag && git push --force"),
        ("echo a#b", "echo a#b"),
        ("echo a #b", "echo a "),
        ("#just a comment", ""),
        ("git commit -m 'has a # inside single quotes'", "git commit -m 'has a # inside single quotes'"),
        # A comment ends at its own line, not at the end of the string: an
        # earlier comment must not swallow a later, real command.
        ("# install dependencies\nnpm install", "\nnpm install"),
        ("echo ready # setup\nnpm install", "echo ready \nnpm install"),
        # A backslash-escaped double quote does not close the quote it is
        # inside, so the '#' right after it is still inside quotes, not a
        # comment start; nothing after it is discarded.
        ('echo "a\\" # b" && npm install', 'echo "a\\" # b" && npm install'),
        # Bash ANSI-C quoting ($'...'): backslash escapes are active inside
        # it, so \' is a literal apostrophe, not the closing quote; the '#'
        # right after it is still inside the string, not a comment start.
        ("echo $'a\\' # b' && npm install", "echo 'a'\\'' # b' && npm install"),
        ("cat <<'EOF' > f\nnpm install\nEOF\nls", "cat <<'EOF' > f\nls"),
        ("cat <<EOF # note\nnpm install\nEOF", "cat <<EOF \n"),
        ("cat <<EOF\nnpm install", "cat <<EOF\nnpm install"),
        # A substitution inside double quotes has its own quotes, so the inner one closes nothing.
        ('echo "$(echo "a # b")"; npm install', 'echo "$(echo "a # b")"; npm install'),
        ('echo "$( (echo a) ; echo "b # c")"; npm install', 'echo "$( (echo a) ; echo "b # c")"; npm install'),
        ('echo "$(date)" # note', 'echo "$(date)" '),
        ('echo "$(echo "(")" # note\nnpm install', 'echo "$(echo "(")" \nnpm install'),
        ("echo \"$(echo ')')\" # note\nnpm install", "echo \"$(echo ')')\" \nnpm install"),
        ('echo "$((1 + 2)) # b"; npm install', 'echo "$((1 + 2)) # b"; npm install'),
        ('echo "$(echo "$(echo "# a")")"; npm install', 'echo "$(echo "$(echo "# a")")"; npm install'),
        (
            'git commit -m "$(cat <<\'EOF\'\ndon\'t "stop" # 1) (\nEOF\n)" && npm install',
            "git commit -m \"$(cat <<'EOF'\n)\" && npm install",
        ),
    ]
    for command, expected in cases:
        assert _strip_comments_and_heredoc_bodies(command) == expected, command


def test_a_nested_quote_inside_a_substitution_does_not_swallow_later_commands() -> None:
    """`$( )` inside double quotes is its own quoting context, so the inner quote closes nothing."""
    gate = _gate(id="use-pnpm", forbidden=("npm publish",), message="Use pnpm, not npm.")
    for command in [
        'echo "$(echo "a # b")"; npm publish',
        'git commit -m "$(printf "%s" "issue #12")" && npm publish',
    ]:
        result = evaluate_command(gate, CommandEvidence(commands=(command,)))
        assert result.outcome is Outcome.FAIL, command


@pytest.mark.parametrize(
    ("command", "outcome"),
    [
        ('echo "$(printf "%s" ")")"; echo "x # y"; npm publish', Outcome.FAIL),
        (
            "git commit -m \"$(cat <<'EOF'\nfix: thing :(\nEOF\n)\" && cat > n.md <<'EOF'\nnpm publish\nEOF",
            Outcome.PASS,
        ),
        ("git commit -m \"$(cat <<'EOF'\nfix (part 1\nEOF\n)\" # later ; npm publish", Outcome.PASS),
        ('echo "\\$(x" ; true # ; npm publish', Outcome.PASS),
        ("echo \"$(grep '(' f)\" # then ; npm publish", Outcome.PASS),
    ],
)
def test_a_lone_parenthesis_in_a_quoted_substitution_does_not_move_its_end(command: str, outcome: Outcome) -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm publish",), message="Use pnpm, not npm.")
    assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is outcome


def test_a_comment_on_an_earlier_line_does_not_swallow_a_later_real_command() -> None:
    """A multi-line command's own comment only extends to its own line."""
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    for command in [
        "# install dependencies\nnpm install",
        "echo ready # setup\nnpm install",
    ]:
        result = evaluate_command(gate, CommandEvidence(commands=(command,)))
        assert result.outcome is Outcome.FAIL, command


def test_an_escaped_quote_does_not_end_double_quoting_early() -> None:
    r"""'echo "a\" # b" && npm install' is one double-quoted argument

    (`a" # b`, via the escaped quote) followed by a real, separate `&&
    npm install`. A prior version treated the backslash-escaped `"` as the
    real closing quote, so the `#` right after it looked unquoted and
    word-start, discarding "&& npm install" as a bogus comment.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=('echo "a\\" # b" && npm install',)))
    assert result.outcome is Outcome.FAIL


def test_ansi_c_quoted_escaped_apostrophe_does_not_evade_the_gate() -> None:
    r"""echo $'a\' # b' && npm install is one ANSI-C-quoted argument

    (`a' # b`, via the escaped apostrophe) followed by a real, separate `&&
    npm install`. Bash keeps this apostrophe as literal content because
    backslash escapes are active inside $'...', unlike a plain '...' quote.
    A prior version treated the escaped apostrophe as the real closing
    quote, so the '#' right after it looked unquoted and word-start,
    discarding "&& npm install" as a bogus comment.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("echo $'a\\' # b' && npm install",)))
    assert result.outcome is Outcome.FAIL


# --- Command-position basename equivalence ----------------------------------


def test_path_qualified_command_matches_the_bare_phrase() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm install",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("/usr/bin/npm install",)))
    assert result.outcome is Outcome.FAIL


def test_relative_path_qualified_command_matches_the_bare_phrase() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm install",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("./node_modules/.bin/npm install",)))
    assert result.outcome is Outcome.FAIL


def test_path_qualified_phrase_still_matches_the_identical_path_qualified_command() -> None:
    """Regression check for rewriting only one side to its basename.

    Doing that (instead of comparing both sides by basename at match time)
    would silently stop a path-qualified phrase like this one from ever
    matching the exact command it names, since neither would equal the
    other's literal spelling any more.
    """
    gate = _gate(id="no-release-script", forbidden=("./scripts/release.sh",), message="m")
    result = evaluate_command(gate, CommandEvidence(commands=("./scripts/release.sh",)))
    assert result.outcome is Outcome.FAIL


def test_path_qualified_phrase_still_matches_in_argument_position() -> None:
    gate = _gate(id="no-release-script", forbidden=("./scripts/release.sh",), message="m")
    result = evaluate_command(gate, CommandEvidence(commands=("bash ./scripts/release.sh",)))
    assert result.outcome is Outcome.FAIL


def test_argument_position_path_does_not_get_basename_equivalence() -> None:
    """Only a segment's own position 0, the command actually invoked, gets basename equivalence.

    A path in argument position is real content: a bare-basename phrase
    must not reach into it and match just its tail.
    """
    gate = _gate(id="g", forbidden=("local-package",), message="m")
    result = evaluate_command(gate, CommandEvidence(commands=("npm install ./local-package",)))
    assert result.outcome is Outcome.PASS


def test_sudo_prefixed_path_qualified_command_is_a_documented_gap() -> None:
    """A prefix command like `sudo` puts the actual executable one position later.

    Basename equivalence applies only to a segment's own position 0, so it
    does not reach there. Same class of documented limitation as other
    indirection this evaluator does not resolve.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm install",), message="m")
    result = evaluate_command(gate, CommandEvidence(commands=("sudo /usr/bin/npm install",)))
    assert result.outcome is Outcome.PASS


# --- git's global options ---------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "git -C /tmp/x reset --hard",
        "git --no-pager reset --hard",
        "git -c core.x=y reset --hard",
        "git --git-dir=/tmp/x/.git reset --hard",
        "git --work-tree /tmp/x reset --hard",
        "git --config-env core.pager=HOME reset --hard",
        "git --exec-path=/tmp reset --hard",
        "git -C x -c a.b=c --no-pager -P reset --hard",
        "/usr/bin/git -C x reset --hard",
    ],
)
def test_a_git_command_matches_with_its_global_options_between(command: str) -> None:
    """Each runs `git reset --hard`, checked against real git: the options only change where and how it runs."""
    gate = _gate(id="no-hard-reset", forbidden=("git reset --hard",), message="m")
    assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is Outcome.FAIL


@pytest.mark.parametrize(
    "command",
    [
        "echo reset --hard",
        "git --version reset --hard",
        "git --exec-path reset --hard",
        "git --list-cmds=main reset --hard",
        "git -Cx reset --hard",
    ],
)
def test_a_git_option_that_stops_git_before_its_subcommand_matches_nothing(command: str) -> None:
    """None of these resets: git prints its version, exec path or command list and exits, or refuses `-Cx`."""
    gate = _gate(id="no-hard-reset", forbidden=("git reset --hard",), message="m")
    assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is Outcome.PASS


# --- Unquoted newlines as command-segment boundaries ------------------------


def test_cross_line_merge_no_longer_creates_a_false_positive() -> None:
    """Two separate one-word commands on their own lines used to merge into one segment.

    `shlex.split` treats an unquoted newline as ordinary whitespace, so
    `["git", "push"]` falsely matched the two-word phrase `git push`, which
    names one command, not two run in sequence. Splitting on the newline
    gives each its own segment, and neither contains the phrase.
    """
    assert _command_segments("git\npush") == [["git"], ["push"]]
    gate = _gate(id="no-bare-push", forbidden=("git push",), message="m")
    result = evaluate_command(gate, CommandEvidence(commands=("git\npush",)))
    assert result.outcome is Outcome.PASS


def test_newline_split_is_load_bearing_for_basename_equivalence() -> None:
    """Unsplit, a path-qualified invocation on its own line sits at a non-zero segment position.

    Basename equivalence only applies at a segment's own position 0, so
    without the newline split this would never reach it. Splitting on the
    newline gives that invocation its own segment, and its own position 0.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm install",), message="m")
    result = evaluate_command(gate, CommandEvidence(commands=("echo hi\n/usr/bin/npm install",)))
    assert result.outcome is Outcome.FAIL


def test_quoted_newline_is_preserved_as_content() -> None:
    assert _command_segments('echo "line1\nline2"') == [["echo", "line1\nline2"]]


def test_backslash_escaped_newline_is_not_a_boundary() -> None:
    """A line continuation (`\\` followed by a newline) joins two physical
    lines into one logical line in a real shell; splitting on it would be a
    missed-block bypass (a forbidden two-word command hidden behind an
    escaped newline would never match as a whole phrase), unlike a bare
    newline, which is safe to split on.
    """
    segments = _command_segments("git push\\\ngit status")
    assert len(segments) == 1


def test_backslash_escaped_newline_is_deleted_not_embedded_in_the_next_token() -> None:
    """A real shell deletes a line continuation entirely, joining `git ` and

    `push --force` into `git push --force`. Left to shlex alone, an escaped
    newline is treated as "not a word break" but not as deleted, giving
    `["git", "\\npush", "--force"]`: a literal newline still inside the
    second token, which then never equals the plain word `push` a forbidden
    phrase names, letting this exact command evade a gate forbidding it.
    """
    assert _command_segments("git \\\npush --force") == [["git", "push", "--force"]]
    gate = _gate(forbidden=("git push --force",))
    result = evaluate_command(gate, CommandEvidence(commands=("git \\\npush --force",)))
    assert result.outcome is Outcome.FAIL


def test_backslash_escaped_newline_fallback_also_deletes_the_pair() -> None:
    """Same fix, malformed-command fallback: a line continuation is deleted

    before a bare newline is turned into a segment boundary, or the
    continuation's own newline would wrongly split one command in two.
    """
    segments = _command_segments('npm install "unterminated git \\\npush --force')
    assert segments == [["npm", "install", '"unterminated', "git", "push", "--force"]]


def test_newline_boundary_also_applies_to_the_malformed_command_fallback() -> None:
    """The plain-`.split()` fallback (an unbalanced quote) also collapses a
    bare newline to whitespace unless normalized the same way; this fallback
    cannot distinguish a quoted newline from a bare one either way (already
    documented as degraded), so it replaces every newline unconditionally.
    """
    segments = _command_segments('npm install "unterminated\ngit push --force')
    assert segments == [["npm", "install", '"unterminated'], ["git", "push", "--force"]]


def test_a_heredoc_body_is_not_a_command() -> None:
    command = "git commit -F - <<'MSG'\nfix: mention npm install here\nMSG"
    assert _command_segments(command) == [["git", "commit", "-F", "-", "<<MSG"]]
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.PASS


def test_the_same_text_after_the_terminator_is_a_command() -> None:
    command = "cat <<'EOF' > notes.txt\nnpm install\nEOF\nnpm install"
    assert _command_segments(command) == [["cat", "<<EOF", ">", "notes.txt"], ["npm", "install"]]
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.FAIL


def test_the_rest_of_the_heredoc_line_is_a_command() -> None:
    command = "cat <<EOF > notes.txt && npm install\nbody\nEOF"
    assert _command_segments(command) == [["cat", "<<EOF", ">", "notes.txt"], ["npm", "install"]]


@pytest.mark.parametrize(
    "command",
    [
        'cat <<"EOF"\nnpm install\nEOF',
        "cat <<\\EOF\nnpm install\nEOF",
        'cat <<E"O"F\nnpm install\nEOF',
        "cat << EOF\nnpm install\nEOF",
        "cat <<-EOF\n\tnpm install\n\tEOF",
        "cat <<A <<B\nnpm install\nA\nnpm install\nB",
        "cat <<''\nnpm install\n\nls",
        'cat <<"E\\"F"\nnpm install\nE"F',
        "cat <<'$EOF'\nnpm install\n$EOF",
        "echo $((1 + 2)) && cat <<'EOF'\nnpm install\nEOF",
        "[ -f x ] && cat <<'EOF'\nnpm install\nEOF",
        "body=$(cat <<'EOF'\nnpm install\nEOF\n)",
        "sort < a > b; git commit -F - <<MSG\nnpm install\nMSG",
        "cat <<'EOF'\nEO\\\nF\nnpm install\nEOF",
    ],
)
def test_every_heredoc_spelling_hides_its_body(command: str) -> None:
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.PASS


def test_a_heredoc_body_with_an_apostrophe_leaves_the_command_parseable() -> None:
    command = "python3 - <<'EOF' && ls\ns = \"it's fine\"\nEOF"
    assert _command_segments(command) == [["python3", "-", "<<EOF"], ["ls"]]


def test_a_heredoc_piped_to_a_shell_is_not_seen() -> None:
    """A command gate does not see what a command runs, and here the shell runs the body."""
    command = "bash <<'EOF'\nnpm install\nEOF"
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.PASS


@pytest.mark.parametrize(
    "command",
    [
        "cat <<EOF\nnpm install",
        "cat <<< word\nnpm install",
        'echo "a <<EOF"\nnpm install\nEOF',
        "echo 'a <<EOF'\nnpm install\nEOF",
        "ls # <<EOF\nnpm install\nEOF",
        "cat <<\nnpm install",
        "cat <<< word\nnpm install\nword",
        "cat <<<-5\nnpm install\n5",
        "cat <<$'EOF'\nbody\nEOF\nnpm install\n$EOF",
        "cat <<`x`\nnpm install\n`x`",
        "echo $((1<<2))\nnpm install\n2",
        "echo $(( 1 << 2 ))\nnpm install\n2",
        "echo $(( (1 + (2)) << 3 ))\nnpm install\n3",
        "((x<<2))\nnpm install\n2",
        "echo $[1<<2]\nnpm install\n2]",
        "for ((i=1<<0; i<1; i++)); do :; done\nnpm install\n0",
        "echo ${a[1<<2]}\nnpm install\n2]}",
        "a[1<<2]=9\nnpm install\n2]=9",
        "arr=( [1<<2]=x )\nnpm install\n2]=x",
        "echo $((1<<2\nnpm install\n2",
        "sort < in.txt\nnpm install\nin.txt",
        "cat <in\nnpm install\nn",
        "diff <(ls) x\nnpm install\nls",
        "cat <<$EOF\nbody\n$EOF\nnpm install\nEOF",
        "cat <<EOF\nEO\\\nF\nnpm install\nEOF",
        "echo $((1))#; npm install",
    ],
)
def test_text_that_is_not_a_terminated_heredoc_body_is_still_checked(command: str) -> None:
    assert evaluate_command(_pnpm_gate(), CommandEvidence(commands=(command,))).outcome is Outcome.FAIL


def _best_seconds(command: str) -> float:
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        _command_segments(command)
        timings.append(time.perf_counter() - start)
    return min(timings)


def test_many_unterminated_heredocs_resolve_in_linear_time() -> None:
    """Eight times the heredocs costs about eight times as long, not sixty-four.

    A ratio rather than a wall-clock budget, so a slow or loaded runner
    scales both sides alike. 24 sits between linear (8) and quadratic (64).
    """
    small = _best_seconds("cat <<X\n" * 2_000)
    large = _best_seconds("cat <<X\n" * 16_000)
    assert large / small < 24


def test_the_malformed_command_fallback_does_not_see_a_heredoc_body() -> None:
    command = "cat <<'EOF'\nnpm install\nEOF\necho \"unterminated"
    assert _command_segments(command) == [["cat", "<<'EOF'"], ["echo", '"unterminated']]


# --- Empty segments: two separators back to back, or at either end --------


def test_empty_segments_are_dropped_not_matched_or_iterated() -> None:
    # Space-separated, so shlex sees three distinct ";" tokens rather than
    # gluing them into one literal "; ; ;"-shaped token (the already-known,
    # separately documented gap for operators with no surrounding whitespace).
    assert _command_segments("; ; ;") == []
    assert _command_segments("npm install ; ; git status") == [["npm", "install"], ["git", "status"]]


def test_many_separators_with_no_real_content_leave_nothing_to_iterate() -> None:
    """A command built from many separators and no real tokens (";" * n) used

    to keep an empty segment per separator gap, each compared against every
    forbidden phrase for a guaranteed-False result: 500 forbidden phrases
    against 100 such commands (~50,000 empty segments, ~25,000,000
    comparisons) measured ~1.1s. Dropping empty segments at the source
    collapses this, since there is nothing left to iterate.
    """
    gate = _gate(forbidden=tuple(f"p{i}" for i in range(500)))
    commands = tuple("; " * 500 + " " * i for i in range(100))
    cache = tokenize_commands(commands)
    assert all(segments == [] for segments in cache.values())
    result = evaluate_command(gate, CommandEvidence(commands=commands), segment_cache=cache)
    assert result.outcome is Outcome.PASS


def test_apostrophe_in_a_trailing_comment_no_longer_evades_the_gate() -> None:
    """A '#'-comment with an apostrophe used to raise ValueError from shlex

    (comments=False, the default, does not strip it, and the apostrophe is
    an unbalanced quote), falling back to one opaque token that could never
    match a real forbidden phrase: 'npm install # don't use yarn' silently
    passed a required gate forbidding 'npm'.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=("npm install # don't use yarn",)))
    assert result.outcome is Outcome.FAIL


def test_unmatched_quote_inside_a_comment_does_not_crash_or_evade() -> None:
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=('npm install # a comment with a stray " quote',)))
    assert result.outcome is Outcome.FAIL


def test_quoted_literal_hash_is_preserved_not_treated_as_a_comment() -> None:
    """The quoted message is one token, "fix #123 with npm", not stripped at

    the '#' and not split into separate words: it is not itself an npm
    invocation, so this must not match a phrase forbidding the standalone
    word "npm", the same way a real shell keeps a quoted argument intact.
    """
    gate = _gate(id="use-pnpm", forbidden=("npm",), message="Use pnpm, not npm.")
    result = evaluate_command(gate, CommandEvidence(commands=('git commit -m "fix #123 with npm"',)))
    assert result.outcome is Outcome.PASS


def test_mid_word_hash_does_not_swallow_a_later_forbidden_command() -> None:
    """A URL fragment ('#frag') is a mid-word '#', not a comment start in

    real bash; everything after it, including a chained && command, must
    still be visible to this gate.
    """
    gate = _gate(forbidden=("git push --force",))
    result = evaluate_command(gate, CommandEvidence(commands=("curl https://x.com/page#frag && git push --force",)))
    assert result.outcome is Outcome.FAIL


# --- Tokenizing once per request, shared across command gates --------


def test_segment_cache_produces_the_same_result_as_computing_internally() -> None:
    gate = _gate(forbidden=("git push --force",))
    evidence = CommandEvidence(commands=("git push --force", "git status"))
    without_cache = evaluate_command(gate, evidence)
    with_cache = evaluate_command(gate, evidence, segment_cache=tokenize_commands(evidence.commands))
    assert without_cache == with_cache


def _count_tokenizations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each command the evaluators tokenize from here on, rather than read from a cache."""
    calls: list[str] = []

    def counting(command: str) -> list[list[str]]:
        calls.append(command)
        return _command_segments(command)

    monkeypatch.setattr(evaluators, "_command_segments", counting)
    return calls


def test_shared_segment_cache_avoids_retokenizing_per_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review's P1 repro: 100 command gates forbidding "npm" against

    250 distinct, mostly-whitespace ~4,000-character commands passed every
    request-level budget (low token content, few phrases) yet measured ~7s,
    because each of the 100 gates independently re-tokenized every command
    from scratch. Tokenizing once and sharing the result, as
    tests/integration/test_hooks_route.py's route-level counterpart
    exercises through the real endpoint, leaves no gate a command to tokenize.
    """
    gates = [_gate(id=f"g{i}", forbidden=("npm",)) for i in range(100)]
    commands = tuple(" " * 4000 + str(i) for i in range(250))
    evidence = CommandEvidence(commands=commands)
    cache = tokenize_commands(commands)
    calls = _count_tokenizations(monkeypatch)
    for gate in gates:
        evaluate_command(gate, evidence, segment_cache=cache)
    assert calls == []


def test_a_cached_command_with_no_segments_is_not_retokenized(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty segment list is a cache hit, not a miss to tokenize again for every gate."""
    commands = ("; ; ;", "")
    cache = tokenize_commands(commands)
    calls = _count_tokenizations(monkeypatch)
    evaluate_command(_gate(), CommandEvidence(commands=commands), segment_cache=cache)
    assert calls == []


def test_a_command_missing_from_the_cache_is_still_tokenized(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_tokenizations(monkeypatch)
    result = evaluate_command(_gate(), CommandEvidence(commands=("git push --force",)), segment_cache={})
    assert result.outcome is Outcome.FAIL
    assert calls == ["git push --force"]


def test_session_scoped_evidence_is_not_this_gates_to_judge() -> None:
    """A forbidden command is judged at the call that is about to run it.

    Session-scoped evidence is the whole transcript, which only grows, so
    matching against it would fail every remaining check of the session over
    one command already run, with nothing left that could clear it. Nothing
    is lost by skipping it: `otari hook setup` puts Bash in the PreToolUse
    matcher exactly when the policy carries a command gate, so every
    command this would see was already judged before it ran.
    """
    gate = CommandGate(
        runs=("pre_tool_use.command",),
        id="no-npm",
        enforcement="required",
        forbidden=("npm install",),
        message="Use pnpm.",
    )
    result = evaluate_command(gate, CommandEvidence(commands=("npm install",), scope="session"))
    assert result.outcome is Outcome.NOT_APPLICABLE
    assert not result.outcome.is_blocking

    # Same evidence at call scope is exactly what this gate does judge.
    blocked = evaluate_command(gate, CommandEvidence(commands=("npm install",), scope="call"))
    assert blocked.outcome is Outcome.FAIL


# --- Path-glob phrase tokens ------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "cat .env",
        "head -5 .env",
        "cat ./.env",
        "cat /abs/path/to/repo/.env",
        "cat config/.env",
        ". ./.env; env",
        "source ./.env",
        "cat ~/.env",
        'cat "$HOME/.env"',
        "docker run --env-file=config/.env img",
        "cat ../.env",
    ],
)
def test_a_path_glob_token_matches_the_path_at_any_depth(command: str) -> None:
    """A token with a whole `**` segment is a path glob, which a bare `.env` token is not."""
    gate = _gate(id="no-env", forbidden=(".env", "**/.env"), message="Do not name a .env file.")
    result = evaluate_command(gate, CommandEvidence(commands=(command,)))
    assert result.outcome is Outcome.FAIL


@pytest.mark.parametrize(
    "command",
    [
        "cat .env.example",
        "cat config/.env.example",
        "cat .envrc",
        "cat config/.env.local",
        "envsubst < tmpl",
        "echo env",
        "ls config/",
    ],
)
def test_a_path_glob_token_does_not_match_a_different_file(command: str) -> None:
    gate = _gate(id="no-env", forbidden=(".env", "**/.env"), message="Do not name a .env file.")
    result = evaluate_command(gate, CommandEvidence(commands=(command,)))
    assert result.outcome is Outcome.PASS


def test_a_path_glob_token_does_not_reach_the_bare_name() -> None:
    """`**` consumes at least one segment, which is why the starter keeps the bare token beside it."""
    gate = _gate(id="no-env", forbidden=("**/.env",), message="Do not name a .env file.")
    result = evaluate_command(gate, CommandEvidence(commands=("cat .env",)))
    assert result.outcome is Outcome.PASS


def test_a_token_without_a_double_star_segment_stays_literal() -> None:
    """Only a whole `**` segment opts a token into glob matching; `*` and `a**b` keep their literal meaning."""
    star = _gate(id="g", forbidden=("*",), message="m")
    assert evaluate_command(star, CommandEvidence(commands=("rm build",))).outcome is Outcome.PASS
    assert evaluate_command(star, CommandEvidence(commands=("rm *",))).outcome is Outcome.FAIL

    glued = _gate(id="g", forbidden=("a**b",), message="m")
    assert evaluate_command(glued, CommandEvidence(commands=("aXb",))).outcome is Outcome.PASS


def test_a_path_glob_token_matches_in_command_position() -> None:
    """At position 0 a glob token is matched as a path, not by basename, so a nested script path matches."""
    gate = _gate(id="no-deploy", forbidden=("**/deploy.sh",), message="m")
    for command in ("./scripts/deploy.sh", "bash ./scripts/deploy.sh"):
        assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is Outcome.FAIL


def test_a_shell_glob_or_an_interpreter_is_a_documented_gap() -> None:
    """The gate sees the path as typed: neither an agent-written glob nor an interpreter's string is a path token."""
    gate = _gate(id="no-env", forbidden=(".env", "**/.env"), message="m")
    for command in ("cat .en?", "python3 -c 'print(open(\".env\").read())'"):
        assert evaluate_command(gate, CommandEvidence(commands=(command,))).outcome is Outcome.PASS
