"""Credential-shaped entries in a free-form settings dict never round-trip.

Six columns hold arbitrary settings, and each is a place a real credential
legitimately lives. Five hand it to a provider SDK: standalone Bedrock keeps
its ``aws_secret_access_key`` in ``client_args``, because any-llm's
BedrockProvider never forwards ``api_key`` into the boto3 client it builds. The
sixth is ``organization_guardrails.validate_kwargs``, which a guardrail class
can take its vendor key in. Every one of them is sealed at rest, so masking
covers the wire alone.

Masking on read creates the other half of the problem, so it is asserted here
too: an editor that loads a row and saves it back would otherwise store the mask
over the credential it was never shown.
"""

import uuid
from datetime import UTC, datetime

import pytest

from gateway.exceptions.shared_exceptions import UnresolvedRedactionError
from gateway.models.guardrails import OrganizationGuardrail
from gateway.models.secret_fields import (
    _MAX_NESTING_DEPTH,
    REDACTED_VALUE,
    changes_beside_secrets,
    redact_secret_like_values,
    restore_is_unsafe,
    restore_redacted_values,
)
from gateway.models.tools import SearchToolCredential
from gateway.services.tenancy.organization_guardrail_service import OrganizationGuardrailPublic


class TestRedactSecretLikeValues:
    @pytest.mark.parametrize(
        "name",
        ["bearer", "jwt", "passphrase", "private_pem", "pwd", "salt"],
    )
    def test_masks_a_credential_name_that_carries_none_of_the_older_markers(self, name: str) -> None:
        """A bearer value or a passphrase is as much a credential as an entry named key or token."""
        assert redact_secret_like_values({name: "live-value"}) == {name: REDACTED_VALUE}

    @pytest.mark.parametrize(
        "name",
        ["auth_type", "auth_url", "region_name", "session_ttl", "signature_version", "timeout"],
    )
    def test_passes_a_setting_whose_name_only_reads_like_a_credential(self, name: str) -> None:
        """Masking a benign setting hides it from the operator who has to read it back."""
        assert redact_secret_like_values({name: "plain"}) == {name: "plain"}

    def test_masks_by_key_name_and_passes_the_rest_through(self) -> None:
        assert redact_secret_like_values(
            {
                "region_name": "us-east-1",
                "timeout": 1800,
                "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
                "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG",
            }
        ) == {
            "region_name": "us-east-1",
            "timeout": 1800,
            "aws_access_key_id": REDACTED_VALUE,
            "aws_secret_access_key": REDACTED_VALUE,
        }

    def test_matches_a_substring_so_a_variant_spelling_cannot_slip_through(self) -> None:
        # Substring and not an exact-name allow-list: an operator names a client
        # kwarg however the SDK expects it, and a fixed set would miss a variant.
        submitted = {"projectAuthorizationToken": "t", "X-Api-Key": "k", "service_account_credentials": "c"}

        assert redact_secret_like_values(submitted) == dict.fromkeys(submitted, REDACTED_VALUE)

    def test_none_stays_none(self) -> None:
        assert redact_secret_like_values(None) is None


class TestNestedRedaction:
    """otari#1125: the walk stopped at depth one, so a credential one level down
    was returned in clear. Every cell here pairs the new masking with the restore
    that has to move with it: a mask that reaches a nested entry while the
    restore still walks one level writes ``***`` over the credential on the next
    PATCH, which is worse than the leak it was fixing."""

    def test_a_nested_credential_is_masked(self) -> None:
        assert redact_secret_like_values({"headers": {"api_key": "secret"}, "region_name": "eu-west-1"}) == {
            "headers": {"api_key": REDACTED_VALUE},
            "region_name": "eu-west-1",
        }

    def test_a_credential_inside_a_list_of_objects_is_masked(self) -> None:
        assert redact_secret_like_values({"extra_headers": [{"name": "x", "token": "live"}, {"name": "y"}]}) == {
            "extra_headers": [{"name": "x", "token": REDACTED_VALUE}, {"name": "y"}]
        }

    def test_a_matching_key_masks_its_whole_subtree(self) -> None:
        # Same thing a matching top-level key has always done to a non-scalar:
        # the name is the signal, so nothing under it is shown either.
        assert redact_secret_like_values({"credentials": {"user": "bob", "passphrase": "p"}}) == {
            "credentials": REDACTED_VALUE
        }

    def test_a_bare_mask_in_a_list_is_never_produced(self) -> None:
        # A list element has no key to match on, so masking one would be a guess.
        # `restore` leans on this: an element that looks like the mask came from
        # the caller and means itself.
        assert redact_secret_like_values({"values": ["***", "plain"]}) == {"values": ["***", "plain"]}

    def test_deep_nesting_is_masked_rather_than_walked_forever(self) -> None:
        # Fail closed past the bound: the alternatives are a RecursionError
        # turning a read into a 500, or a depth the masking never reaches.
        deep: dict[str, object] = {"leaf": "visible"}
        for _ in range(40):
            deep = {"nest": deep}

        assert redact_secret_like_values(deep) != deep
        assert REDACTED_VALUE in str(redact_secret_like_values(deep))


class TestNestedRoundTrip:
    def test_a_nested_credential_survives_an_edit_of_its_sibling(self) -> None:
        # The failure this prevents: the dashboard loads a row, changes one
        # visible field, and saves the whole object back.
        stored = {"headers": {"api_key": "live-secret", "trace": "off"}}
        echoed = redact_secret_like_values(stored)
        assert echoed is not None
        echoed["headers"]["trace"] = "on"

        assert restore_redacted_values(echoed, stored) == {"headers": {"api_key": "live-secret", "trace": "on"}}

    def test_a_masked_subtree_is_restored_whole(self) -> None:
        stored = {"credentials": {"user": "bob", "passphrase": "p"}}
        echoed = redact_secret_like_values(stored)

        assert restore_redacted_values(echoed, stored) == stored

    def test_a_credential_inside_a_list_survives_the_round_trip(self) -> None:
        stored = {"extra_headers": [{"name": "x", "token": "live"}, {"name": "y"}]}
        echoed = redact_secret_like_values(stored)

        assert restore_redacted_values(echoed, stored) == stored

    def test_entries_that_mask_to_the_same_thing_are_not_guessed_between(self) -> None:
        # Both stored entries mask to {"token": "***"}, so the one that was kept
        # cannot be told from the one that was dropped. Guessing would put a
        # credential under a different header.
        stored = {"extra_headers": [{"token": "live-a"}, {"token": "live-b"}]}
        submitted = {"extra_headers": [{"token": REDACTED_VALUE}]}

        with pytest.raises(UnresolvedRedactionError):
            restore_redacted_values(submitted, stored)


class TestListElementIdentity:
    """A list element has no key, so it is paired with the stored element it IS.

    The editor echoes each entry masked; an entry the caller did not edit is
    therefore identical to its stored entry's masked form, wherever it moved.
    An edited entry that still carries the mask is refused rather than guessed.
    """

    STORED = {"extra_headers": [{"name": "x", "token": "live-a"}, {"name": "y", "token": "live-b"}]}

    @pytest.mark.parametrize(
        "stored",
        [
            {"extra": [{"token": "A"}, {"token": "B"}]},
            {"extra": [{"name": "x", "token": "A"}, {"name": "x", "token": "B"}]},
            {"extra": [[{"api_key": "A"}], [{"api_key": "B"}]]},
        ],
        ids=["secret-only", "same-visible-fields", "nested-lists"],
    )
    def test_an_unchanged_list_round_trips_however_alike_its_entries_look(self, stored: dict[str, object]) -> None:
        # The review on #1129: these entries mask to the same thing, and an
        # unchanged load-and-save wrote *** over every credential in the list.
        echoed = redact_secret_like_values(stored)

        assert restore_redacted_values(echoed, stored) == stored

    def test_reordering_entries_keeps_each_entry_its_own_credential(self) -> None:
        # Pairing by index handed each entry the token of whatever used to sit
        # at its position.
        submitted = {"extra_headers": [{"name": "y", "token": REDACTED_VALUE}, {"name": "x", "token": REDACTED_VALUE}]}

        assert restore_redacted_values(submitted, self.STORED) == {
            "extra_headers": [{"name": "y", "token": "live-b"}, {"name": "x", "token": "live-a"}]
        }

    def test_appending_an_entry_keeps_the_credentials_of_the_others(self) -> None:
        submitted = {
            "extra_headers": [
                {"name": "x", "token": REDACTED_VALUE},
                {"name": "y", "token": REDACTED_VALUE},
                {"name": "z", "token": "live-c"},
            ]
        }

        assert restore_redacted_values(submitted, self.STORED) == {
            "extra_headers": [
                {"name": "x", "token": "live-a"},
                {"name": "y", "token": "live-b"},
                {"name": "z", "token": "live-c"},
            ]
        }

    def test_dropping_an_entry_keeps_the_credential_of_the_one_left(self) -> None:
        submitted = {"extra_headers": [{"name": "y", "token": REDACTED_VALUE}]}

        assert restore_redacted_values(submitted, self.STORED) == {"extra_headers": [{"name": "y", "token": "live-b"}]}

    def test_an_edited_entry_with_its_credential_re_entered_is_taken_as_sent(self) -> None:
        submitted = {"extra_headers": [{"name": "x", "token": REDACTED_VALUE}, {"name": "y2", "token": "live-b2"}]}

        assert restore_redacted_values(submitted, self.STORED) == {
            "extra_headers": [{"name": "x", "token": "live-a"}, {"name": "y2", "token": "live-b2"}]
        }

    @pytest.mark.parametrize(
        "submitted",
        [
            [{"name": "x", "token": REDACTED_VALUE}, {"name": "y2", "token": REDACTED_VALUE}],
            [{"name": "y2", "token": REDACTED_VALUE}, {"name": "x", "token": REDACTED_VALUE}],
            [{"name": "x2", "token": REDACTED_VALUE}, {"name": "y2", "token": REDACTED_VALUE}],
        ],
        ids=["in-place", "edited-and-moved", "both-edited"],
    )
    def test_an_edited_entry_still_carrying_the_mask_is_refused(self, submitted: list[object]) -> None:
        # Which stored token the edited entry had cannot be told without a guess,
        # and a wrong guess hands it another entry's credential.
        with pytest.raises(UnresolvedRedactionError):
            restore_redacted_values({"extra_headers": submitted}, self.STORED)

    def test_duplicate_entries_with_different_credentials_are_not_guessed_between(self) -> None:
        stored = {"extra_headers": [{"name": "x", "token": "live-a"}, {"name": "x", "token": "live-b"}]}
        submitted = {"extra_headers": [{"name": "x", "token": REDACTED_VALUE}]}

        with pytest.raises(UnresolvedRedactionError):
            restore_redacted_values(submitted, stored)

    def test_a_real_nested_value_still_replaces_the_stored_one(self) -> None:
        # The control for the whole pairing: restoring must not mean "the caller
        # can never change a nested credential".
        stored = {"headers": {"api_key": "old"}}

        assert restore_redacted_values({"headers": {"api_key": "new"}}, stored) == {"headers": {"api_key": "new"}}

    def test_a_nested_entry_the_caller_dropped_stays_dropped(self) -> None:
        stored = {"headers": {"api_key": "live", "trace": "on"}}

        assert restore_redacted_values({"headers": {"trace": "on"}}, stored) == {"headers": {"trace": "on"}}

    def test_the_mask_at_the_depth_bound_with_nothing_stored_stays_the_mask(self) -> None:
        # The shallow rule is that a mask with no stored counterpart is taken
        # literally, because dropping the caller's entry is worse than keeping a
        # placeholder. The bound has to answer the same way: handing back the
        # absent stored value writes null over what the caller actually sent.
        submitted: object = REDACTED_VALUE
        for _ in range(_MAX_NESTING_DEPTH):
            submitted = {"a": submitted}

        restored = restore_redacted_values(submitted, {"unrelated": "x"})  # type: ignore[arg-type]

        node: object = restored
        for _ in range(_MAX_NESTING_DEPTH):
            assert isinstance(node, dict)
            node = node["a"]
        assert node == REDACTED_VALUE

    def test_a_list_at_the_depth_bound_is_not_overwritten_by_its_own_mask(self) -> None:
        # The depth bound is the ONLY thing that masks a bare list element:
        # nothing else does, because an element has no key name to match on.
        # The restore walk pairs a mask with its stored value BY KEY, so an
        # element had no way back and an unchanged save wrote *** over the
        # credential. The window is one level wide: a list one below the bound
        # has its elements masked individually, a list AT the bound is masked
        # whole as its parent's value and comes back through the key pairing.
        def nest(depth: int, leaf: object) -> object:
            node = leaf
            for _ in range(depth):
                node = {"a": node}
            return node

        for list_depth in (_MAX_NESTING_DEPTH - 2, _MAX_NESTING_DEPTH - 1, _MAX_NESTING_DEPTH):
            stored = nest(list_depth, ["live-token", "second"])
            echoed = redact_secret_like_values(stored)  # type: ignore[arg-type]

            assert restore_redacted_values(echoed, stored) == stored, f"list at depth {list_depth}"  # type: ignore[arg-type]


class TestRestoreRedactedValues:
    def test_the_mask_echoed_back_keeps_the_stored_value(self) -> None:
        stored = {"region_name": "us-east-1", "aws_secret_access_key": "wJalrXUtnFEMI"}
        submitted = {"region_name": "eu-west-1", "aws_secret_access_key": REDACTED_VALUE}

        assert restore_redacted_values(submitted, stored) == {
            "region_name": "eu-west-1",
            "aws_secret_access_key": "wJalrXUtnFEMI",
        }

    def test_a_real_new_value_replaces_the_stored_one(self) -> None:
        stored = {"aws_secret_access_key": "old"}
        assert restore_redacted_values({"aws_secret_access_key": "new"}, stored) == {"aws_secret_access_key": "new"}

    def test_a_dropped_entry_stays_dropped(self) -> None:
        # The caller is submitting the whole object, so an entry it left out is a
        # removal and not something to put back.
        assert restore_redacted_values({"region_name": "us-east-1"}, {"api_key": "live"}) == {
            "region_name": "us-east-1"
        }

    def test_the_mask_on_a_key_that_is_not_stored_is_taken_literally(self) -> None:
        # Nothing to restore, so there is no stored value to prefer; storing the
        # mask is the only answer available and beats dropping the entry.
        assert restore_redacted_values({"api_key": REDACTED_VALUE}, None) == {"api_key": REDACTED_VALUE}


class TestSerializers:
    def test_search_tool_credential_masks_its_options(self) -> None:
        row = SearchToolCredential(name="searxng", provider="searxng", created_at=datetime.now(UTC))
        options = {"engines": "google", "secondary_api_key": "live-key"}

        assert row.to_public_dict(options)["options"] == {"engines": "google", "secondary_api_key": REDACTED_VALUE}

    def test_no_settings_still_serializes_as_an_object(self) -> None:
        # The response type is a dict, so masking must not turn "no options" into null.
        row = SearchToolCredential(name="searxng", provider="searxng", created_at=datetime.now(UTC))
        assert row.to_public_dict(None)["options"] == {}
        assert row.to_public_dict({})["options"] == {}

    def test_organization_guardrail_masks_its_validate_kwargs(self) -> None:
        row = OrganizationGuardrail(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            profile="patronus",
            mode="block",
            on_unavailable="block",
            enabled=True,
            applies_to_all_workspaces=True,
            applies_to_memory=True,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        public = OrganizationGuardrailPublic.from_model(
            row, validate_kwargs={"threshold": 0.8, "patronus_api_key": "live-key"}, workspace_ids=[]
        )

        assert public.validate_kwargs == {"threshold": 0.8, "patronus_api_key": REDACTED_VALUE}

    def test_organization_guardrail_with_no_validate_kwargs_stays_null(self) -> None:
        # Null is what the API stores for "no kwargs", so masking must not turn
        # it into an object.
        row = OrganizationGuardrail(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            profile="prompt-injection",
            mode="monitor",
            on_unavailable="block",
            enabled=True,
            applies_to_all_workspaces=True,
            applies_to_memory=True,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        public = OrganizationGuardrailPublic.from_model(row, validate_kwargs=None, workspace_ids=[])
        assert public.validate_kwargs is None


@pytest.mark.parametrize(
    ("stored", "submitted", "sealed", "unsafe"),
    [
        # Read back: whatever was sent can be restored against it.
        ({"token": "t"}, {"token": REDACTED_VALUE}, True, False),
        # Nothing stored and no mask sent: a plain write.
        (None, {"region": "us"}, False, False),
        (None, None, False, False),
        # A mask with nothing read back would be stored as the value.
        (None, {"token": REDACTED_VALUE}, False, True),
        # Ciphertext no key opens would be dropped by the write.
        (None, {"region": "us"}, True, True),
    ],
)
def test_restore_is_unsafe_only_where_nothing_was_read_back(
    stored: dict[str, str] | None, submitted: dict[str, str] | None, sealed: bool, unsafe: bool
) -> None:
    assert restore_is_unsafe(stored, submitted, sealed=sealed) is unsafe


@pytest.mark.parametrize(
    ("before", "after", "changes"),
    [
        # A null argument is no argument: it names nothing, and a form leaves a blank one out.
        ({"policy": "p", "documents": None, "api_key": "***"}, {"policy": "p", "api_key": "***"}, False),
        ({"policy": "p", "api_key": "***"}, {"policy": "p", "documents": None, "api_key": "***"}, False),
        # A number or a switch names no destination.
        ({"threshold": 0.5, "api_key": "***"}, {"threshold": 0.9, "api_key": "***"}, False),
        # Text, added or changed, can be one.
        ({"api_key": "***"}, {"api_key": "***", "api_base": "https://elsewhere.example"}, True),
        ({"api_base": None, "api_key": "***"}, {"api_base": "https://elsewhere.example", "api_key": "***"}, True),
        ({"policy": "p", "api_key": "***"}, {"policy": "q", "api_key": "***"}, True),
        ({"policy": "p", "api_key": "***"}, {"api_key": "***"}, True),
    ],
)
def test_changes_beside_secrets_reads_a_null_argument_as_none(
    before: dict[str, object], after: dict[str, object], changes: bool
) -> None:
    assert changes_beside_secrets(before, after) is changes
