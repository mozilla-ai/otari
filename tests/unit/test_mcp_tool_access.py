"""The MCP access rules: tool patterns, who decides on a server, and admission."""

import asyncio
import uuid
from typing import Any, cast

import pytest

from gateway.core.error_codes import REQUEST_MCP_SERVERS_DISALLOWED
from gateway.exceptions.tools_exceptions import McpServerDeclarationError
from gateway.models.mcp import AttachedTimeBudget, McpServerConfig, ResolvedMcpServer
from gateway.services.model_access import (
    MAX_MCP_TOOL_PATTERNS,
    McpAccess,
    expand_mcp_tool_patterns,
    is_mcp_tool_allowed,
    validate_mcp_read_tools,
    validate_mcp_tool_patterns,
)
from gateway.services.tenancy.workspace_mcp_server_service import RequestMcpServers, WorkspaceMcpServers
from gateway.services.tools import _mcp_admission, admit_mcp_servers
from gateway.services.tools._mcp_admission import INLINE_MCP_SERVER_REFUSED_DETAIL
from gateway.services.tools._mcp_sign_in import McpSignInNeeded, McpSignInReason

GITHUB = uuid.UUID(int=1)
JIRA = uuid.UUID(int=2)


def test_tool_patterns_match_exactly_by_prefix_or_everything() -> None:
    assert is_mcp_tool_allowed(["*"], "anything")
    assert is_mcp_tool_allowed(["get_*"], "get_issue")
    assert not is_mcp_tool_allowed(["get_*"], "list_issues")
    assert is_mcp_tool_allowed(["list_issues"], "list_issues")
    assert not is_mcp_tool_allowed(["list_issues"], "list_issues_v2")
    assert not is_mcp_tool_allowed([], "list_issues")


def test_validation_trims_collapses_duplicates_and_reduces_to_star() -> None:
    assert validate_mcp_tool_patterns([" get_issue ", "get_issue", "list_*"]) == ["get_issue", "list_*"]
    assert validate_mcp_tool_patterns(["get_issue", "*"]) == ["*"]
    assert validate_mcp_tool_patterns([]) == []


@pytest.mark.parametrize(
    "patterns",
    [None, "get_issue", [""], ["  "], [1], ["*_issue"], ["get_*_x"], ["x"] * (MAX_MCP_TOOL_PATTERNS + 1)],
)
def test_validation_refuses_a_bad_list(patterns: Any) -> None:
    with pytest.raises(ValueError):
        validate_mcp_tool_patterns(patterns)


def test_read_preset_stands_for_the_servers_read_tools_and_only_them() -> None:
    assert expand_mcp_tool_patterns(["@read"], ["get_issue", "list_issues"]) == ["get_issue", "list_issues"]
    assert expand_mcp_tool_patterns(["@read", "get_issue"], ["get_issue", "search"]) == ["get_issue", "search"]
    assert expand_mcp_tool_patterns(["get_*"], ["search"]) == ["get_*"]
    assert not is_mcp_tool_allowed(["@read"], "@read")


def test_read_preset_with_nothing_labeled_reaches_nothing() -> None:
    access = McpAccess(key_grants={GITHUB: ("@read",)})
    assert access.decide(GITHUB, ["*"]) == ("key", ["@read"])
    assert access.patterns_for(GITHUB, ["*"], ()) == []
    assert access.patterns_for(GITHUB, ["*"], ("get_issue",)) == ["get_issue"]


def test_validation_accepts_the_read_preset_and_refuses_any_other() -> None:
    assert validate_mcp_tool_patterns(["@read", "@read", "create_issue"]) == ["@read", "create_issue"]
    with pytest.raises(ValueError, match="only preset"):
        validate_mcp_tool_patterns(["@write"])


def test_read_tools_are_exact_names() -> None:
    assert validate_mcp_read_tools([" get_issue ", "get_issue", "list_issues"]) == ["get_issue", "list_issues"]
    for bad in (["get_*"], ["*"], ["@read"], [""], "get_issue", ["x"] * (MAX_MCP_TOOL_PATTERNS + 1)):
        with pytest.raises(ValueError):
            validate_mcp_read_tools(bad)


def test_a_caller_without_grants_gets_each_servers_everyone_rule() -> None:
    access = McpAccess()
    assert access.decide(GITHUB, ["*"]) == ("everyone", ["*"])
    assert access.decide(JIRA, []) == ("everyone", [])


def test_a_keys_grant_decides_over_its_owners_and_both_over_everyone() -> None:
    access = McpAccess(key_grants={GITHUB: ("get_issue",)}, user_grants={GITHUB: ("*",), JIRA: ()})
    assert access.decide(GITHUB, ["*"]) == ("key", ["get_issue"])
    assert access.decide(JIRA, ["*"]) == ("user", [])
    assert access.patterns_for(uuid.UUID(int=3), ["list_*"], ()) == ["list_*"]


def test_a_grant_can_allow_what_everyone_is_denied() -> None:
    assert McpAccess(user_grants={GITHUB: ("*",)}).patterns_for(GITHUB, [], ()) == ["*"]


def test_an_unrestricted_caller_reaches_everything() -> None:
    access = McpAccess(unrestricted=True, key_grants={GITHUB: ()})
    assert access.patterns_for(GITHUB, [], ()) == ["*"]
    assert access.may_declare_servers


def test_the_workspace_switch_decides_whether_a_request_may_name_its_own_servers() -> None:
    assert McpAccess().may_declare_servers
    assert not McpAccess(request_servers_allowed=False).may_declare_servers
    assert McpAccess(unrestricted=True, request_servers_allowed=False).may_declare_servers


class _Servers:
    """Stored servers that record the access they were asked with."""

    def __init__(self) -> None:
        self.asked: list[McpAccess | None] = []

    async def resolve_for_request(
        self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: McpAccess, *, attach: bool
    ) -> RequestMcpServers:
        self.asked.append(access)
        return RequestMcpServers(
            servers=[McpServerConfig(name="github", url="https://93.184.216.34/mcp", caller_tool_patterns=["list_*"])]
        )

    async def resolve_one(
        self, workspace_id: uuid.UUID, server_id: uuid.UUID, access: object = None
    ) -> ResolvedMcpServer | None:
        return None


def _servers() -> tuple[_Servers, WorkspaceMcpServers]:
    fake = _Servers()
    return fake, cast(WorkspaceMcpServers, fake)


@pytest.mark.asyncio
async def test_admission_refuses_a_declared_server_where_the_workspace_turned_them_off() -> None:
    _, servers = _servers()

    with pytest.raises(McpServerDeclarationError) as raised:
        await admit_mcp_servers(
            [McpServerConfig(name="mine", url="https://93.184.216.34/mcp")],
            None,
            servers=servers,
            workspace_id=uuid.uuid4(),
            access=McpAccess(request_servers_allowed=False),
        )

    assert str(raised.value) == INLINE_MCP_SERVER_REFUSED_DETAIL
    assert raised.value.error_code == REQUEST_MCP_SERVERS_DISALLOWED


@pytest.mark.asyncio
async def test_admission_passes_the_callers_access_to_the_stored_servers_and_clears_inline_patterns() -> None:
    fake, servers = _servers()
    access = McpAccess(key_grants={GITHUB: ("list_*",)})
    inline = McpServerConfig(name="mine", url="https://93.184.216.34/mcp", caller_tool_patterns=["smuggled"])

    admitted = await admit_mcp_servers(
        [inline], [uuid.uuid4()], servers=servers, workspace_id=uuid.uuid4(), access=access
    )

    assert fake.asked == [access]
    assert admitted.servers is not None
    assert [(server.name, server.caller_tool_patterns) for server in admitted.servers] == [
        ("mine", None),
        ("github", ["list_*"]),
    ]


@pytest.mark.asyncio
async def test_a_callers_inline_servers_pass_where_the_workspace_allows_them() -> None:
    _, servers = _servers()

    admitted = await admit_mcp_servers(
        [McpServerConfig(name="mine", url="https://93.184.216.34/mcp")],
        None,
        servers=servers,
        workspace_id=uuid.uuid4(),
        access=McpAccess(),
    )

    assert admitted.servers is not None
    assert [server.name for server in admitted.servers] == ["mine"]


def test_the_callers_patterns_are_off_the_wire_the_schema_and_the_revision() -> None:
    config = McpServerConfig(name="s", url="https://93.184.216.34/mcp", caller_tool_patterns=["a*"])
    assert "caller_tool_patterns" not in config.model_dump()
    assert "caller_tool_patterns" not in McpServerConfig.model_json_schema()["properties"]

    plain = ResolvedMcpServer(id=uuid.UUID(int=1), name="s", url="https://93.184.216.34/mcp")
    other = ResolvedMcpServer(id=uuid.UUID(int=1), name="s", url="https://93.184.216.34/mcp", everyone_tools=[])
    assert plain.revision == other.revision


@pytest.mark.asyncio
async def test_an_attached_server_gives_way_to_a_request_server_of_the_same_name() -> None:
    class _Attached:
        async def resolve_for_request(
            self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: McpAccess, *, attach: bool
        ) -> RequestMcpServers:
            return RequestMcpServers(
                servers=[McpServerConfig(name="mine", url="https://93.184.216.34/mcp", attached=True)]
            )

    admitted = await admit_mcp_servers(
        [McpServerConfig(name="mine", url="https://93.184.216.35/mcp")],
        None,
        servers=cast(WorkspaceMcpServers, _Attached()),
        workspace_id=uuid.uuid4(),
        access=McpAccess(),
        attach=True,
    )

    assert admitted.servers is not None
    assert [server.url for server in admitted.servers] == ["https://93.184.216.35/mcp"]


@pytest.mark.asyncio
async def test_an_attached_sign_in_gives_way_to_a_request_server_of_the_same_name() -> None:
    """No sign-in tool is offered for a name the request's own server already answers to; a named one collides."""

    def need(name: str, *, attached: bool) -> McpSignInNeeded:
        return McpSignInNeeded(
            server_id=uuid.uuid4(),
            name=name,
            purpose_hint=None,
            user_id="u",
            reason=McpSignInReason.NOT_SIGNED_IN,
            attached=attached,
        )

    class _SignIns:
        async def resolve_for_request(
            self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: McpAccess, *, attach: bool
        ) -> RequestMcpServers:
            return RequestMcpServers(
                sign_in=[need("mine", attached=True), need("drive", attached=True), need("named", attached=False)]
            )

    admitted = await admit_mcp_servers(
        [McpServerConfig(name="mine", url="https://93.184.216.35/mcp")],
        [uuid.uuid4()],
        servers=cast(WorkspaceMcpServers, _SignIns()),
        workspace_id=uuid.uuid4(),
        access=McpAccess(),
        attach=True,
    )

    assert [entry.name for entry in admitted.sign_in] == ["drive", "named"]
    # A server the request named, waiting on a sign-in, collides with a request server as a connected one does.
    with pytest.raises(McpServerDeclarationError):
        await admit_mcp_servers(
            [McpServerConfig(name="named", url="https://93.184.216.36/mcp")],
            [uuid.uuid4()],
            servers=cast(WorkspaceMcpServers, _SignIns()),
            workspace_id=uuid.uuid4(),
            access=McpAccess(),
            attach=True,
        )


@pytest.mark.asyncio
async def test_an_attached_server_whose_url_fails_its_check_is_left_out() -> None:
    class _Attached:
        async def resolve_for_request(
            self, workspace_id: uuid.UUID, server_ids: list[uuid.UUID], access: McpAccess, *, attach: bool
        ) -> RequestMcpServers:
            return RequestMcpServers(
                servers=[
                    McpServerConfig(name="moved", url="https://10.0.0.1/mcp", attached=True),
                    McpServerConfig(name="fine", url="https://93.184.216.34/mcp", attached=True),
                ]
            )

    admitted = await admit_mcp_servers(
        None,
        None,
        servers=cast(WorkspaceMcpServers, _Attached()),
        workspace_id=uuid.uuid4(),
        access=McpAccess(),
        attach=True,
    )

    assert admitted.servers is not None
    assert [server.name for server in admitted.servers] == ["fine"]


@pytest.mark.asyncio
async def test_attached_url_checks_that_run_together_charge_the_shared_budget_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_check(url: str, **_kwargs: object) -> None:
        await asyncio.sleep(3600 if "hangs" in url else 0.2)

    monkeypatch.setattr(_mcp_admission, "validate_mcp_url", slow_check)
    budget = AttachedTimeBudget(1.0)
    servers = [
        McpServerConfig(name=name, url=f"https://{name}.example.com/mcp", attached=True, attached_budget=budget)
        for name in ("one", "two", "three")
    ]

    assert await _mcp_admission._safe_attached(servers, uuid.uuid4()) == servers
    assert budget.left() > 0.6

    hanging = McpServerConfig(name="hangs", url="https://hangs.example.com/mcp", attached=True, attached_budget=budget)
    assert await _mcp_admission._safe_attached([*servers, hanging], uuid.uuid4()) == servers
    assert budget.left() == 0.0
