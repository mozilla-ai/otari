"""Code execution, as the tool registry lists it."""

from gateway.core.config import GatewayConfig
from gateway.models.tools import SandboxProvider
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME
from gateway.services.tools import _code_execution_chat, _code_execution_messages, _code_execution_responses
from gateway.services.tools._builtin_tool import BuiltinTool
from gateway.services.tools._code_execution_declarations import declares_code_execution, provider_runs_code_natively
from gateway.services.tools._native import Dialect
from gateway.services.tools._sandbox_credential import sandbox_api_key
from gateway.types.key_scope import KeyScope


def sandbox_ready(config: GatewayConfig) -> bool:
    """Whether this deployment can lease a sandbox now.

    A hosted provider is selected, not configured: without its key every lease
    is refused, so the tool is reported unavailable instead of failing per call.
    The key is read from the same cache a request uses, so storing one on the
    Tools page turns the tool on without a restart.
    """
    if not config.sandbox_configured():
        return False
    provider = config.effective_sandbox_provider()
    return provider is SandboxProvider.PROTOCOL or sandbox_api_key(provider) is not None


TOOL = BuiltinTool(
    name=CODE_EXECUTION_TOOL_NAME,
    configured=sandbox_ready,
    declares=declares_code_execution,
    key_scope=KeyScope.CODE_EXECUTE,
    runs_natively=provider_runs_code_natively,
    native={
        Dialect.CHAT: _code_execution_chat.RENDERING,
        Dialect.MESSAGES: _code_execution_messages.RENDERING,
        Dialect.RESPONSES: _code_execution_responses.RENDERING,
    },
)
