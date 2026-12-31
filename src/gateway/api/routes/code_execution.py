import asyncio
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps import (
    BillingPortDep,
    CodeExecutionEnvironmentServiceDep,
    CodeExecutionPortDep,
    OptionalFileServiceDep,
    UnitOfWorkDep,
    WorkspaceCodeExecutionPoliciesDep,
    build_sandbox_container_registry,
    build_sandbox_file_bridge,
    get_budget_service,
    get_config,
    get_db,
    get_log_writer,
    verify_api_key_or_master_key,
    verify_catalog_reader,
)
from gateway.api.key_scopes import key_scope, may_read_files
from gateway.api.request_id import set_request_id
from gateway.api.routes._helpers import DIRECT_TOOL_COST_HEADERS
from gateway.api.routes._passthrough import resolve_passthrough_user_id
from gateway.api.routes._pipeline import (
    SANDBOX_UNAVAILABLE_DETAIL,
    SANDBOX_UNREACHABLE_DETAIL,
    _elapsed_ms,
    log_gateway_rejection,
    throttle_early_rejection,
)
from gateway.core.config import COST_USD_HEADER, END_USER_BUDGET_HEADER, PRICING_SOURCE_HEADER, GatewayConfig
from gateway.core.database import release_session
from gateway.core.error_codes import PRICING_REQUIRED, error_code_of, error_headers, error_reason_of
from gateway.core.metered_pricing import quantize_cost
from gateway.core.run_to_completion import run_to_completion
from gateway.exceptions import TenancyError
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.budget_exceptions import EndUserBudgetWithoutEndUserError
from gateway.inflight import track_request
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.tools import SandboxProvider
from gateway.models.usage import UsageLog
from gateway.ports.billing_port import FUNDS_CHECK_UNAVAILABLE_DETAIL, InsufficientFundsError, ToolUse
from gateway.ports.code_execution_port import (
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.rate_limit import admit_rate_limit_rules, check_rate_limit, rate_limit_headers
from gateway.schemas.tools import (
    CodeExecuteRequest,
    CodeExecuteResponse,
    CodeExecutionEnvironmentList,
    CodeExecutionOutputFile,
)
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE
from gateway.services.api_keys import names_end_user
from gateway.services.budgets import (
    BudgetScopeRequest,
    BudgetService,
    ReservationHandle,
    reconcile_reservation,
    refund_reservation,
    reserve_budget,
)
from gateway.services.code_execution import ContainerLease, SandboxContainerRegistry
from gateway.services.files import FileScope
from gateway.services.inference import DeploymentCharge, admit_deployment_paid, describe_port_error
from gateway.services.log_writer import LogWriter
from gateway.services.pricing import ToolRate
from gateway.services.pricing_service import resolve_tool_rate
from gateway.services.sandbox_backend import (
    CODE_EXECUTION_TOOL_NAME,
    DEFAULT_EXEC_TIMEOUT_S,
    SandboxBackend,
    code_execution_rate_keys,
)
from gateway.services.tools import (
    CONTAINER_GONE_DETAIL_TEMPLATE,
    SANDBOX_KEY_ENV,
    AdmittedCodeExecution,
    Tool,
    declare_code_execution,
    sandbox_api_key,
    unfunded_tool_detail,
    unpriced_tool_detail,
)
from gateway.services.workspace_scope import organization_for_key_id, workspace_for_key_id
from gateway.types.key_scope import KeyScope
from gateway.types.tool_charges import GATEWAY_TOOL_PRICING_PROVIDER, gateway_tool_pricing_key

router = APIRouter(prefix="/code", tags=["code-execution"])
catalog_router = APIRouter(prefix="/code", tags=["code-execution"], dependencies=[Depends(verify_catalog_reader)])

CODE_EXECUTE_ENDPOINT = "/v1/code/execute"
SANDBOX_NOT_CONFIGURED_DETAIL = "code execution is not available: no sandbox is configured on this gateway"
_LANGUAGE = "python"
SANDBOX_RUNS_NO_PYTHON_DETAIL = "code execution is not available: this gateway's sandbox does not run Python"
FILES_NOT_ENABLED_DETAIL = "file_ids needs the Files API, which this gateway has turned off"
FILE_NOT_FOUND_DETAIL_TEMPLATE = "File '{file_id}' was not found"
_DECLARATION: list[dict[str, Any]] = [{"type": "otari_code_execution"}]
_PRICING_KEY = gateway_tool_pricing_key(CODE_EXECUTION_TOOL_NAME)


@router.post(
    "/execute",
    responses={200: {"headers": DIRECT_TOOL_COST_HEADERS}},
    openapi_extra=key_scope(KeyScope.CODE_EXECUTE),
)
async def execute_code(
    raw_request: Request,
    response: Response,
    request: CodeExecuteRequest,
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_api_key_or_master_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    log_writer: Annotated[LogWriter, Depends(get_log_writer)],
    budget_service: Annotated[BudgetService, Depends(get_budget_service)],
    policies: WorkspaceCodeExecutionPoliciesDep,
    port: CodeExecutionPortDep,
    files: OptionalFileServiceDep,
    billing: BillingPortDep,
) -> CodeExecuteResponse:
    """Run code in the gateway's sandbox and return its output.

    The run is admitted as an ``otari_code_execution`` call is: a workspace whose
    code execution policy is off is refused, and its execution ceiling and pinned
    image apply. ``environment`` names one of the environments
    ``GET /api/v1/code/environments`` lists. The run is priced under
    ``otari:code_execution:<environment>``, else ``otari:code_execution``, and
    reserved against the caller's budgets. ``file_ids`` puts uploads in the working directory, and
    each file the code writes comes back with a ``file_id``. ``container: "auto"``
    holds the sandbox after the run and names it in ``Otari-Container-Id``;
    sending that id back runs in the same sandbox, with its files and
    interpreter state. A priced run answers with its settled cost in
    ``Otari-Cost-USD`` and the rate's source in ``Otari-Pricing-Source``.

    Authentication modes:
    - Master key: the ``user`` field is required and may name any existing user.
    - API key: usage and spend bind to the key's own user. A ``user`` field
      naming a different user is rejected with 403 (or ignored, when the key's
      own ``reject_user_mismatch`` is false, or the deployment-wide setting is
      disabled and the key does not override it); it is never billed to that
      user.
    - Service key: a ``user`` field names one of the key owner's end users,
      created on first use on the budget ``Otari-End-User-Budget`` names (or
      the key's default), and is billed and rate limited as that end user.
    """
    started_at = time.monotonic()
    request_id = str(uuid.uuid4())
    set_request_id(raw_request, response, request_id)
    api_key, _ = auth_result
    api_key_id = api_key.id if api_key else None
    budget_exempt = api_key is not None and api_key.exclude_from_budget

    if api_key is not None and request.user and names_end_user(api_key, request.user):
        rate_limit_info = await check_rate_limit(raw_request, str(api_key.user_id))
        end_user = await budget_service.resolve_end_user(
            api_key=api_key,
            external_id=request.user,
            requested_budget_id=raw_request.headers.get(END_USER_BUDGET_HEADER) or None,
        )
        user_id = end_user.user_id
        if end_user.budget_id is not None:
            response.headers[END_USER_BUDGET_HEADER] = end_user.budget_id
    elif raw_request.headers.get(END_USER_BUDGET_HEADER):
        raise EndUserBudgetWithoutEndUserError()
    else:
        try:
            user_id = resolve_passthrough_user_id(
                auth_result, request.user, reject_mismatch=config.reject_user_mismatch
            )
        except HTTPException as exc:
            if (
                exc.status_code == status.HTTP_403_FORBIDDEN
                and api_key is not None
                and not await throttle_early_rejection(raw_request, str(api_key.user_id))
            ):
                await log_gateway_rejection(
                    db=db,
                    log_writer=log_writer,
                    api_key_id=api_key_id,
                    user_id=api_key.user_id,
                    model=CODE_EXECUTION_TOOL_NAME,
                    provider=GATEWAY_TOOL_PRICING_PROVIDER,
                    endpoint=CODE_EXECUTE_ENDPOINT,
                    detail=str(exc.detail),
                    status_code=exc.status_code,
                    started_at=started_at,
                    request_id=request_id,
                    error_code=error_code_of(exc.headers),
                )
            raise
        rate_limit_info = await check_rate_limit(raw_request, user_id)

    async def refuse(detail: str, status_code: int, headers: dict[str, str] | None = None) -> HTTPException:
        await log_gateway_rejection(
            db=db,
            log_writer=log_writer,
            api_key_id=api_key_id,
            user_id=user_id,
            model=CODE_EXECUTION_TOOL_NAME,
            provider=GATEWAY_TOOL_PRICING_PROVIDER,
            endpoint=CODE_EXECUTE_ENDPOINT,
            detail=detail,
            status_code=status_code,
            started_at=started_at,
            request_id=request_id,
            error_code=error_code_of(headers),
            error_reason=error_reason_of(headers),
        )
        return HTTPException(status_code=status_code, detail=detail, headers=headers)

    if port is None:
        raise await refuse(SANDBOX_NOT_CONFIGURED_DETAIL, status.HTTP_400_BAD_REQUEST)
    provider = config.effective_sandbox_provider()
    if provider is not SandboxProvider.PROTOCOL and sandbox_api_key(provider) is None:
        # A hosted provider with no key would reach the adapter and come back as a 502 talking about
        # a sandbox URL.
        raise await refuse(
            f"code execution is not available: sandbox_provider '{provider.value}' has no key. "
            f"Set {SANDBOX_KEY_ENV[provider]} or store one on the Tools page.",
            status.HTTP_400_BAD_REQUEST,
        )
    if _LANGUAGE not in port.languages:
        raise await refuse(SANDBOX_RUNS_NO_PYTHON_DETAIL, status.HTTP_400_BAD_REQUEST)

    workspace_id = await workspace_for_key_id(db, api_key_id)
    file_bridge = build_sandbox_file_bridge(
        raw_request=raw_request,
        config=config,
        uow=uow,
        user_id=user_id,
        workspace_id=workspace_id,
        inputs=[],
    )
    if request.file_ids:
        if api_key is not None and KeyScope.FILES_READ not in api_key.scopes:
            missing = KeyScopeMissingError(KeyScope.FILES_READ, "staging stored files")
            raise await refuse(missing.message, status.HTTP_403_FORBIDDEN, missing.headers)
        if file_bridge is None or files is None:
            raise await refuse(FILES_NOT_ENABLED_DETAIL, status.HTTP_400_BAD_REQUEST)
        scope = FileScope(user_id, None if api_key is None else workspace_id)
        for file_id in dict.fromkeys(request.file_ids):
            staged = await files.staged_upload(file_id, scope)
            if staged is None:
                raise await refuse(FILE_NOT_FOUND_DETAIL_TEMPLATE.format(file_id=file_id), status.HTTP_400_BAD_REQUEST)
            taken = {existing.filename for existing in file_bridge.inputs}
            file_bridge.inputs.append(staged.named_for_sandbox(taken))

    claimed: ContainerLease | None = None
    containers: SandboxContainerRegistry | None = None
    reservation: ReservationHandle | None = None
    rate: ToolRate | None = None
    funding: DeploymentCharge | None = None
    backend: SandboxBackend | None = None
    unit_rate = Decimal(0)
    closed = False

    def usage_row(**outcome: Any) -> UsageLog:
        return UsageLog(
            id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            api_key_id=api_key_id,
            user_id=user_id,
            timestamp=datetime.now(UTC),
            model=CODE_EXECUTION_TOOL_NAME,
            provider=GATEWAY_TOOL_PRICING_PROVIDER,
            endpoint=CODE_EXECUTE_ENDPOINT,
            latency_ms=_elapsed_ms(started_at),
            counts_toward_budget=not budget_exempt,
            deployment_paid=funding is not None,
            request_group_id=request_id,
            **outcome,
        )

    async def give_back_claim() -> None:
        if claimed is None or containers is None:
            return
        try:
            await containers.release(claimed)
        except Exception:  # noqa: BLE001 - the claim expires on its own either way
            logger.warning("could not release container claim %s", claimed.container_id, exc_info=True)

    async def settle_charge(cost: Decimal) -> None:
        assert reservation is not None
        if funding is not None:
            await funding.settle(
                cost,
                tools={_PRICING_KEY: ToolUse(calls=1, amount=cost)},
                model=CODE_EXECUTION_TOOL_NAME,
                description=_PRICING_KEY,
                expects_cost=False,
                savepoint=db.begin_nested,
                key=request_id,
            )
        await reconcile_reservation(db, reservation, cost)

    async def write_and_settle() -> None:
        cost = quantize_cost(unit_rate)
        await log_writer.put(
            usage_row(
                status="success",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost=cost,
                billing_meters=_tool_meters(billed=1, errors=0, unit_rate=unit_rate if rate is not None else None),
            )
        )
        try:
            await settle_charge(cost)
        except Exception as exc:
            # The command ran, so it is settled again rather than given back; a commit that landed
            # before raising makes the second land nothing.
            logger.error(
                "Settling a direct code execution failed (%s); settling it again: request_id=%s",
                describe_port_error(exc),
                request_id,
            )
            await uow.abandon()
            await settle_charge(cost)

    async def charge_run() -> None:
        """A run whose charge cannot be saved gives its hold back."""
        try:
            await write_and_settle()
        except BaseException:
            await uow.abandon()
            assert reservation is not None
            await refund_reservation(db, reservation)
            raise

    async def close_out(failure: BaseException | None) -> None:
        """Charges a cancelled run whose command finished and gives back the hold of any other, once."""
        nonlocal closed
        if closed:
            return
        closed = True
        if failure is not None and not isinstance(failure, HTTPException):
            await uow.abandon()
        try:
            # A caller answered with an error gets no result, so only a cancelled run is charged.
            if backend is not None and backend.ran and isinstance(failure, asyncio.CancelledError):
                await charge_run()
            elif reservation is not None:
                try:
                    if isinstance(failure, SandboxNotReachableError):
                        await log_writer.put(
                            usage_row(
                                status="error",
                                error_message=type(failure).__name__,
                                status_code=_sandbox_failure(failure, claimed).status_code,
                                billing_meters=_tool_meters(billed=0, errors=1),
                            )
                        )
                finally:
                    await refund_reservation(db, reservation)
        except BaseException:
            # A failed statement leaves the session unusable for the claim's release.
            await uow.abandon()
            raise
        finally:
            if isinstance(failure, SandboxSessionGoneError) and claimed is not None and containers is not None:
                try:
                    await containers.forget(claimed.container_id)
                except Exception:  # noqa: BLE001 - the next resume refuses it anyway
                    logger.warning("could not drop gone container %s", claimed.container_id, exc_info=True)
            else:
                # A session that never opened never reached the backend's exit, which is what gives a claim back.
                await give_back_claim()

    async def refused_after_reservation(
        detail: str, status_code: int, headers: dict[str, str] | None = None
    ) -> HTTPException:
        await run_to_completion(close_out(None))
        return await refuse(detail, status_code, headers)

    try:
        try:
            declared = await declare_code_execution(
                _DECLARATION,
                container_id=request.container,
                code_execution_header=None,
                config=config,
                resolve_policy=lambda: policies.for_request(workspace_id),
                container_registry=build_sandbox_container_registry(
                    config=config,
                    uow=uow,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    port=port,
                    may_read_stored_files=may_read_files(api_key),
                ),
            )

            async def claim() -> AdmittedCodeExecution:
                nonlocal claimed, containers
                admitted = await declared.admit(claimed=False, beside_sandbox=False, environment=request.environment)
                claimed, containers = admitted.container_lease, admitted.containers
                return admitted

            # Runs whole, so a cancellation cannot lose the claim it took.
            admitted = await run_to_completion(claim())
        except TenancyError as exc:
            headers = exc.headers if isinstance(exc, KeyScopeMissingError) else None
            raise await refuse(exc.message, exc.status_code, headers) from exc

        organization_id = await organization_for_key_id(db, api_key_id)
        rate = await resolve_tool_rate(
            db, code_execution_rate_keys(admitted.session_image), deployment_paid=True, organization_id=organization_id
        )
        unit_rate = rate.unit_rate if rate is not None else unit_rate
        rate_limit_grant = await admit_rate_limit_rules(
            raw_request,
            key_id=api_key_id,
            user_id=user_id,
            estimated_tokens=0,
            budget_limits=None
            if budget_exempt
            else await budget_service.minute_limits(user_id, strategy=config.budget_strategy),
        )
        if rate_limit_grant is not None:
            await rate_limit_grant.admit_model(GATEWAY_TOOL_PRICING_PROVIDER, CODE_EXECUTION_TOOL_NAME)

        async def reserve() -> None:
            nonlocal reservation
            reservation = await reserve_budget(
                db,
                user_id,
                unit_rate,
                # Not a model: model only drives reserve_budget's free-model shortcut.
                model=None,
                strategy=config.budget_strategy,
                counts_toward_budget=not budget_exempt,
                scope=BudgetScopeRequest(api_key=api_key),
            )

        try:
            await run_to_completion(reserve())
        except HTTPException as exc:
            # An unknown user's 404 cannot satisfy usage_logs.user_id's foreign key.
            if exc.status_code != status.HTTP_404_NOT_FOUND:
                await refuse(str(exc.detail), exc.status_code, dict(exc.headers) if exc.headers else None)
            raise

        if rate is None and config.require_pricing and not budget_exempt:
            raise await refused_after_reservation(
                unpriced_tool_detail(CODE_EXECUTION_TOOL_NAME),
                status.HTTP_402_PAYMENT_REQUIRED,
                error_headers(PRICING_REQUIRED),
            )
        try:
            funding = await admit_deployment_paid(
                billing,
                deployment_paid=True,
                billed=None,
                organization_id=organization_id,
                api_key_id=api_key_id,
                user_id=user_id,
                request_id=request_id,
                tools=frozenset({_PRICING_KEY}),
            )
        except InsufficientFundsError as exc:
            raise await refused_after_reservation(
                unfunded_tool_detail([Tool.CODE_EXECUTION], exc.public_message, declared=False),
                status.HTTP_402_PAYMENT_REQUIRED,
                exc.refusal_headers(),
            ) from exc
        except Exception as exc:
            logger.error(
                "BillingPort failed to admit a direct code execution: organization=%s request_id=%s: %s",
                organization_id,
                request_id,
                describe_port_error(exc),
            )
            await release_session(db)
            raise await refused_after_reservation(
                FUNDS_CHECK_UNAVAILABLE_DETAIL, status.HTTP_503_SERVICE_UNAVAILABLE
            ) from exc

        track_request(
            raw_request,
            endpoint=CODE_EXECUTE_ENDPOINT,
            model=CODE_EXECUTION_TOOL_NAME,
            provider=GATEWAY_TOOL_PRICING_PROVIDER,
            user_id=user_id,
            api_key_id=api_key_id,
        )
        if not await release_session(db) and funding is not None:
            logger.error("Could not commit a deployment-paid code execution admission: request_id=%s", request_id)
            raise await refused_after_reservation(FUNDS_CHECK_UNAVAILABLE_DETAIL, status.HTTP_503_SERVICE_UNAVAILABLE)

        backend = SandboxBackend(
            port=port,
            timeout_s=min(
                DEFAULT_EXEC_TIMEOUT_S,
                float(admitted.exec_timeout_s or DEFAULT_EXEC_TIMEOUT_S),
                float(request.timeout_seconds or DEFAULT_EXEC_TIMEOUT_S),
            ),
            image=admitted.session_image,
            allowed_tools=admitted.allowed_tools,
            files=file_bridge,
            container=claimed,
            containers=containers,
        )
        async with backend:
            await backend.call_tool(CODE_EXECUTION_TOOL_NAME, {"language": _LANGUAGE, "code": request.code})
            execution = backend.take_executions()[-1]

        assert execution.result is not None
        closed = True
        # The command has run, so a cancellation waits for its row and charge.
        await run_to_completion(charge_run())
    except BaseException as exc:
        try:
            await run_to_completion(close_out(exc))
        except Exception as cleanup:
            # What ended the run is raised, not the failure to clean up after it.
            logger.error(
                "Could not settle a failed direct code execution: request_id=%s: %s",
                request_id,
                describe_port_error(cleanup),
            )
        if isinstance(exc, SandboxNotReachableError):
            logger.error("Direct code execution failed on %s: %s", port.label, exc)
            raise _sandbox_failure(exc, claimed) from exc
        raise

    cost = quantize_cost(unit_rate)
    if rate is not None:
        response.headers[COST_USD_HEADER] = f"{cost:.6f}"
        response.headers[PRICING_SOURCE_HEADER] = rate.source
    if backend.lease is not None:
        response.headers["Otari-Container-Id"] = backend.lease.container_id
        response.headers["Otari-Container-Expires-At"] = backend.lease.expires_at.isoformat()
    if rate_limit_info:
        for header, value in rate_limit_headers(rate_limit_info).items():
            response.headers[header] = value
    content = execution.result.content
    return CodeExecuteResponse(
        stdout=content.stdout,
        stderr=content.stderr,
        return_code=content.return_code,
        files=[
            CodeExecutionOutputFile(file_id=file_id, filename=filename)
            for filename, file_id in execution.file_ids.items()
        ],
    )


@catalog_router.get("/environments", openapi_extra=key_scope(None))
async def list_code_execution_environments(
    auth_result: Annotated[tuple[APIKey | None, bool], Depends(verify_catalog_reader)],
    environments: CodeExecutionEnvironmentServiceDep,
    skip: Annotated[int, Query(ge=0, description="Number of environments to skip")] = 0,
    limit: Annotated[int, Query(ge=1, le=1000, description="Maximum number of environments to return")] = 100,
) -> CodeExecutionEnvironmentList:
    """List the sandbox environments the caller's workspace may run code in, with their prices.

    The code execution counterpart of ``GET /api/v1/models``: each environment's
    ``name``, which ``POST /api/v1/code/execute`` takes as ``environment``, a
    ``label`` and ``description``, ``price_per_run`` for the caller's
    organization, and whether it is the ``default`` a run that names none gets.
    A workspace whose code execution policy is off lists none, and one that
    pins an environment lists that one alone. A gateway with no sandbox lists
    none, as does one that names no image, whose runs go to the backend's own
    default. A master key or a dashboard session belongs to no single workspace,
    so it gets the deployment's whole list at the deployment's prices.
    ``skip`` and ``limit`` page the list in the operator's order.
    """
    api_key, _ = auth_result
    return await environments.list_offered(api_key.id if api_key else None, skip=skip, limit=limit)


def _tool_meters(*, billed: int, errors: int, unit_rate: Decimal | None = None) -> dict[str, Any]:
    meter: dict[str, float] = {"billed": billed, "errors": errors}
    if unit_rate is not None:
        meter["unit_rate"] = float(unit_rate)
    return {TOOL_METER_NAMESPACE: {CODE_EXECUTION_TOOL_NAME: meter}}


def _sandbox_failure(exc: SandboxNotReachableError, claimed: ContainerLease | None) -> HTTPException:
    if isinstance(exc, SandboxSessionGoneError) and claimed is not None:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=CONTAINER_GONE_DETAIL_TEMPLATE.format(container_id=claimed.container_id),
        )
    if isinstance(exc, SandboxUnavailableError):
        headers = {"Retry-After": exc.retry_after} if exc.retry_after is not None else None
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=SANDBOX_UNAVAILABLE_DETAIL, headers=headers
        )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=SANDBOX_UNREACHABLE_DETAIL)
