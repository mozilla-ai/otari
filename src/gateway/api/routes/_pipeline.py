"""Shared request-pipeline facade for completion-style routes."""

from __future__ import annotations

from datetime import datetime as datetime

from gateway.api.deps import (
    get_budget_service as get_budget_service,
)
from gateway.api.deps import (
    get_request_prices as get_request_prices,
)
from gateway.api.deps import (
    verify_api_key_or_master_key as verify_api_key_or_master_key,
)
from gateway.api.routes._attempt_metrics import record_attempt as record_attempt
from gateway.api.routes._attempts import walk_attempts as walk_attempts
from gateway.api.routes._pipeline_admission import (
    _ORGANIZATION_SLOT_LEASE_SEC as _ORGANIZATION_SLOT_LEASE_SEC,
)
from gateway.api.routes._pipeline_admission import (
    _ORGANIZATION_SLOT_RULE as _ORGANIZATION_SLOT_RULE,
)
from gateway.api.routes._pipeline_admission import (
    _ORGANIZATION_SLOT_WAIT_SEC as _ORGANIZATION_SLOT_WAIT_SEC,
)
from gateway.api.routes._pipeline_admission import (
    _UNUSABLE_SESSION_ERRORS as _UNUSABLE_SESSION_ERRORS,
)
from gateway.api.routes._pipeline_admission import (
    ReservationRoundGate as ReservationRoundGate,
)
from gateway.api.routes._pipeline_admission import (
    ReservationToolGate as ReservationToolGate,
)
from gateway.api.routes._pipeline_admission import (
    _admit_idempotent as _admit_idempotent,
)
from gateway.api.routes._pipeline_admission import (
    _admit_or_refuse as _admit_or_refuse,
)
from gateway.api.routes._pipeline_admission import (
    _bill_vision_side_call as _bill_vision_side_call,
)
from gateway.api.routes._pipeline_admission import (
    _budget_minute_limits as _budget_minute_limits,
)
from gateway.api.routes._pipeline_admission import (
    _ClaimUnavailableError as _ClaimUnavailableError,
)
from gateway.api.routes._pipeline_admission import (
    _compile_request_plan as _compile_request_plan,
)
from gateway.api.routes._pipeline_admission import (
    _consume_claim as _consume_claim,
)
from gateway.api.routes._pipeline_admission import (
    _declares_mcp as _declares_mcp,
)
from gateway.api.routes._pipeline_admission import (
    _discard_failed_funding_check as _discard_failed_funding_check,
)
from gateway.api.routes._pipeline_admission import (
    _first_priced_later_candidate as _first_priced_later_candidate,
)
from gateway.api.routes._pipeline_admission import (
    _funding_unavailable as _funding_unavailable,
)
from gateway.api.routes._pipeline_admission import (
    _funds_check_unavailable_candidate as _funds_check_unavailable_candidate,
)
from gateway.api.routes._pipeline_admission import (
    _grow_reservation as _grow_reservation,
)
from gateway.api.routes._pipeline_admission import (
    _hand_back_sponsorship as _hand_back_sponsorship,
)
from gateway.api.routes._pipeline_admission import (
    _hold_at_admitting_candidate as _hold_at_admitting_candidate,
)
from gateway.api.routes._pipeline_admission import (
    _hold_at_deployment_paid_rate as _hold_at_deployment_paid_rate,
)
from gateway.api.routes._pipeline_admission import (
    _hold_organization_slot as _hold_organization_slot,
)
from gateway.api.routes._pipeline_admission import (
    _hosted_candidate as _hosted_candidate,
)
from gateway.api.routes._pipeline_admission import (
    _key_oauth_client_id as _key_oauth_client_id,
)
from gateway.api.routes._pipeline_admission import (
    _key_refusal_hint as _key_refusal_hint,
)
from gateway.api.routes._pipeline_admission import (
    _missing_scope as _missing_scope,
)
from gateway.api.routes._pipeline_admission import (
    _note_origin as _note_origin,
)
from gateway.api.routes._pipeline_admission import (
    _price_of_payer as _price_of_payer,
)
from gateway.api.routes._pipeline_admission import (
    _provider_not_configured as _provider_not_configured,
)
from gateway.api.routes._pipeline_admission import (
    _record_funding_refusal as _record_funding_refusal,
)
from gateway.api.routes._pipeline_admission import (
    _refuse_if_hosted_model_switched_off as _refuse_if_hosted_model_switched_off,
)
from gateway.api.routes._pipeline_admission import (
    _refuse_if_model_unknown as _refuse_if_model_unknown,
)
from gateway.api.routes._pipeline_admission import (
    _refuse_unpriced as _refuse_unpriced,
)
from gateway.api.routes._pipeline_admission import (
    _request_price_of as _request_price_of,
)
from gateway.api.routes._pipeline_admission import (
    _require_declared_tool_scopes as _require_declared_tool_scopes,
)
from gateway.api.routes._pipeline_admission import (
    _resolve_keyed_user_id as _resolve_keyed_user_id,
)
from gateway.api.routes._pipeline_admission import (
    _serve_from_hosted_credential as _serve_from_hosted_credential,
)
from gateway.api.routes._pipeline_admission import (
    _session_trace_id as _session_trace_id,
)
from gateway.api.routes._pipeline_admission import (
    _sponsored_charge as _sponsored_charge,
)
from gateway.api.routes._pipeline_admission import (
    _sponsored_worst_case as _sponsored_worst_case,
)
from gateway.api.routes._pipeline_admission import (
    _take_sponsorship_claim as _take_sponsorship_claim,
)
from gateway.api.routes._pipeline_admission import (
    _unfunded_candidate as _unfunded_candidate,
)
from gateway.api.routes._pipeline_admission import (
    _walks_candidates as _walks_candidates,
)
from gateway.api.routes._pipeline_admission import (
    _warn_if_hosted_upstream_is_unpriced as _warn_if_hosted_upstream_is_unpriced,
)
from gateway.api.routes._pipeline_admission import (
    _with_candidate_limits as _with_candidate_limits,
)
from gateway.api.routes._pipeline_admission import (
    claim_deferred_sponsorship as claim_deferred_sponsorship,
)
from gateway.api.routes._pipeline_admission import (
    move_reservation_for_attempt as move_reservation_for_attempt,
)
from gateway.api.routes._pipeline_admission import (
    resolve_request_context as resolve_request_context,
)
from gateway.api.routes._pipeline_admission import (
    top_up_reservation_for_attempt as top_up_reservation_for_attempt,
)
from gateway.api.routes._pipeline_settlement import (
    _ABSORBED_ROW_WRITES as _ABSORBED_ROW_WRITES,
)
from gateway.api.routes._pipeline_settlement import (
    _GATEWAY_SIDE_FAILURES as _GATEWAY_SIDE_FAILURES,
)
from gateway.api.routes._pipeline_settlement import (
    _MESSAGES_DELTA_FIELDS as _MESSAGES_DELTA_FIELDS,
)
from gateway.api.routes._pipeline_settlement import (
    _RESPONSES_OUTPUT_DELTAS as _RESPONSES_OUTPUT_DELTAS,
)
from gateway.api.routes._pipeline_settlement import (
    _absorbed_rows_written as _absorbed_rows_written,
)
from gateway.api.routes._pipeline_settlement import (
    _admitted_and_prepared as _admitted_and_prepared,
)
from gateway.api.routes._pipeline_settlement import (
    _apply_tool_charges as _apply_tool_charges,
)
from gateway.api.routes._pipeline_settlement import (
    _attach_settled_cost as _attach_settled_cost,
)
from gateway.api.routes._pipeline_settlement import (
    _automatic_unhealthy as _automatic_unhealthy,
)
from gateway.api.routes._pipeline_settlement import (
    _candidate_admission as _candidate_admission,
)
from gateway.api.routes._pipeline_settlement import (
    _cost_only as _cost_only,
)
from gateway.api.routes._pipeline_settlement import (
    _discard_uncommitted as _discard_uncommitted,
)
from gateway.api.routes._pipeline_settlement import (
    _failover_kwargs as _failover_kwargs,
)
from gateway.api.routes._pipeline_settlement import (
    _failure_log as _failure_log,
)
from gateway.api.routes._pipeline_settlement import (
    _finish_failed as _finish_failed,
)
from gateway.api.routes._pipeline_settlement import (
    _handle_counts_toward_budget as _handle_counts_toward_budget,
)
from gateway.api.routes._pipeline_settlement import (
    _is_final_usage as _is_final_usage,
)
from gateway.api.routes._pipeline_settlement import (
    _log_absorbed_row as _log_absorbed_row,
)
from gateway.api.routes._pipeline_settlement import (
    _log_failure_and_refund as _log_failure_and_refund,
)
from gateway.api.routes._pipeline_settlement import (
    _missing_usage_settlement as _missing_usage_settlement,
)
from gateway.api.routes._pipeline_settlement import (
    _model_admission as _model_admission,
)
from gateway.api.routes._pipeline_settlement import (
    _prepared as _prepared,
)
from gateway.api.routes._pipeline_settlement import (
    _release_after_failure as _release_after_failure,
)
from gateway.api.routes._pipeline_settlement import (
    _settle_answer as _settle_answer,
)
from gateway.api.routes._pipeline_settlement import (
    _settled_tokens as _settled_tokens,
)
from gateway.api.routes._pipeline_settlement import (
    _streamed_text_chars as _streamed_text_chars,
)
from gateway.api.routes._pipeline_settlement import (
    _write_absorbed_row as _write_absorbed_row,
)
from gateway.api.routes._pipeline_settlement import (
    bills_per_request as bills_per_request,
)
from gateway.api.routes._pipeline_settlement import (
    build_streaming_response as build_streaming_response,
)
from gateway.api.routes._pipeline_settlement import (
    charge_deployment_paid as charge_deployment_paid,
)
from gateway.api.routes._pipeline_settlement import (
    inline_settlement as inline_settlement,
)
from gateway.api.routes._pipeline_settlement import (
    log_absorbed_attempt as log_absorbed_attempt,
)
from gateway.api.routes._pipeline_settlement import (
    log_exhausted_plan as log_exhausted_plan,
)
from gateway.api.routes._pipeline_settlement import (
    log_gateway_rejection as log_gateway_rejection,
)
from gateway.api.routes._pipeline_settlement import (
    log_skipped_attempt as log_skipped_attempt,
)
from gateway.api.routes._pipeline_settlement import (
    log_usage as log_usage,
)
from gateway.api.routes._pipeline_settlement import (
    record_usage as record_usage,
)
from gateway.api.routes._pipeline_settlement import (
    release_reservation as release_reservation,
)
from gateway.api.routes._pipeline_settlement import (
    run_non_stream as run_non_stream,
)
from gateway.api.routes._pipeline_settlement import (
    run_single_attempt_stream as run_single_attempt_stream,
)
from gateway.api.routes._pipeline_settlement import (
    throttle_early_rejection as throttle_early_rejection,
)
from gateway.api.routes._pipeline_tools import (
    _BOTH_SDK_PROVIDERS as _BOTH_SDK_PROVIDERS,
)
from gateway.api.routes._pipeline_tools import (
    _DROPPED_ARGUMENTS_REPORT_LIMIT as _DROPPED_ARGUMENTS_REPORT_LIMIT,
)
from gateway.api.routes._pipeline_tools import (
    _DROPPED_ARGUMENTS_REPORTED as _DROPPED_ARGUMENTS_REPORTED,
)
from gateway.api.routes._pipeline_tools import (
    _PROVIDER_CONNECT_TIMEOUT_S as _PROVIDER_CONNECT_TIMEOUT_S,
)
from gateway.api.routes._pipeline_tools import (
    _admit_candidates as _admit_candidates,
)
from gateway.api.routes._pipeline_tools import (
    _admit_claims as _admit_claims,
)
from gateway.api.routes._pipeline_tools import (
    _admit_guardrails as _admit_guardrails,
)
from gateway.api.routes._pipeline_tools import (
    _admit_mcp_servers as _admit_mcp_servers,
)
from gateway.api.routes._pipeline_tools import (
    _admit_tool_funding as _admit_tool_funding,
)
from gateway.api.routes._pipeline_tools import (
    _admit_web_access as _admit_web_access,
)
from gateway.api.routes._pipeline_tools import (
    _admit_web_declarations as _admit_web_declarations,
)
from gateway.api.routes._pipeline_tools import (
    _AdmittedTools as _AdmittedTools,
)
from gateway.api.routes._pipeline_tools import (
    _caller_credentials as _caller_credentials,
)
from gateway.api.routes._pipeline_tools import (
    _candidates as _candidates,
)
from gateway.api.routes._pipeline_tools import (
    _close_tool_backend as _close_tool_backend,
)
from gateway.api.routes._pipeline_tools import (
    _combined as _combined,
)
from gateway.api.routes._pipeline_tools import (
    _container_headers as _container_headers,
)
from gateway.api.routes._pipeline_tools import (
    _container_loop_option as _container_loop_option,
)
from gateway.api.routes._pipeline_tools import (
    _copy_provider_files as _copy_provider_files,
)
from gateway.api.routes._pipeline_tools import (
    _copying_produced_files as _copying_produced_files,
)
from gateway.api.routes._pipeline_tools import (
    _decide_for_candidates as _decide_for_candidates,
)
from gateway.api.routes._pipeline_tools import (
    _declare_claims as _declare_claims,
)
from gateway.api.routes._pipeline_tools import (
    _declare_code_execution as _declare_code_execution,
)
from gateway.api.routes._pipeline_tools import (
    _declared_tool_names as _declared_tool_names,
)
from gateway.api.routes._pipeline_tools import (
    _DeclaredClaims as _DeclaredClaims,
)
from gateway.api.routes._pipeline_tools import (
    _dispatch_model as _dispatch_model,
)
from gateway.api.routes._pipeline_tools import (
    _dispatch_provider_name as _dispatch_provider_name,
)
from gateway.api.routes._pipeline_tools import (
    _eager_backend_stream as _eager_backend_stream,
)
from gateway.api.routes._pipeline_tools import (
    _enter_tool_backends as _enter_tool_backends,
)
from gateway.api.routes._pipeline_tools import (
    _held_to_the_catalog as _held_to_the_catalog,
)
from gateway.api.routes._pipeline_tools import (
    _hold_tenant_arguments_to_the_catalog as _hold_tenant_arguments_to_the_catalog,
)
from gateway.api.routes._pipeline_tools import (
    _in_process_guardrails as _in_process_guardrails,
)
from gateway.api.routes._pipeline_tools import (
    _log_unpriced_tool_rejection as _log_unpriced_tool_rejection,
)
from gateway.api.routes._pipeline_tools import (
    _open_tool_backends as _open_tool_backends,
)
from gateway.api.routes._pipeline_tools import (
    _open_unguarded_stream as _open_unguarded_stream,
)
from gateway.api.routes._pipeline_tools import (
    _OpenedTools as _OpenedTools,
)
from gateway.api.routes._pipeline_tools import (
    _opening_backend_stream as _opening_backend_stream,
)
from gateway.api.routes._pipeline_tools import (
    _overlay_mandate as _overlay_mandate,
)
from gateway.api.routes._pipeline_tools import (
    _prepare_for_dispatch as _prepare_for_dispatch,
)
from gateway.api.routes._pipeline_tools import (
    _raise_for_unresolvable_model as _raise_for_unresolvable_model,
)
from gateway.api.routes._pipeline_tools import (
    _refuse_after_admission as _refuse_after_admission,
)
from gateway.api.routes._pipeline_tools import (
    _refuse_tool_funding as _refuse_tool_funding,
)
from gateway.api.routes._pipeline_tools import (
    _release_unused_claims as _release_unused_claims,
)
from gateway.api.routes._pipeline_tools import (
    _RequestWebPolicy as _RequestWebPolicy,
)
from gateway.api.routes._pipeline_tools import (
    _resolve_code_execution_policy as _resolve_code_execution_policy,
)
from gateway.api.routes._pipeline_tools import (
    _resolve_organization_guardrails as _resolve_organization_guardrails,
)
from gateway.api.routes._pipeline_tools import (
    _round_gate_of as _round_gate_of,
)
from gateway.api.routes._pipeline_tools import (
    _single_candidate_implementation as _single_candidate_implementation,
)
from gateway.api.routes._pipeline_tools import (
    _ToolBackendKind as _ToolBackendKind,
)
from gateway.api.routes._pipeline_tools import (
    _ToolRefusal as _ToolRefusal,
)
from gateway.api.routes._pipeline_tools import (
    _unpriced_tool as _unpriced_tool,
)
from gateway.api.routes._pipeline_tools import (
    _web_declarations as _web_declarations,
)
from gateway.api.routes._pipeline_tools import (
    _with_provider_timeout as _with_provider_timeout,
)
from gateway.api.routes._pipeline_tools import (
    dispatch_non_stream as dispatch_non_stream,
)
from gateway.api.routes._pipeline_tools import (
    merge_guardrail_layers as merge_guardrail_layers,
)
from gateway.api.routes._pipeline_tools import (
    open_stream as open_stream,
)
from gateway.api.routes._pipeline_tools import (
    prepare_gateway_tools as prepare_gateway_tools,
)
from gateway.api.routes._pipeline_tools import (
    resolve_dispatch_provider as resolve_dispatch_provider,
)
from gateway.api.routes._pipeline_tools import (
    resolve_organization_guardrails as resolve_organization_guardrails,
)
from gateway.api.routes._pipeline_types import (
    _DOMAIN_ERROR_KINDS as _DOMAIN_ERROR_KINDS,
)
from gateway.api.routes._pipeline_types import (
    _ENCRYPTED_REASONING as _ENCRYPTED_REASONING,
)
from gateway.api.routes._pipeline_types import (
    _P as _P,
)
from gateway.api.routes._pipeline_types import (
    _REASONING_FIELDS as _REASONING_FIELDS,
)
from gateway.api.routes._pipeline_types import (
    _STORED_STATE_FIELDS as _STORED_STATE_FIELDS,
)
from gateway.api.routes._pipeline_types import (
    _UNPRICED_WARNING_MAX_MODELS as _UNPRICED_WARNING_MAX_MODELS,
)
from gateway.api.routes._pipeline_types import (
    API_KEY_NO_USER_DETAIL as API_KEY_NO_USER_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    API_KEY_VALIDATION_FAILED_DETAIL as API_KEY_VALIDATION_FAILED_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    BUDGETS_UNAVAILABLE_DETAIL as BUDGETS_UNAVAILABLE_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    HOSTED_CREDENTIAL_UNUSABLE_DETAIL as HOSTED_CREDENTIAL_UNUSABLE_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    INLINE_COST_SETTLEMENTS as INLINE_COST_SETTLEMENTS,
)
from gateway.api.routes._pipeline_types import (
    NO_UPSTREAM_USER_DETAIL as NO_UPSTREAM_USER_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL as ORGANIZATION_GUARDRAIL_CREDENTIAL_UNREADABLE_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL as ORGANIZATION_GUARDRAILS_UNRESOLVABLE_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    REQUEST_COST_DOLLARS as REQUEST_COST_DOLLARS,
)
from gateway.api.routes._pipeline_types import (
    SANDBOX_UNAVAILABLE_DETAIL as SANDBOX_UNAVAILABLE_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    SANDBOX_UNREACHABLE_DETAIL as SANDBOX_UNREACHABLE_DETAIL,
)
from gateway.api.routes._pipeline_types import (
    SKIPPED_ATTEMPT_PREFIX as SKIPPED_ATTEMPT_PREFIX,
)
from gateway.api.routes._pipeline_types import (
    TOKENS as TOKENS,
)
from gateway.api.routes._pipeline_types import (
    UNPRICED_WARNING_INTERVAL_S as UNPRICED_WARNING_INTERVAL_S,
)
from gateway.api.routes._pipeline_types import (
    CandidateVariant as CandidateVariant,
)
from gateway.api.routes._pipeline_types import (
    ChunkT as ChunkT,
)
from gateway.api.routes._pipeline_types import (
    DeclaredTools as DeclaredTools,
)
from gateway.api.routes._pipeline_types import (
    EffectiveGuardrails as EffectiveGuardrails,
)
from gateway.api.routes._pipeline_types import (
    FormatAdapter as FormatAdapter,
)
from gateway.api.routes._pipeline_types import (
    LoggedUsage as LoggedUsage,
)
from gateway.api.routes._pipeline_types import (
    RequestContext as RequestContext,
)
from gateway.api.routes._pipeline_types import (
    ResultT as ResultT,
)
from gateway.api.routes._pipeline_types import (
    RoutingAttribution as RoutingAttribution,
)
from gateway.api.routes._pipeline_types import (
    SharedToolUse as SharedToolUse,
)
from gateway.api.routes._pipeline_types import (
    ToolBackends as ToolBackends,
)
from gateway.api.routes._pipeline_types import (
    ToolContext as ToolContext,
)
from gateway.api.routes._pipeline_types import (
    _attribution_for as _attribution_for,
)
from gateway.api.routes._pipeline_types import (
    _caller_workspace_id as _caller_workspace_id,
)
from gateway.api.routes._pipeline_types import (
    _country_refusal as _country_refusal,
)
from gateway.api.routes._pipeline_types import (
    _dispatch_ms as _dispatch_ms,
)
from gateway.api.routes._pipeline_types import (
    _elapsed_ms as _elapsed_ms,
)
from gateway.api.routes._pipeline_types import (
    _end_user as _end_user,
)
from gateway.api.routes._pipeline_types import (
    _end_user_headers as _end_user_headers,
)
from gateway.api.routes._pipeline_types import (
    _evict_unpriced_warnings as _evict_unpriced_warnings,
)
from gateway.api.routes._pipeline_types import (
    _failure_attribution as _failure_attribution,
)
from gateway.api.routes._pipeline_types import (
    _guardrail_headers as _guardrail_headers,
)
from gateway.api.routes._pipeline_types import (
    _mark_dispatched as _mark_dispatched,
)
from gateway.api.routes._pipeline_types import (
    _model_as_named as _model_as_named,
)
from gateway.api.routes._pipeline_types import (
    _on_dispatch as _on_dispatch,
)
from gateway.api.routes._pipeline_types import (
    _replayed_shell_call as _replayed_shell_call,
)
from gateway.api.routes._pipeline_types import (
    _request_use_budget as _request_use_budget,
)
from gateway.api.routes._pipeline_types import (
    _routing_plan_record as _routing_plan_record,
)
from gateway.api.routes._pipeline_types import (
    _row_status as _row_status,
)
from gateway.api.routes._pipeline_types import (
    _sandbox_error as _sandbox_error,
)
from gateway.api.routes._pipeline_types import (
    _served_by_headers as _served_by_headers,
)
from gateway.api.routes._pipeline_types import (
    _server_timing as _server_timing,
)
from gateway.api.routes._pipeline_types import (
    _session_anchor as _session_anchor,
)
from gateway.api.routes._pipeline_types import (
    _terms_of as _terms_of,
)
from gateway.api.routes._pipeline_types import (
    _tool_use_caps as _tool_use_caps,
)
from gateway.api.routes._pipeline_types import (
    _ttft_ms as _ttft_ms,
)
from gateway.api.routes._pipeline_types import (
    _unpriced_warned_at as _unpriced_warned_at,
)
from gateway.api.routes._pipeline_types import (
    _warn_unpriced_model as _warn_unpriced_model,
)
from gateway.api.routes._pipeline_types import (
    _web_tool_names as _web_tool_names,
)
from gateway.api.routes._pipeline_types import (
    _without_unused_reasoning as _without_unused_reasoning,
)
from gateway.api.routes._pipeline_types import (
    answered_rounds_usage as answered_rounds_usage,
)
from gateway.api.routes._pipeline_types import (
    budget_exhausted_mid_failover_detail as budget_exhausted_mid_failover_detail,
)
from gateway.api.routes._pipeline_types import (
    domain_error as domain_error,
)
from gateway.api.routes._pipeline_types import (
    hosted_model_not_offered_detail as hosted_model_not_offered_detail,
)
from gateway.api.routes._pipeline_types import (
    names_stored_provider_state as names_stored_provider_state,
)
from gateway.api.routes._pipeline_types import (
    record_cost as record_cost,
)
from gateway.api.routes._pipeline_types import (
    record_inline_cost_settlement as record_inline_cost_settlement,
)
from gateway.api.routes._pipeline_types import (
    record_tokens as record_tokens,
)
from gateway.api.routes._pipeline_types import (
    refuse_provider_state_on_deployment_credential as refuse_provider_state_on_deployment_credential,
)
from gateway.api.routes._pipeline_types import (
    request_started as request_started,
)
from gateway.api.routes._pipeline_types import (
    rounds_usage as rounds_usage,
)
from gateway.api.routes._pipeline_types import (
    scope_prompt_cache_key as scope_prompt_cache_key,
)
from gateway.api.routes._pipeline_types import (
    service_tier_on as service_tier_on,
)
from gateway.api.routes._pipeline_types import (
    spend_ceiling_refusal as spend_ceiling_refusal,
)
from gateway.api.routes._pipeline_types import (
    with_provider_failure as with_provider_failure,
)
from gateway.api.routes._pipeline_types import (
    without_replayed_shell_environments as without_replayed_shell_environments,
)
from gateway.core.database import release_session as release_session
from gateway.log_config import logger as logger
from gateway.rate_limit import check_rate_limit as check_rate_limit
from gateway.services.budgets import (
    hold_tool_call as hold_tool_call,
)
from gateway.services.budgets import (
    increase_reservation as increase_reservation,
)
from gateway.services.budgets import (
    reconcile_reservation as reconcile_reservation,
)
from gateway.services.budgets import (
    refund_reservation as refund_reservation,
)
from gateway.services.budgets import (
    reserve_budget as reserve_budget,
)
from gateway.services.catalog import (
    ModelLimits as ModelLimits,
)
from gateway.services.catalog import (
    organization_offerings as organization_offerings,
)
from gateway.services.inference import admit_deployment_paid as admit_deployment_paid
from gateway.services.mcp_client import MCPClientPool as MCPClientPool
from gateway.services.model_access import resolve_request_allowlist as resolve_request_allowlist
from gateway.services.model_catalog_service import cached_models_dev_catalog as cached_models_dev_catalog
from gateway.services.pricing_service import (
    price_tool_calls as price_tool_calls,
)
from gateway.services.pricing_service import (
    pricing_required_but_missing as pricing_required_but_missing,
)
from gateway.services.pricing_service import (
    resolve_model_pricing as resolve_model_pricing,
)
from gateway.services.provider_kwargs import resolve_provider_selector as resolve_provider_selector
from gateway.services.providers import serve_on_hosted_provider as serve_on_hosted_provider
from gateway.services.routing import AutomaticRouter as AutomaticRouter
from gateway.services.sandbox_backend import SandboxBackend as SandboxBackend
from gateway.services.tools import admitted_tools as admitted_tools
from gateway.services.tools import (
    build_web_search_backends as build_web_search_backends,
)
from gateway.services.tools import (
    tools_to_price as tools_to_price,
)
from gateway.services.workspace_scope import (
    organization_for_workspace_id as organization_for_workspace_id,
)
from gateway.services.workspace_scope import (
    workspace_for_key_id as workspace_for_key_id,
)
from gateway.streaming import streaming_generator as streaming_generator
