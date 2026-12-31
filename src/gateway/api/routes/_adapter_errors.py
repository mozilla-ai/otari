from fastapi import HTTPException, status

from gateway.api.routes._helpers import with_retry_hint
from gateway.core.error_codes import ErrorKind
from gateway.services.inference import UpstreamFailure, provider_failure
from gateway.streaming import StreamFormat, openai_error_event


def openai_error(
    status_code: int,
    message: str,
    kind: ErrorKind = ErrorKind.API,
    headers: dict[str, str] | None = None,
) -> HTTPException:
    return HTTPException(status_code=status_code, detail=message, headers=headers)


def openai_provider_error(exc: BaseException, model: str | None = None) -> HTTPException:
    failure = UpstreamFailure(exc, model=model)
    mapping = failure.mapping
    if mapping is not None:
        return HTTPException(
            status_code=mapping.status_code,
            detail=mapping.detail,
            headers=with_retry_hint(exc, mapping.status_code, failure.headers),
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=failure.unclassified_detail(),
        headers=with_retry_hint(exc, status.HTTP_502_BAD_GATEWAY, None),
    )


def openai_stream_error_payload(stream_format: StreamFormat, exc: BaseException, provider: str | None = None) -> str:
    failure = provider_failure(exc, provider)
    upstream = UpstreamFailure(exc)
    return openai_error_event(
        stream_format,
        upstream.stream_code,
        upstream.stream_message,
        failure.as_dict() if failure is not None else None,
    )
