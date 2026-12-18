from fastapi import APIRouter, HTTPException, Request, status

from gateway.api.error_body import answers_in_openai_errors
from gateway.core.config import API_ROOT

RETIRED_ROOT = "/v1"

# HEAD and OPTIONS are listed too: a 405 would report the path as served here with only the verb
# wrong.
_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]

router = APIRouter(tags=["retired-root"], include_in_schema=False)


@answers_in_openai_errors
async def retired_root(request: Request) -> None:
    rest = request.path_params.get("path", "")
    target = f"{API_ROOT}/{rest}" if rest else API_ROOT
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Otari serves its API under {API_ROOT}, not {RETIRED_ROOT}. Use {target} instead.",
    )


for _path in (RETIRED_ROOT, f"{RETIRED_ROOT}/{{path:path}}"):
    router.api_route(_path, methods=_METHODS)(retired_root)
