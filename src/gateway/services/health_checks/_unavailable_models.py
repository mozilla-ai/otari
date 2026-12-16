from collections.abc import Callable

from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.services.health_checks._service import HealthCheckService
from gateway.services.inference import UnavailableModel


class UnavailableModelListener:
    """Only a refusal on the deployment's own credential counts: what an organization's account may
    reach says nothing about the deployment's.
    """

    def __init__(self, build_service: Callable[[UnitOfWork], HealthCheckService]) -> None:
        self._build_service = build_service

    async def model_unavailable(self, unavailable_model: UnavailableModel) -> None:
        if not unavailable_model.uses_deployment_credential:
            return
        async with create_unit_of_work() as uow:
            await self._build_service(uow).switch_off_unavailable(
                unavailable_model.instance, unavailable_model.model, unavailable_model.refusal
            )
