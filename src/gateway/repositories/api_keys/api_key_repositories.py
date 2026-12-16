from dataclasses import dataclass
from typing import Self

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.api_keys.api_key_repository import ApiKeyRepository
from gateway.repositories.api_keys.federation_rule_repository import FederationRuleRepository


@dataclass(frozen=True)
class ApiKeyRepositories:
    keys: ApiKeyRepository
    federation_rules: FederationRuleRepository

    @classmethod
    def on(cls, uow: UnitOfWork) -> Self:
        return cls(keys=ApiKeyRepository(uow), federation_rules=FederationRuleRepository(uow))
