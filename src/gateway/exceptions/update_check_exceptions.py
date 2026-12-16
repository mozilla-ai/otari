from gateway.exceptions import TenancyConflictError


class UpdateCheckSetInConfigError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "The update check is decided by this deployment's configuration "
            "(update_check, OTARI_UPDATE_CHECK, DO_NOT_TRACK or CI); change it there"
        )
