"""Authenticate A2A bearer credentials independently of structured input."""

from ..interaction.entities import PrincipalScope, TenantId, UserId
from ..interaction.policy import InteractionActor
from .interaction import InteractionPrincipalResolver, _require_async_callable

from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from hmac import compare_digest
from json import dumps
from os import environ
from re import ASCII, IGNORECASE, fullmatch

from fastapi import HTTPException, Request

_TOKEN = r"[A-Za-z0-9._~+/-]+=*"


@dataclass(frozen=True, slots=True)
class A2AIdentity:
    """Bind one verified actor to an opaque, installation-scoped owner."""

    actor: InteractionActor = field(repr=False)
    owner: str

    def check_tenant(self, selector: object) -> None:
        """Reject attempts to select a different tenant."""
        if selector != self.actor.principal.tenant_id:
            raise HTTPException(403, "Forbidden")


@dataclass(frozen=True, slots=True, kw_only=True)
class A2AAuthentication:
    """Resolve a verified bearer credential to a stable host identity."""

    namespace: str
    principal_resolver: InteractionPrincipalResolver = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.namespace, str) or not self.namespace.strip():
            raise ValueError("A2A requires an authentication namespace")
        _require_async_callable(self.principal_resolver, "principal_resolver")

    @classmethod
    def from_env(cls, bindings: Sequence[str]) -> "A2AAuthentication":
        """Load TENANT:USER=ENV_VAR bindings once, before serving traffic."""
        credentials: dict[str, InteractionActor] = {}
        for binding in bindings:
            match = fullmatch(
                r"([\w.-]+):([\w.-]+)=([A-Za-z_][A-Za-z_0-9]*)",
                binding,
                ASCII,
            )
            if not match:
                raise ValueError("Expected A2A binding TENANT:USER=ENV_VAR")
            tenant, user, variable = match.groups()
            token = environ.get(variable, "")
            if not fullmatch(_TOKEN, token) or token in credentials:
                raise ValueError("Missing, malformed or duplicate A2A token")
            credentials[token] = InteractionActor(
                principal=PrincipalScope(
                    user_id=UserId(user), tenant_id=TenantId(tenant)
                )
            )
        if not credentials:
            raise ValueError("At least one A2A credential is required")

        async def resolve(request: Request) -> InteractionActor | None:
            supplied = request.headers["authorization"].split()[-1]
            for expected, actor in credentials.items():
                if compare_digest(expected, supplied):
                    return actor
            return None

        return cls(namespace="avalan.env", principal_resolver=resolve)

    async def authenticate(self, request: Request) -> A2AIdentity:
        """Authenticate once before reading any A2A request body."""
        headers = request.headers.getlist("authorization")
        denied = HTTPException(
            401,
            "Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
        if len(headers) != 1 or not fullmatch(
            rf"Bearer +{_TOKEN}", headers[0], ASCII | IGNORECASE
        ):
            raise denied
        try:
            actor = await self.principal_resolver(request)
        except Exception:
            raise HTTPException(503, "Authentication unavailable") from None
        if not isinstance(actor, InteractionActor):
            raise denied
        principal = actor.principal
        if not (principal.user_id and principal.user_id.strip()) or (
            principal.tenant_id is not None and not principal.tenant_id.strip()
        ):
            raise denied
        scope = (
            self.namespace,
            principal.tenant_id,
            principal.user_id,
            principal.participant_id,
            principal.session_id,
        )
        identity = A2AIdentity(
            actor=actor, owner=sha256(dumps(scope).encode()).hexdigest()
        )
        if "tenant" in request.path_params:
            identity.check_tenant(request.path_params["tenant"])
        for tenant in request.query_params.getlist("tenant"):
            identity.check_tenant(tenant)
        return identity


def require_a2a_authentication(
    authentication: A2AAuthentication | None,
) -> A2AAuthentication:
    """Reject incomplete configuration before registering any routes."""
    if not isinstance(authentication, A2AAuthentication):
        raise ValueError(
            "A2A requires a2a_authentication or --a2a-bearer-env"
            " TENANT:USER=ENV_VAR"
        )
    return authentication
