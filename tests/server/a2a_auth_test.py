"""Exercise A2A authentication and task isolation through the real SDK."""

from asyncio import Event, create_task, gather, timeout
from collections.abc import AsyncIterator
from logging import getLogger
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types.a2a_pb2 import Task, TaskState, TaskStatus
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient, Response
from starlette.types import Message, Receive, Scope, Send

from avalan.interaction.entities import PrincipalScope, TenantId, UserId
from avalan.interaction.policy import InteractionActor
from avalan.server import (
    A2AAuthentication,
    agents_server,
    register_agent_endpoints,
)
from avalan.server.a2a.router import (
    _A2A_IDENTITY_KEY,
    AvalanA2AAgentExecutor,
    _a2a_owner,
    _validated_a2a_routes,
    install_a2a_routes,
)
from avalan.server.a2a_auth import A2AIdentity

_PREFIX = "/private/agent"
_CARD = "/.well-known/agent-card.json"
_VERSION = {"A2A-Version": "1.0"}
_OWNER = {"Authorization": "Bearer first-token"}
_ACTOR = InteractionActor(
    principal=PrincipalScope(tenant_id=TenantId("north"), user_id=UserId("a"))
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def auth(monkeypatch: pytest.MonkeyPatch) -> A2AAuthentication:
    """Keep two subjects, two tenants and overlapping credentials active."""
    monkeypatch.setenv("FIRST", "first-token")
    monkeypatch.setenv("ROTATED", "new-token")
    monkeypatch.setenv("SECOND", "second-token")
    monkeypatch.setenv("SOUTH", "southern-token")
    return A2AAuthentication.from_env(
        ["north:a=FIRST", "north:a=ROTATED", "north:b=SECOND", "south:a=SOUTH"]
    )


def _install(auth: A2AAuthentication | None) -> FastAPI:
    app = FastAPI()
    install_a2a_routes(
        app,
        prefix=_PREFIX,
        name="run",
        description=None,
        a2a_authentication=auth,
    )
    return app


def _rpc(method: str, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "method": method, "id": "rpc", "params": params}


def _message(**fields: str) -> dict[str, Any]:
    return {
        "messageId": "message",
        "role": "ROLE_USER",
        "parts": [{"text": "private input"}],
        **fields,
    }


def test_registration_fails_before_mounting_routes(
    auth: A2AAuthentication,
) -> None:
    app = FastAPI()
    before = list(app.routes)
    options: dict[str, Any] = dict(
        hub=MagicMock(),
        logger=getLogger("test"),
        specs_path="test.toml",
        settings=None,
        tool_settings=None,
        mcp_prefix="/mcp",
        openai_prefix="/v1",
        mcp_name="run",
        protocols={"a2a": set(), "openai": set()},
    )
    with pytest.raises(ValueError, match="requires a2a_authentication"):
        _install(None)
    with pytest.raises(ValueError, match="requires a2a_authentication"):
        register_agent_endpoints(app, **options)
    assert app.routes == before
    with pytest.raises(ValueError, match="requires a2a_authentication"):
        agents_server(
            **options,
            name="test",
            version="1",
            host="localhost",
            port=0,
            reload=False,
        )
    with pytest.raises(ValueError, match="Unsupported A2A route"):
        _validated_a2a_routes(
            [object()],
            route_class=type(None),
            authentication=auth,
            interaction_app=app,
            input_extension_required=False,
        )

    register_agent_endpoints(app, **options, a2a_authentication=auth)
    client = TestClient(app)
    assert client.get("/a2a/tasks").status_code == 401
    assert (
        client.get("/a2a/tasks", headers={**_VERSION, **_OWNER}).status_code
        == 200
    )


def test_configuration_rejects_invalid_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="namespace"):
        A2AAuthentication(namespace=" ", principal_resolver=AsyncMock())
    with pytest.raises(TypeError, match="async callable"):
        A2AAuthentication(namespace="test", principal_resolver=MagicMock())
    monkeypatch.delenv("MISSING_A2A_TEST_TOKEN", raising=False)
    monkeypatch.setenv("BAD", "bad secret")
    monkeypatch.setenv("ONE", "shared-secret")
    monkeypatch.setenv("TWO", "shared-secret")
    for bindings in (
        [],
        ["not-a-binding"],
        ["org:a=MISSING_A2A_TEST_TOKEN"],
        ["org:a=BAD"],
        ["org:a=ONE", "org:b=TWO"],
    ):
        with pytest.raises(ValueError) as error:
            A2AAuthentication.from_env(bindings)
        assert "secret" not in str(error.value)


def test_every_operation_requires_credentials_before_dispatch(
    auth: A2AAuthentication, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _install(auth)
    client = TestClient(app)
    execute = AsyncMock()
    monkeypatch.setattr(AvalanA2AAgentExecutor, "execute", execute)
    card = client.get(_CARD).json()
    assert (
        card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"]
        == "bearer"
    )
    assert "bearer" in card["securityRequirements"][0]["schemes"]
    assert "first-token" not in str(card)
    checked = set()
    for route in app.routes:
        path = route.path
        if _PREFIX not in path:
            continue
        url = (
            path.replace("{tenant}", "north")
            .replace("{id}", "task")
            .replace("{push_id}", "config")
        )
        for method in route.methods:
            checked.add((method, path))
            response = client.request(
                method, url, content=b"invalid", headers=_VERSION
            )
            assert response.status_code == 401, (path, method, response.text)
            assert response.headers["WWW-Authenticate"] == "Bearer"
            assert "text/event-stream" not in response.headers["content-type"]
    for prefix in (_PREFIX, "/{tenant}" + _PREFIX):
        assert ("POST", prefix) in checked
        assert ("GET", prefix + "/tasks") in checked
        assert ("GET", prefix + "/extendedAgentCard") in checked
        assert (
            "DELETE",
            prefix + "/tasks/{id}/pushNotificationConfigs/{push_id}",
        ) in checked
    for values in (
        ["Basic abc"],
        ["Bearer "],
        ["Bearer first-token", "Bearer second-token"],
        ["Bearer first-token fake"],
        ["Bearer unknown"],
    ):
        failure = client.post(
            _PREFIX,
            headers=[("Authorization", value) for value in values],
            json=_rpc("SendMessage", message=_message()),
        )
        assert failure.status_code == 401
        assert "token" not in failure.text
    execute.assert_not_awaited()


def test_resolver_failures_are_closed_and_sanitized() -> None:
    resolve = AsyncMock(
        side_effect=[
            None,
            object(),
            InteractionActor(principal=PrincipalScope()),
            InteractionActor(principal=PrincipalScope(user_id=UserId(" "))),
            InteractionActor(
                principal=PrincipalScope(
                    user_id=UserId("user"), tenant_id=TenantId(" ")
                )
            ),
            RuntimeError("secret resolver detail"),
            _ACTOR,
        ]
    )
    client = TestClient(
        _install(
            A2AAuthentication(namespace="test", principal_resolver=resolve)
        )
    )
    assert client.get(_PREFIX + "/tasks").status_code == 401
    resolve.assert_not_awaited()
    for expected in (401, 401, 401, 401, 401, 503, 200):
        response = client.get(
            _PREFIX + "/tasks", headers={**_VERSION, **_OWNER}
        )
        assert response.status_code == expected
        assert "secret" not in response.text
    assert resolve.await_count == 7


def test_tenant_selectors_cannot_change_authority(
    auth: A2AAuthentication,
) -> None:
    client = TestClient(_install(auth), headers={**_VERSION, **_OWNER})
    assert client.get("/south" + _PREFIX + "/tasks").status_code == 403
    assert (
        client.get(_PREFIX + "/tasks?tenant=north&tenant=south").status_code
        == 403
    )
    assert (
        client.post(
            _PREFIX + "/message:send", json={"tenant": "south"}
        ).status_code
        == 403
    )
    for path in (_PREFIX, "/north" + _PREFIX):
        assert (
            client.post(
                path, json=_rpc("ListTasks", tenant="south")
            ).status_code
            == 403
        )
        assert (
            "result" in client.post(
                path, json=_rpc("ListTasks", tenant="north")
            ).json()
        )
    assert (
        client.post("/south" + _PREFIX, json=_rpc("ListTasks")).status_code
        == 403
    )


@pytest.mark.anyio
async def test_store_owner_requires_consistent_authenticated_identity() -> (
    None
):
    request = Request(
        {
            "type": "http",
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer one")],
        }
    )
    first, second = [
        await A2AAuthentication(
            namespace=name, principal_resolver=AsyncMock(return_value=_ACTOR)
        ).authenticate(request)
        for name in ("one", "two")
    ]
    assert first.owner != second.owner
    assert "first-token" not in repr(first)
    context = SimpleNamespace(
        user=SimpleNamespace(user_name=first.owner, is_authenticated=True),
        state={_A2A_IDENTITY_KEY: first},
    )
    assert _a2a_owner(context) == first.owner
    for identity in (None, A2AIdentity(_ACTOR, ""), second):
        context.state[_A2A_IDENTITY_KEY] = identity
        with pytest.raises(PermissionError):
            _a2a_owner(context)
    context.state[_A2A_IDENTITY_KEY] = first
    context.user.is_authenticated = False
    with pytest.raises(PermissionError):
        _a2a_owner(context)


@pytest.fixture
async def running_agent(
    auth: A2AAuthentication,
    monkeypatch: pytest.MonkeyPatch,
    anyio_backend: str,
) -> AsyncIterator[tuple[AsyncClient, list[str], Event]]:
    """Keep the actual SDK task, subscription, storage and cancel paths."""
    executions: list[str] = []
    subscribed = Event()

    async def execute(
        self: AvalanA2AAgentExecutor, context: Any, event_queue: Any
    ) -> None:
        assert "first-token" not in repr(context.call_context)
        executions.append(context.task_id)
        await event_queue.enqueue_event(
            Task(
                id=context.task_id,
                context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
                history=[context.message],
            )
        )
        if context.configuration.return_immediately:
            await Event().wait()
        await TaskUpdater(
            event_queue, task_id=context.task_id, context_id=context.context_id
        ).complete()

    monkeypatch.setattr(AvalanA2AAgentExecutor, "execute", execute)
    app = _install(auth)

    async def observe(scope: Scope, receive: Receive, send: Send) -> None:
        async def forward(message: Message) -> None:
            if scope["path"].endswith(":subscribe") and message.get(
                "body", b""
            ).startswith(b"data:"):
                subscribed.set()
            await send(message)

        await app(scope, receive, forward)

    async with AsyncClient(
        transport=ASGITransport(app=observe),
        base_url="https://agent.test",
        headers=_VERSION,
    ) as client:
        async with timeout(15):
            yield client, executions, subscribed


async def _foreign_requests(
    client: AsyncClient, headers: dict[str, str], task_id: str
) -> None:
    root = _PREFIX + "/tasks/" + task_id
    message = _message(taskId=task_id, contextId="untrusted")
    responses: list[Response] = list(
        await gather(
            client.get(root, headers=headers),
            client.post(root + ":cancel", headers=headers),
            client.get(root + ":subscribe", headers=headers),
            client.post(root + ":subscribe", headers=headers),
            client.post(
                _PREFIX + "/message:send",
                headers=headers,
                json={"message": message},
            ),
            client.post(
                _PREFIX + "/message:stream",
                headers=headers,
                json={"message": message},
            ),
        )
    )
    assert all(r.status_code == 404 for r in responses), [
        r.text for r in responses
    ]
    assert all(r.json() == responses[0].json() for r in responses)
    for method in (
        "GetTask",
        "CancelTask",
        "SubscribeToTask",
        "SendMessage",
        "SendStreamingMessage",
    ):
        params = (
            {"message": message}
            if method.startswith("Send")
            else {"id": task_id}
        )
        response = await client.post(
            _PREFIX, headers=headers, json=_rpc(method, **params)
        )
        assert response.json()["error"]["code"] == -32001, response.text
        assert "private input" not in response.text


@pytest.mark.anyio
async def test_active_task_isolation_during_subscription_and_cancel(
    running_agent: Any,
) -> None:
    client, executions, subscribed = running_agent
    response = await client.post(
        "/north" + _PREFIX,
        headers=_OWNER,
        json=_rpc(
            "SendMessage",
            message=_message(),
            configuration={"returnImmediately": True},
        ),
    )
    task = response.json()["result"]["task"]
    task_id = task["id"]
    path = _PREFIX + "/tasks/" + task_id
    subscription = create_task(client.get(path + ":subscribe", headers=_OWNER))
    await subscribed.wait()
    await gather(
        *(
            _foreign_requests(
                client, {"Authorization": "Bearer " + credential}, task_id
            )
            for credential in ("second-token", "southern-token")
        )
    )
    current = await client.get(path, headers=_OWNER)
    assert current.json() == task
    assert executions == [task_id]
    canceled = await client.post(
        path + ":cancel", headers={"Authorization": "Bearer new-token"}
    )
    assert canceled.json()["status"]["state"] == "TASK_STATE_CANCELED"
    events = await subscription
    assert task_id in events.text
    assert "private input" in events.text
    assert (await client.get(path, headers=_OWNER)).json()["status"][
        "state"
    ] == "TASK_STATE_CANCELED"


@pytest.mark.anyio
async def test_completed_task_pagination_and_cross_transport_access(
    running_agent: Any,
) -> None:
    client, executions, _ = running_agent
    other = {"Authorization": "Bearer second-token"}
    for headers in (_OWNER, _OWNER, other):
        response = await client.post(
            _PREFIX + "/message:send",
            headers=headers,
            json={"message": _message(contextId="shared")},
        )
        assert (
            response.json()["task"]["status"]["state"]
            == "TASK_STATE_COMPLETED"
        ), response.text
    page = (
        await client.get(
            "/north" + _PREFIX + "/tasks?pageSize=1", headers=_OWNER
        )
    ).json()
    assert page["totalSize"] == 2
    token = page["nextPageToken"]
    page2 = (
        await client.post(
            _PREFIX, headers=_OWNER, json=_rpc("ListTasks", pageToken=token)
        )
    ).json()["result"]
    assert {page["tasks"][0]["id"], page2["tasks"][0]["id"]} == set(
        executions[:2]
    )
    own = (
        await client.post(
            _PREFIX, headers=other, json=_rpc("ListTasks", contextId="shared")
        )
    ).json()["result"]
    assert [task["id"] for task in own["tasks"]] == [executions[2]]
    assert (
        "error" in (
            await client.post(
                _PREFIX, headers=other, json=_rpc("ListTasks", pageToken=token)
            )
        ).json()
    )
    await _foreign_requests(client, other, executions[0])
    missing = await client.get(_PREFIX + "/tasks/missing", headers=other)
    foreign = await client.get(
        _PREFIX + "/tasks/" + executions[0], headers=other
    )
    assert missing.json() == foreign.json()
    assert len(executions) == 3
