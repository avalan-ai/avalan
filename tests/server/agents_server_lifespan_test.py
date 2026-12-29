import os
import sys
from contextlib import AsyncExitStack
from logging import Logger
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from avalan.container import (
    ContainerBackend,
    ContainerEffectiveSettings,
    ContainerExecutionScope,
    ContainerProfile,
    ContainerSettingsSource,
    ContainerSurface,
    ContainerToolRuntimeSettings,
    ContainerTrustLevel,
    disabled_required_container_settings,
)
from avalan.server import A2AAuthentication, agents_server
from avalan.server.container_policy import (
    RemoteContainerRequestPolicy,
    ServerRuntimeEnvelopeStatus,
)
from avalan.server.entities import ServerOutputRedactionSettings
from avalan.skill import (
    SkillSourceConfig,
    TrustedSkillSettings,
    WorkspaceSkillSourceAuthority,
)
from avalan.tool.context import ToolSettingsContext


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _fake_a2a_module() -> ModuleType:
    module = ModuleType("avalan.server.a2a")
    module.install_a2a_routes = MagicMock(name="install_a2a_routes")
    return module


@pytest.mark.anyio
async def test_agents_server_lifespan_initializes_state() -> None:
    logger = MagicMock(spec=Logger)
    loader_instance = MagicMock(name="loader_instance")
    context_instance = MagicMock(name="context_instance")
    resource_store_instance = MagicMock(name="resource_store")
    config_instance = MagicMock(name="config_instance")
    server_instance = MagicMock(name="server_instance")
    generated_participant_id = UUID(int=1)
    agent_identifier = UUID(int=2)
    loader_kwargs: dict[str, object] = {}
    captured_lifespan: dict[str, object] = {}
    hub = MagicMock(name="hub")
    tool_settings = ToolSettingsContext(extra={"fixture": "tools"})
    output_redaction_settings = ServerOutputRedactionSettings()

    def build_fastapi(*args, **kwargs):
        app = SimpleNamespace(
            state=SimpleNamespace(skills_registry_metadata={"stale": True}),
            include_router=MagicMock(),
            add_middleware=MagicMock(),
        )
        captured_lifespan["app"] = app
        captured_lifespan["lifespan"] = kwargs["lifespan"]
        return app

    def build_loader(*args, **kwargs):
        loader_kwargs.update(kwargs)
        return loader_instance

    uvicorn_module = ModuleType("uvicorn")
    config_mock = MagicMock(return_value=config_instance)
    server_mock = MagicMock(return_value=server_instance)
    uvicorn_module.Config = config_mock
    uvicorn_module.Server = server_mock

    with patch.dict(
        sys.modules,
        {"uvicorn": uvicorn_module, "avalan.server.a2a": _fake_a2a_module()},
    ):
        with (
            patch(
                "avalan.server.FastAPI", side_effect=build_fastapi
            ) as fastapi_mock,
            patch(
                "avalan.server.OrchestratorLoader", side_effect=build_loader
            ) as loader_cls,
            patch(
                "avalan.server.OrchestratorContext",
                return_value=context_instance,
            ) as context_cls,
            patch(
                "avalan.server.mcp_router.MCPResourceStore",
                return_value=resource_store_instance,
            ) as resource_store_cls,
            patch("avalan.server.logger_replace") as logger_replace,
            patch.dict(os.environ, {}, clear=True),
            patch(
                "avalan.server.uuid4", return_value=generated_participant_id
            ) as uuid4_mock,
        ):
            server = agents_server(
                hub=hub,
                name="srv",
                version="v1",
                host="0.0.0.0",
                port=1234,
                reload=False,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=tool_settings,
                mcp_prefix="/mcp",
                openai_prefix="/openai",
                mcp_name="run",
                mcp_description=None,
                logger=logger,
                agent_id=agent_identifier,
                participant_id=None,
            )

            assert server is server_instance
            fastapi_mock.assert_called_once()
            config_mock.assert_called_once()
            server_mock.assert_called_once_with(config_instance)
            logger_replace.assert_called_once()

            lifespan = captured_lifespan["lifespan"]
            app = captured_lifespan["app"]

            async with lifespan(app):
                assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
                assert app.state.ctx is context_instance
                assert app.state.stack is loader_kwargs["stack"]
                assert app.state.loader is loader_instance
                assert app.state.logger is logger
                assert app.state.agent_id == agent_identifier
                assert (
                    app.state.server_output_redaction_settings
                    == output_redaction_settings
                )
                assert not hasattr(app.state, "skills_registry_metadata")
                assert app.state.mcp_resource_store is resource_store_instance
                assert app.state.mcp_resource_base_path == "/mcp"
                assert app.state.mcp_tool_name == "run"

            loader_cls.assert_called_once()
            context_cls.assert_called_once_with(
                participant_id=generated_participant_id,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=tool_settings,
                tool_name_policy=None,
                output_redaction_settings=output_redaction_settings,
                skills_settings=None,
                skills_registry_metadata=None,
            )
            resource_store_cls.assert_called_once_with()
            uuid4_mock.assert_called_once_with()

    assert isinstance(loader_kwargs["stack"], AsyncExitStack)
    assert loader_kwargs["hub"] is hub
    assert loader_kwargs["logger"] is logger
    assert loader_kwargs["participant_id"] == generated_participant_id


@pytest.mark.anyio
async def test_agents_server_lifespan_exposes_remote_policy() -> None:
    logger = MagicMock(spec=Logger)
    loader_instance = MagicMock(name="loader_instance")
    config_instance = MagicMock(name="config_instance")
    server_instance = MagicMock(name="server_instance")
    captured_lifespan: dict[str, object] = {}
    hub = MagicMock(name="hub")
    tool_settings = _tool_settings_with_profiles(
        "workspace-readonly",
        scope=ContainerExecutionScope.RUNTIME_ENVELOPE,
    )

    def build_fastapi(*args, **kwargs):
        app = SimpleNamespace(
            state=SimpleNamespace(),
            include_router=MagicMock(),
            add_middleware=MagicMock(),
        )
        captured_lifespan["app"] = app
        captured_lifespan["lifespan"] = kwargs["lifespan"]
        return app

    uvicorn_module = ModuleType("uvicorn")
    uvicorn_module.Config = MagicMock(return_value=config_instance)
    uvicorn_module.Server = MagicMock(return_value=server_instance)

    with patch.dict(
        sys.modules,
        {"uvicorn": uvicorn_module, "avalan.server.a2a": _fake_a2a_module()},
    ):
        with (
            patch("avalan.server.FastAPI", side_effect=build_fastapi),
            patch(
                "avalan.server.OrchestratorLoader",
                return_value=loader_instance,
            ),
            patch("avalan.server.mcp_router.MCPResourceStore"),
            patch("avalan.server.logger_replace"),
            patch.dict(os.environ, {}, clear=True),
            patch("avalan.server.uuid4", return_value=UUID(int=6)),
        ):
            server = agents_server(
                hub=hub,
                name="srv",
                version="v1",
                host="0.0.0.0",
                port=9999,
                reload=False,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=tool_settings,
                mcp_prefix="/mcp",
                openai_prefix="/openai",
                mcp_name="run",
                logger=logger,
                agent_id=None,
                participant_id=None,
            )

            assert server is server_instance

            lifespan = captured_lifespan["lifespan"]
            app = captured_lifespan["app"]

            async with lifespan(app):
                policy = app.state.remote_container_policy
                assert isinstance(policy, RemoteContainerRequestPolicy)
                assert policy.exposed_profiles == ("workspace-readonly",)
                status = app.state.server_runtime_envelope_status
                assert isinstance(status, ServerRuntimeEnvelopeStatus)
                assert status.plan is not None
                assert (
                    status.plan.envelope_plan.profile_name
                    == "workspace-readonly"
                )
                assert (
                    status.diagnostics[0]["code"]
                    == "server.runtime_envelope_unavailable"
                )


@pytest.mark.anyio
async def test_agents_server_lifespan_stores_trusted_skills_metadata() -> None:
    logger = MagicMock(spec=Logger)
    loader_instance = MagicMock(name="loader_instance")
    config_instance = MagicMock(name="config_instance")
    server_instance = MagicMock(name="server_instance")
    captured_lifespan: dict[str, object] = {}
    hub = MagicMock(name="hub")
    skills_settings = TrustedSkillSettings(
        sources=(
            SkillSourceConfig(
                label="workspace",
                authority=WorkspaceSkillSourceAuthority(),
                root_path="/Users/mariano/.codex/skills",
            ),
        )
    )
    runtime_settings = _tool_settings_with_profiles(
        "workspace-readonly",
        scope=ContainerExecutionScope.RUNTIME_ENVELOPE,
    )
    tool_settings = ToolSettingsContext(
        container=runtime_settings.container,
        skills=skills_settings,
    )

    def build_fastapi(*args, **kwargs):
        app = SimpleNamespace(
            state=SimpleNamespace(),
            include_router=MagicMock(),
            add_middleware=MagicMock(),
        )
        captured_lifespan["app"] = app
        captured_lifespan["lifespan"] = kwargs["lifespan"]
        return app

    uvicorn_module = ModuleType("uvicorn")
    uvicorn_module.Config = MagicMock(return_value=config_instance)
    uvicorn_module.Server = MagicMock(return_value=server_instance)

    with patch.dict(
        sys.modules,
        {"uvicorn": uvicorn_module, "avalan.server.a2a": _fake_a2a_module()},
    ):
        with (
            patch("avalan.server.FastAPI", side_effect=build_fastapi),
            patch(
                "avalan.server.OrchestratorLoader",
                return_value=loader_instance,
            ),
            patch("avalan.server.mcp_router.MCPResourceStore"),
            patch("avalan.server.logger_replace"),
            patch.dict(os.environ, {}, clear=True),
            patch("avalan.server.uuid4", return_value=UUID(int=7)),
        ):
            server = agents_server(
                hub=hub,
                name="srv",
                version="v1",
                host="0.0.0.0",
                port=9999,
                reload=False,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=tool_settings,
                mcp_prefix="/mcp",
                openai_prefix="/openai",
                mcp_name="run",
                logger=logger,
                agent_id=None,
                participant_id=None,
            )

            assert server is server_instance

            lifespan = captured_lifespan["lifespan"]
            app = captured_lifespan["app"]

            async with lifespan(app):
                assert app.state.ctx.skills_settings is skills_settings
                metadata = app.state.skills_registry_metadata
                assert app.state.ctx.skills_registry_metadata is metadata
                assert metadata["source_labels"] == ("workspace",)
                status = app.state.server_runtime_envelope_status
                assert isinstance(status, ServerRuntimeEnvelopeStatus)
                assert status.plan is not None
                request_metadata = status.plan.run_plan.request.to_dict()[
                    "metadata"
                ]
                projected = str(request_metadata)
                assert "effective_root_sha256" in projected
                assert "/Users/mariano" not in projected
                assert "root_path" not in projected


@pytest.mark.anyio
async def test_agents_server_lifespan_clears_untrusted_remote_policy() -> None:
    logger = MagicMock(spec=Logger)
    loader_instance = MagicMock(name="loader_instance")
    config_instance = MagicMock(name="config_instance")
    server_instance = MagicMock(name="server_instance")
    captured_lifespan: dict[str, object] = {}
    hub = MagicMock(name="hub")
    tool_settings = ToolSettingsContext(
        container=ContainerToolRuntimeSettings(
            effective_settings=disabled_required_container_settings(
                ContainerSurface.SERVER
            )
        )
    )

    def build_fastapi(*args, **kwargs):
        app = SimpleNamespace(
            state=SimpleNamespace(
                remote_container_policy=RemoteContainerRequestPolicy(
                    exposed_profiles=("adhoc",)
                ),
                server_runtime_envelope_status=object(),
            ),
            include_router=MagicMock(),
            add_middleware=MagicMock(),
        )
        captured_lifespan["app"] = app
        captured_lifespan["lifespan"] = kwargs["lifespan"]
        return app

    uvicorn_module = ModuleType("uvicorn")
    uvicorn_module.Config = MagicMock(return_value=config_instance)
    uvicorn_module.Server = MagicMock(return_value=server_instance)

    with patch.dict(
        sys.modules,
        {"uvicorn": uvicorn_module, "avalan.server.a2a": _fake_a2a_module()},
    ):
        with (
            patch("avalan.server.FastAPI", side_effect=build_fastapi),
            patch(
                "avalan.server.OrchestratorLoader",
                return_value=loader_instance,
            ),
            patch("avalan.server.mcp_router.MCPResourceStore"),
            patch("avalan.server.logger_replace"),
            patch.dict(os.environ, {}, clear=True),
            patch("avalan.server.uuid4", return_value=UUID(int=7)),
        ):
            server = agents_server(
                hub=hub,
                name="srv",
                version="v1",
                host="0.0.0.0",
                port=9998,
                reload=False,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=tool_settings,
                mcp_prefix="/mcp",
                openai_prefix="/openai",
                mcp_name="run",
                logger=logger,
                agent_id=None,
                participant_id=None,
            )

            assert server is server_instance

            lifespan = captured_lifespan["lifespan"]
            app = captured_lifespan["app"]

            async with lifespan(app):
                assert not hasattr(app.state, "remote_container_policy")
                assert not hasattr(app.state, "server_runtime_envelope_status")


@pytest.mark.anyio
async def test_agents_server_lifespan_sets_mcp_description() -> None:
    logger = MagicMock(spec=Logger)
    loader_instance = MagicMock(name="loader_instance")
    resource_store_instance = MagicMock(name="resource_store")
    config_instance = MagicMock(name="config_instance")
    server_instance = MagicMock(name="server_instance")
    captured_lifespan: dict[str, object] = {}
    hub = MagicMock(name="hub")

    def build_fastapi(*args, **kwargs):
        app = SimpleNamespace(
            state=SimpleNamespace(),
            include_router=MagicMock(),
            add_middleware=MagicMock(),
        )
        captured_lifespan["app"] = app
        captured_lifespan["lifespan"] = kwargs["lifespan"]
        return app

    uvicorn_module = ModuleType("uvicorn")
    uvicorn_module.Config = MagicMock(return_value=config_instance)
    uvicorn_module.Server = MagicMock(return_value=server_instance)

    with patch.dict(
        sys.modules,
        {"uvicorn": uvicorn_module, "avalan.server.a2a": _fake_a2a_module()},
    ):
        with (
            patch("avalan.server.FastAPI", side_effect=build_fastapi),
            patch(
                "avalan.server.OrchestratorLoader",
                return_value=loader_instance,
            ),
            patch(
                "avalan.server.mcp_router.MCPResourceStore",
                return_value=resource_store_instance,
            ),
            patch("avalan.server.logger_replace"),
            patch.dict(os.environ, {}, clear=True),
            patch("avalan.server.uuid4", return_value=UUID(int=3)),
        ):
            server = agents_server(
                hub=hub,
                name="srv",
                version="v1",
                host="0.0.0.0",
                port=4321,
                reload=False,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=None,
                mcp_prefix="/mcp",
                openai_prefix="/openai",
                mcp_name="run",
                mcp_description="Describe run tool",
                logger=logger,
                agent_id=None,
                participant_id=None,
            )

            assert server is server_instance

            lifespan = captured_lifespan["lifespan"]
            app = captured_lifespan["app"]

            async with lifespan(app):
                assert app.state.mcp_tool_description == "Describe run tool"


@pytest.mark.anyio
async def test_agents_server_lifespan_sets_a2a_description() -> None:
    logger = MagicMock(spec=Logger)
    loader_instance = MagicMock(name="loader_instance")
    resource_store_instance = MagicMock(name="resource_store")
    config_instance = MagicMock(name="config_instance")
    server_instance = MagicMock(name="server_instance")
    captured_lifespan: dict[str, object] = {}
    hub = MagicMock(name="hub")

    def build_fastapi(*args, **kwargs):
        app = SimpleNamespace(
            state=SimpleNamespace(),
            include_router=MagicMock(),
            add_middleware=MagicMock(),
        )
        captured_lifespan["app"] = app
        captured_lifespan["lifespan"] = kwargs["lifespan"]
        return app

    uvicorn_module = ModuleType("uvicorn")
    uvicorn_module.Config = MagicMock(return_value=config_instance)
    uvicorn_module.Server = MagicMock(return_value=server_instance)

    with patch.dict(
        sys.modules,
        {"uvicorn": uvicorn_module, "avalan.server.a2a": _fake_a2a_module()},
    ):
        with (
            patch("avalan.server.FastAPI", side_effect=build_fastapi),
            patch(
                "avalan.server.OrchestratorLoader",
                return_value=loader_instance,
            ),
            patch(
                "avalan.server.mcp_router.MCPResourceStore",
                return_value=resource_store_instance,
            ),
            patch("avalan.server.logger_replace"),
            patch.dict(os.environ, {}, clear=True),
            patch("avalan.server.uuid4", return_value=UUID(int=4)),
        ):
            server = agents_server(
                hub=hub,
                name="srv",
                version="v1",
                host="0.0.0.0",
                port=9876,
                reload=False,
                specs_path="agent.yaml",
                settings=None,
                tool_settings=None,
                mcp_prefix="/mcp",
                openai_prefix="/openai",
                mcp_name="run",
                mcp_description=None,
                protocols={"a2a": set()},
                a2a_authentication=MagicMock(spec=A2AAuthentication),
                a2a_tool_name="execute",
                a2a_tool_description="Execute the orchestrated agent",
                logger=logger,
                agent_id=None,
                participant_id=None,
            )

            assert server is server_instance

            lifespan = captured_lifespan["lifespan"]
            app = captured_lifespan["app"]

            async with lifespan(app):
                assert app.state.a2a_tool_name == "execute"
                assert (
                    app.state.a2a_tool_description
                    == "Execute the orchestrated agent"
                )


def _tool_settings_with_profiles(
    *profiles: str,
    scope: ContainerExecutionScope = (
        ContainerExecutionScope.SHELL_CONTAINER_EXECUTION
    ),
) -> ToolSettingsContext:
    return ToolSettingsContext(
        container=ContainerToolRuntimeSettings(
            effective_settings=ContainerEffectiveSettings(
                backend=ContainerBackend.DOCKER,
                required=False,
                scope=scope,
                source=ContainerSettingsSource(
                    surface=ContainerSurface.SERVER,
                    trust_level=ContainerTrustLevel.TRUSTED_OPERATOR,
                ),
                policy_version="phase14",
                profile_registry_id="server",
                profile_name=profiles[0] if profiles else None,
                profile=(_readonly_profile(profiles[0]) if profiles else None),
                allowed_profiles=profiles,
            )
        )
    )


def _readonly_profile(name: str) -> ContainerProfile:
    return ContainerProfile.minimal_readonly(
        name=name,
        image_reference=(
            "registry.example/workspace@sha256:"
            "1111111111111111111111111111111111111111111111111111111111111111"
        ),
    )
