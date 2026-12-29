import sys
from logging import Logger
from types import ModuleType
from unittest import TestCase
from unittest.mock import MagicMock, patch

from avalan.server import A2AAuthentication, agents_server


class AgentsServerHttpTestCase(TestCase):
    def setUp(self) -> None:
        self.addCleanup(patch.stopall)

    def _install_modules(self) -> dict[str, ModuleType]:
        FastAPI = MagicMock()
        fastapi_mod = ModuleType("fastapi")
        fastapi_mod.FastAPI = FastAPI
        fastapi_mod.HTTPException = Exception

        uvicorn_mod = ModuleType("uvicorn")
        uvicorn_mod.Config = MagicMock()
        uvicorn_mod.Server = MagicMock()

        chat_mod = ModuleType("avalan.server.routers.chat")
        chat_mod.router = MagicMock(name="chat_router")
        engine_mod = ModuleType("avalan.server.routers.engine")
        engine_mod.router = MagicMock(name="engine_router")
        responses_mod = ModuleType("avalan.server.routers.responses")
        responses_mod.router = MagicMock(name="responses_router")
        flow_mod = ModuleType("avalan.server.routers.flow")
        flow_mod.router = MagicMock(name="flow_router")
        a2a_mod = ModuleType("avalan.server.a2a")
        a2a_mod.install_a2a_routes = MagicMock(name="install_a2a_routes")

        modules = {
            "fastapi": fastapi_mod,
            "uvicorn": uvicorn_mod,
            "avalan.server.routers.chat": chat_mod,
            "avalan.server.routers.engine": engine_mod,
            "avalan.server.routers.responses": responses_mod,
            "avalan.server.routers.flow": flow_mod,
            "avalan.server.a2a": a2a_mod,
        }

        self.FastAPI = FastAPI
        self.Config = uvicorn_mod.Config
        self.Server = uvicorn_mod.Server
        self.chat_router = chat_mod.router
        self.engine_router = engine_mod.router
        self.responses_router = responses_mod.router
        self.flow_router = flow_mod.router
        self.install_a2a_routes = a2a_mod.install_a2a_routes

        return modules

    def test_agents_server_constructs_server(self) -> None:
        modules = self._install_modules()

        logger = MagicMock(spec=Logger)
        logger.handlers = []
        logger.level = 0
        logger.propagate = False

        app = MagicMock()
        app.include_router = MagicMock()
        app.add_middleware = MagicMock()
        self.FastAPI.return_value = app

        mcp_router = MagicMock(name="mcp_router")

        config_instance = MagicMock()
        server_instance = MagicMock()
        self.Config.return_value = config_instance
        self.Server.return_value = server_instance

        with patch.dict(sys.modules, modules):
            with (
                patch("avalan.server.FastAPI", self.FastAPI),
                patch(
                    "avalan.server.mcp_router.create_router",
                    return_value=mcp_router,
                ) as create_router,
                patch("avalan.server.logger_replace"),
            ):
                result = agents_server(
                    hub=MagicMock(),
                    name="srv",
                    version="v",
                    host="h",
                    port=8080,
                    reload=False,
                    specs_path=None,
                    settings=MagicMock(),
                    tool_settings=None,
                    mcp_prefix="/m",
                    openai_prefix="/o",
                    mcp_name="run",
                    mcp_description=None,
                    logger=logger,
                )

        self.assertIs(result, self.Server.return_value)
        self.FastAPI.assert_called_once()
        create_router.assert_called_once_with()
        app.include_router.assert_any_call(self.chat_router, prefix="/o")
        app.include_router.assert_any_call(self.responses_router, prefix="/o")
        app.include_router.assert_any_call(self.engine_router)
        self.install_a2a_routes.assert_not_called()
        app.include_router.assert_any_call(mcp_router, prefix="/m")
        self.Config.assert_called_once_with(
            app, host="h", port=8080, reload=False
        )
        self.Server.assert_called_once_with(config_instance)

    def test_agents_server_custom_a2a_prefix(self) -> None:
        modules = self._install_modules()

        logger = MagicMock(spec=Logger)
        logger.handlers = []
        logger.level = 0
        logger.propagate = False

        app = MagicMock()
        app.include_router = MagicMock()
        app.add_middleware = MagicMock()
        self.FastAPI.return_value = app

        mcp_router = MagicMock(name="mcp_router")
        interaction_configuration = MagicMock(name="interaction_configuration")
        authentication = MagicMock(spec=A2AAuthentication)
        interaction_events: list[str] = []
        self.install_a2a_routes.side_effect = lambda *_args, **_kwargs: (
            interaction_events.append("routes")
        )

        with patch.dict(sys.modules, modules):
            with (
                patch("avalan.server.FastAPI", self.FastAPI),
                patch(
                    "avalan.server.mcp_router.create_router",
                    return_value=mcp_router,
                ),
                patch(
                    "avalan.server.configure_server_interactions",
                    side_effect=lambda target, configuration: (
                        interaction_events.append("configured")
                    ),
                ) as configure_interactions,
                patch("avalan.server.logger_replace"),
            ):
                agents_server(
                    hub=MagicMock(),
                    name="srv",
                    version="v",
                    host="h",
                    port=8080,
                    reload=False,
                    specs_path=None,
                    settings=MagicMock(),
                    tool_settings=None,
                    mcp_prefix="/m",
                    openai_prefix="/o",
                    a2a_prefix="/custom",
                    protocols={"a2a": set()},
                    a2a_authentication=authentication,
                    mcp_name="run",
                    mcp_description=None,
                    interaction_configuration=interaction_configuration,
                    logger=logger,
                )

        configure_interactions.assert_called_once_with(
            app,
            interaction_configuration,
        )
        self.assertEqual(interaction_events, ["configured", "routes"])
        self.install_a2a_routes.assert_called_once_with(
            app,
            prefix="/custom",
            a2a_authentication=authentication,
            name="run",
            description=None,
        )

    def test_agents_server_cors_options(self) -> None:
        modules = self._install_modules()

        logger = MagicMock(spec=Logger)
        logger.handlers = []
        logger.level = 0
        logger.propagate = False

        app = MagicMock()
        app.include_router = MagicMock()
        app.add_middleware = MagicMock()
        self.FastAPI.return_value = app

        with patch.dict(sys.modules, modules):
            with (
                patch("avalan.server.FastAPI", self.FastAPI),
                patch(
                    "avalan.server.mcp_router.create_router",
                    return_value=MagicMock(),
                ),
                patch("avalan.server.logger_replace"),
            ):
                agents_server(
                    hub=MagicMock(),
                    name="srv",
                    version="v",
                    host="h",
                    port=1,
                    reload=False,
                    specs_path=None,
                    settings=MagicMock(),
                    tool_settings=None,
                    mcp_prefix="/m",
                    openai_prefix="/o",
                    mcp_name="run",
                    mcp_description=None,
                    logger=logger,
                    allow_origins=["*"],
                    allow_methods=["GET"],
                    allow_headers=["X"],
                    allow_credentials=True,
                )

        app.add_middleware.assert_called_once()

    def test_agents_server_protocol_filtering(self) -> None:
        modules = self._install_modules()

        logger = MagicMock(spec=Logger)
        logger.handlers = []
        logger.level = 0
        logger.propagate = False

        app = MagicMock()
        app.include_router = MagicMock()
        app.add_middleware = MagicMock()
        self.FastAPI.return_value = app

        with patch.dict(sys.modules, modules):
            with (
                patch("avalan.server.FastAPI", self.FastAPI),
                patch("avalan.server.logger_replace"),
                patch(
                    "avalan.server.mcp_router.create_router",
                    return_value=MagicMock(),
                ) as create_router,
            ):
                agents_server(
                    hub=MagicMock(),
                    name="srv",
                    version="v",
                    host="h",
                    port=8080,
                    reload=False,
                    specs_path=None,
                    settings=MagicMock(),
                    tool_settings=None,
                    mcp_prefix="/m",
                    openai_prefix="/o",
                    protocols={"openai": {"responses"}, "flow": set()},
                    mcp_name="run",
                    mcp_description=None,
                    logger=logger,
                )

        app.include_router.assert_any_call(self.responses_router, prefix="/o")
        app.include_router.assert_any_call(self.flow_router, prefix="/flows")
        app.include_router.assert_any_call(self.engine_router)
        for args, _ in app.include_router.call_args_list:
            self.assertNotEqual(args[0], self.chat_router)
        self.install_a2a_routes.assert_not_called()
        create_router.assert_not_called()
