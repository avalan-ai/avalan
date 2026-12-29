from unittest import IsolatedAsyncioTestCase, main, skipIf
from unittest.mock import patch

from avalan.entities import ToolCallContext
from avalan.tool.code import HAS_CODE_DEPENDENCIES, CodeTool


@skipIf(not HAS_CODE_DEPENDENCIES, "RestrictedPython not installed")
class CodeToolTestCase(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tool = CodeTool()

    async def test_exec(self):
        result = await self.tool(
            "def run(): return 1 + 1", context=ToolCallContext()
        )
        self.assertEqual(result, "2")

    async def test_exec_with_args(self):
        result = await self.tool(
            """
def run(name: str, stars: int):
    return f"Hello {name} with {stars} stars!"
        """,
            "Leo Messi",
            context=ToolCallContext(),
            stars=3,
        )
        self.assertEqual(result, "Hello Leo Messi with 3 stars!")

    async def test_restricted_builtin(self):
        with self.assertRaises(NameError):
            await self.tool("open('f', 'w')", context=ToolCallContext())

    async def test_missing_restrictions_prevent_execution(self) -> None:
        for name in (
            "compile_restricted",
            "RestrictingNodeTransformer",
            "safe_globals",
        ):
            with (
                self.subTest(name=name),
                patch(f"avalan.tool.code.{name}", None),
            ):
                with self.assertRaisesRegex(RuntimeError, "RestrictedPython"):
                    await self.tool(
                        "def run(): return 1", context=ToolCallContext()
                    )

    async def test_exec_tuple_args(self):
        result = await self.tool(
            """
def run(a: str, *, b: int):
    return f"{a}-{b}"
            """,
            ("x",),
            {"b": 2},
            context=ToolCallContext(),
        )
        self.assertEqual(result, "x-2")

    async def test_exec_tuple_dict_args(self):
        result = await self.tool(
            """
def run(*, x: int):
    return x * 2
            """,
            {"x": 3},
            {},
            context=ToolCallContext(),
        )
        self.assertEqual(result, "6")


if __name__ == "__main__":
    main()
