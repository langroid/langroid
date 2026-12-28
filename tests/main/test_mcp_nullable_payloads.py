"""MCP calls preserve explicit null arguments without changing defaults."""

import contextlib
import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest
from fastmcp import FastMCP
from jsonschema import Draft202012Validator
from mcp.types import Tool
from pydantic import BaseModel

from langroid.agent.tools.mcp import FastMCPClient
from langroid.agent.tools.mcp.fastmcp_client import _mcp_field


def _input_schema(definition: Tool) -> Dict[str, Any]:
    """The tool's input schema, under whichever name the MCP SDK uses.

    SDK v2 (fastmcp 4) renamed `inputSchema` to `input_schema` and keeps the
    old name only as a deprecation shim; SDK v1 has only the old name. This
    is the same question `langroid` itself answers, so reuse its accessor
    rather than keeping a second copy of the rule.
    """
    schema: Dict[str, Any] = _mcp_field(definition, "input_schema", "inputSchema")
    return schema


@pytest.mark.parametrize(
    "schema, expected",
    [
        # A null branch in a union, the shape fastmcp emits for `int | None`.
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, True),
        ({"oneOf": [{"type": "integer"}, {"type": "null"}]}, True),
        # A union with no null branch is still fully type-constrained.
        ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, False),
        # `type` as a list.
        ({"type": ["integer", "null"]}, True),
        ({"type": ["integer", "string"]}, False),
        ({"type": "null"}, True),
        ({"type": "integer"}, False),
        ({"type": "object", "properties": {}}, False),
        # An explicit `type` must hold whatever else the node says.
        ({"type": "integer", "anyOf": [{"type": "null"}]}, False),
        # Sibling keywords all have to hold: a null branch in the union does
        # not help when the enum alongside it excludes null.
        ({"anyOf": [{"type": "integer"}, {"type": "null"}], "enum": [1, 2]}, False),
        # `oneOf` means EXACTLY one branch may match; null matches both here.
        ({"oneOf": [{}, {"type": "null"}]}, False),
        # `allOf` requires every branch to hold, at any branch count.
        ({"allOf": [{"type": ["integer", "null"]}, {}]}, True),
        ({"allOf": [{"type": ["integer", "null"]}, {"type": "integer"}]}, False),
        ({"allOf": [{"type": "null"}]}, True),
        # enum / const.
        ({"enum": ["a", None]}, True),
        ({"enum": ["a", "b"]}, False),
        ({"const": None}, True),
        ({"const": "a"}, False),
        # A boolean in place of a schema: `true` accepts anything,
        # `false` rejects everything, null included.
        (True, True),
        (False, False),
        # No constraint at all accepts null.
        ({}, True),
        # A schema we cannot read at all falls back to dropping the
        # null, which is what `exclude_none=True` always did.
        ("not-a-schema", False),
        (None, False),
    ],
)
def test_schema_allows_null(schema: object, expected: bool) -> None:
    """Nullability is read from the server's schema, shape by shape."""
    # Imported here, not at module scope: a module-scope import of a private
    # helper turns the whole file into one collection error on a tree without
    # the fix, which would make counter-verification vacuous.
    from langroid.agent.tools.mcp.fastmcp_client import _schema_allows_null

    assert _schema_allows_null(schema, {}) is expected


def test_schema_allows_null_resolves_refs_anywhere_in_the_document() -> None:
    """A $ref may point anywhere into the document, not only into $defs."""
    from langroid.agent.tools.mcp.fastmcp_client import _schema_allows_null

    root = {
        "type": "object",
        "properties": {
            "config": {"$defs": {"Count": {"type": "integer"}}},
            "n": {"$ref": "#/properties/config/$defs/Count"},
            "m": {
                "anyOf": [
                    {"$ref": "#/properties/config/$defs/Count"},
                    {"type": "null"},
                ]
            },
        },
    }
    props = root["properties"]
    assert _schema_allows_null(props["n"], root) is False
    assert _schema_allows_null(props["m"], root) is True


def test_schema_allows_null_follows_refs_and_breaks_cycles() -> None:
    from langroid.agent.tools.mcp.fastmcp_client import _schema_allows_null

    root = {
        "$defs": {
            "Nullable": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "Plain": {"type": "integer"},
            "Loop": {"$ref": "#/$defs/Loop"},
        }
    }
    assert _schema_allows_null({"$ref": "#/$defs/Nullable"}, root) is True
    assert _schema_allows_null({"$ref": "#/$defs/Plain"}, root) is False
    # A cycle and a dangling $ref both fall back to dropping the null,
    # rather than recursing forever or guessing that null is allowed.
    assert _schema_allows_null({"$ref": "#/$defs/Loop"}, root) is False
    assert _schema_allows_null({"$ref": "#/$defs/Missing"}, root) is False


class _RecordingHandler(BaseHTTPRequestHandler):
    """Records every path requested, and answers a nullable JSON schema.

    `hits` is set on the subclass per test. Answering `{"type": "null"}`
    rather than an error is what makes the tests discriminating: a followed
    reference yields True, a refused one False.
    """

    hits: List[str] = []

    def do_GET(self) -> None:  # noqa: N802
        type(self).hits.append(self.path)
        body = json.dumps({"type": "null"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


@contextlib.contextmanager
def _recording_server() -> Iterator[Tuple[str, List[str]]]:
    """A loopback HTTP server, as ``(base_url, hits)``.

    Loopback-only, so the test needs no network and reaches nothing outside
    the machine. The listening socket is closed on the way out:
    ``shutdown()`` only stops ``serve_forever()``.
    """
    hits: List[str] = []
    handler = type("Handler", (_RecordingHandler,), {"hits": hits})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", hits
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.fixture
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a configured HTTP proxy out of the way of a loopback request.

    `jsonschema`'s default retriever goes through `urllib.request`, which
    honours `HTTP_PROXY`. In an environment that sets one without a matching
    `NO_PROXY`, a loopback `$ref` would be sent to the proxy and fail --
    producing zero hits and a caught exception, so the assertions below would
    pass even with the fix reverted. Exempting loopback keeps the premise
    assertion in `test_...does_not_fetch_a_remote_ref` able to fail loudly.
    """
    for var in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def test_schema_allows_null_does_not_fetch_a_remote_ref(no_proxy: None) -> None:
    """A `$ref` to an http URL must not be retrieved.

    An MCP server writes its own `inputSchema`, so a remote or compromised
    server controls every `$ref` in it, and `_schema_allows_null` runs over
    every property while the tools are being LOADED -- before any tool is
    called. `jsonschema`'s default retriever would fetch the URL, letting
    the server make this host issue requests from its own network position
    and block on a fetch the server holds open.

    Two phases, because "no hits" on its own is also what a blocked or
    unreachable request looks like, and that would let this pass vacuously:

    1. PREMISE -- the default retriever, with no registry, really does reach
       this listener and really does read `{"type": "null"}` from it. If
       anything in the environment stops that, this assertion fails rather
       than making the next one pass for the wrong reason.
    2. The actual check -- `_schema_allows_null` on the same URL records no
       hit and answers False.
    """
    from langroid.agent.tools.mcp.fastmcp_client import _schema_allows_null

    with _recording_server() as (base, hits):
        # Phase 1: premise.
        with warnings.catch_warnings():
            # jsonschema warns that this default is a security risk, which is
            # the entire point of the fix; here we are exercising it on purpose.
            warnings.simplefilter("ignore", DeprecationWarning)
            premise = Draft202012Validator({}).evolve(
                schema={"$ref": f"{base}/premise"}
            )
            premise_allows_null = bool(premise.is_valid(None))
        assert hits == ["/premise"], (
            "the default retriever did not reach the loopback listener, so "
            f"this test cannot tell a refusal from a failure: hits={hits}"
        )
        assert premise_allows_null is True, (
            "the default retriever reached the listener but did not read a "
            "nullable schema from it; the premise is broken"
        )
        hits.clear()

        # Phase 2: the fix.
        allows_null = _schema_allows_null({"$ref": f"{base}/hostile"}, {})

    assert hits == [], f"the remote $ref was fetched: {hits}"
    assert allows_null is False


def test_schema_allows_null_does_not_read_a_file_ref(tmp_path: Path) -> None:
    """A `$ref` to a `file://` URL must not be opened.

    Same sink as the remote-fetch test, and the same attacker: the default
    retriever opens `file://` URLs with the process's own permissions, which
    leaks whether a local path exists and whether its contents validate.
    The file holds a valid `{"type": "null"}` schema, so following the
    reference would return True.
    """
    from langroid.agent.tools.mcp.fastmcp_client import _schema_allows_null

    target = tmp_path / "local-schema.json"
    target.write_text(json.dumps({"type": "null"}))
    # Control: the file really is readable and really is a nullable schema,
    # so False below means "not retrieved", not "retrieved something useless".
    assert json.loads(target.read_text()) == {"type": "null"}
    assert _schema_allows_null(json.loads(target.read_text()), {}) is True

    assert _schema_allows_null({"$ref": target.as_uri()}, {}) is False


def test_nullable_field_names_does_not_fetch_remote_refs(no_proxy: None) -> None:
    """The whole-schema entry point must not fetch either.

    `_schema_allows_null` is reached through `_nullable_field_names`, which is
    what the tool-loading path actually calls, so pin the behaviour there too:
    one ordinary property alongside a hostile one, to show that refusing the
    reference does not disturb the rest of the schema.

    The listener answers `{"type": "null"}`, so a followed reference would put
    `hostile` in the returned set as well -- that is what makes the expected
    `{"ok"}` discriminating, not merely "nothing crashed".
    """
    from langroid.agent.tools.mcp.fastmcp_client import _nullable_field_names

    with _recording_server() as (base, hits):
        properties = {
            "ok": {"type": ["integer", "null"]},
            "hostile": {"$ref": f"{base}/schema"},
        }
        root = {"type": "object", "properties": properties}
        nullable = _nullable_field_names(properties, root)

    assert hits == [], f"the remote $ref was fetched: {hits}"
    # The in-document property is unaffected; only the hostile one is dropped.
    assert nullable == {"ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize("persist_connection", [False, True])
@pytest.mark.parametrize("tool_name", ["required_value", "optional_value"])
async def test_explicit_null_reaches_mcp_tool(
    persist_connection: bool, tool_name: str
) -> None:
    server = FastMCP("NullableArguments")

    @server.tool()
    def required_value(value: int | None) -> str:
        return "null" if value is None else str(value)

    @server.tool()
    def optional_value(value: int | None = 7) -> str:
        return "null" if value is None else str(value)

    async with FastMCPClient(server, persist_connection=persist_connection) as client:
        tool = await client.get_tool_async(tool_name)
        assert (
            await tool.model_validate_json('{"value": null}').handle_async() == "null"
        )
        assert await tool(value=3).handle_async() == "3"
        if tool_name == "optional_value":
            assert await tool().handle_async() == "7"


@pytest.mark.asyncio
async def test_nested_null_arguments_reach_mcp_tool() -> None:
    class Entry(BaseModel):
        value: int | None
        limit: int = 7
        label: str = "fallback"

    server = FastMCP("NestedNullableArguments")

    @server.tool()
    def inspect_entries(entry: Entry, entries: list[Entry], raw: dict) -> str:
        return json.dumps(
            {
                "entry": entry.model_dump(),
                "entries": [item.model_dump() for item in entries],
                "raw": raw,
            }
        )

    async with FastMCPClient(server) as client:
        definition = await client.get_mcp_tool_async("inspect_entries")
        assert definition is not None
        # A server may omit default annotations for optional parameters.
        entry_schema = Entry.model_json_schema()
        del entry_schema["properties"]["label"]["default"]
        # MCP SDK v2 (fastmcp 4) renamed this field to `input_schema` and
        # keeps `inputSchema` only as a deprecation shim.
        input_schema = _input_schema(definition)
        input_schema["properties"]["entry"] = entry_schema
        input_schema["properties"]["entries"]["items"] = entry_schema
        tool = client.tool_model_from_mcp_tool(definition)
        arguments = {
            "entry": {"value": None},
            "entries": [{"value": None}, {"value": 3}],
            "raw": {"value": None, "items": [None]},
        }
        result = await tool(**arguments).handle_async()
        assert json.loads(result) == {
            "entry": {"value": None, "limit": 7, "label": "fallback"},
            "entries": [
                {"value": None, "limit": 7, "label": "fallback"},
                {"value": 3, "limit": 7, "label": "fallback"},
            ],
            "raw": arguments["raw"],
        }


@pytest.mark.asyncio
async def test_null_for_non_nullable_optional_uses_the_default() -> None:
    """A null for a param the server does NOT declare nullable is dropped.

    Strict tool calling is the default for OpenAI models, and
    `format_schema_for_strict` removes every default and marks every property
    required -- so the model's only way to say "use the default" is to emit
    `null`. Forwarding that null makes the server reject the call.

    This is the behavior `exclude_none=True` already had, so it passes with
    and without the fix: it is a no-regression guard, not evidence for the
    fix. Its value is that the obvious "preserve every explicit null" fix
    breaks it.
    """
    server = FastMCP("NonNullableOptional")

    @server.tool()
    def repeat(word: str, times: int = 2) -> str:
        return " ".join([word] * times)

    async with FastMCPClient(server) as client:
        tool = await client.get_tool_async("repeat")
        # Precondition: the server declares `times` as a plain integer, so a
        # null for it is NOT a valid argument.
        definition = await client.get_mcp_tool_async("repeat")
        assert definition is not None
        schema = _input_schema(definition)
        assert schema["properties"]["times"]["type"] == "integer"
        assert await tool(word="hi", times=None).handle_async() == "hi hi"
        # Assignment is the other route to an explicitly-set None, since
        # ToolMessage sets validate_assignment=True.
        msg = tool(word="hi", times=3)
        msg.times = None
        assert await msg.handle_async() == "hi hi"


@pytest.mark.asyncio
async def test_null_for_non_nullable_nested_field_uses_the_default() -> None:
    """The same rule applies inside a nested model parameter."""

    class Entry(BaseModel):
        value: int | None
        limit: int = 7

    server = FastMCP("NestedNonNullable")

    @server.tool()
    def inspect_entry(entry: Entry) -> str:
        return json.dumps(entry.model_dump())

    async with FastMCPClient(server) as client:
        tool = await client.get_tool_async("inspect_entry")
        result = await tool(entry={"value": None, "limit": None}).handle_async()
        # `value` is nullable and survives; `limit` is not, so it falls back.
        assert json.loads(result) == {"value": None, "limit": 7}


@pytest.mark.asyncio
async def test_mcp_tool_subclass_keeps_non_null_default() -> None:
    """A subclass that overrides a default still sends that default.

    Another no-regression guard: it passes with and without the fix.
    """
    server = FastMCP("CustomDefaults")

    @server.tool()
    def optional_value(value: int | None = 7) -> int | None:
        return value

    async with FastMCPClient(server) as client:
        tool = await client.get_tool_async("optional_value")

        class CustomTool(tool):  # type: ignore
            value: int | None = 11

        assert await CustomTool().handle_async() == "11"


@pytest.mark.asyncio
async def test_renamed_null_argument_reaches_mcp_tool() -> None:
    server = FastMCP("RenamedNullableArguments")

    @server.tool()
    def lookup(id: int | None) -> str:
        return "null" if id is None else str(id)

    async with FastMCPClient(server) as client:
        tool = await client.get_tool_async("lookup")
        assert await tool(id__=None).handle_async() == "null"
