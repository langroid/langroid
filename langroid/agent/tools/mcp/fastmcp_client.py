import asyncio
import datetime
import inspect
import logging
import os
import re
from base64 import b64decode
from io import BytesIO
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    NoReturn,
    Optional,
    Set,
    Tuple,
    Type,
    TypeAlias,
    Union,
    cast,
)

from dotenv import load_dotenv
from fastmcp.client import Client
from fastmcp.client.roots import (
    RootsHandler,
    RootsList,
)
from fastmcp.client.sampling import SamplingHandler
from fastmcp.client.transports import ClientTransport, StdioTransport

try:
    # Optional transports; import guarded for environments without uvx/npx
    from fastmcp.client.transports import NpxStdioTransport, UvxStdioTransport
except Exception:  # pragma: no cover - optional
    NpxStdioTransport = tuple()  # type: ignore
    UvxStdioTransport = tuple()  # type: ignore
from anyio import ClosedResourceError
from fastmcp.server import FastMCP
from jsonschema import Draft202012Validator
from mcp.client.session import (
    LoggingFnT,
    MessageHandlerFnT,
)
from referencing import Registry

try:
    # MCP SDK v1, i.e. fastmcp 2.x and 3.x. `MCPError` is the SDK v2 spelling,
    # fastmcp 4's. mypy only ever sees ONE of the two SDKs, so whichever name
    # the installed one lacks is an error on a branch that will not run --
    # BOTH imports therefore need the suppression, not just the second.
    from mcp.shared.exceptions import McpError  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - only one branch runs per install
    from mcp.shared.exceptions import (  # type: ignore[attr-defined,no-redef]
        MCPError as McpError,
    )

from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
    Tool,
)
from pydantic import AnyUrl, BaseModel, Field, create_model

from langroid.agent.base import Agent
from langroid.agent.chat_document import ChatDocument
from langroid.agent.tool_message import ToolMessage
from langroid.parsing.file_attachment import FileAttachment

load_dotenv()  # load environment variables from .env

# Concrete server/transport spec accepted by fastmcp.Client
FastMCPServerConcrete: TypeAlias = str | FastMCP[Any] | ClientTransport | AnyUrl
# Public spec we accept: concrete spec or a zero-arg factory returning a spec
FastMCPServerSpec: TypeAlias = (
    FastMCPServerConcrete | Callable[[], FastMCPServerConcrete]
)

# Sentinel marking a $defs entry that is currently being resolved into a model,
# used to break reference cycles when converting JSON-Schema $ref nodes.
_REF_IN_PROGRESS = object()


class _RemoteRefRefused(Exception):
    """A ``$ref`` pointed outside the document and was not retrieved."""


def _refuse_remote_ref(uri: str) -> NoReturn:
    """Registry retriever that never leaves the process.

    Args:
        uri: The reference `jsonschema` wanted to retrieve.

    Raises:
        _RemoteRefRefused: Always.
    """
    raise _RemoteRefRefused(uri)


# `jsonschema`'s DEFAULT retriever fetches any `$ref` it does not already know,
# including `http://`, `https://` and `file://` URLs -- it warns that this "can
# be a security vulnerability" and plans to make it an error. An MCP server
# describes its own tools, so its `inputSchema` is attacker-controlled whenever
# the server is remote or compromised, and `_schema_allows_null` runs over every
# property while the tools are being LOADED, before any tool is called. Left on
# the default, a `tools/list` answer could make the Langroid host issue requests
# from its own network position (reaching services bound to its loopback
# interface), open local files with the process's permissions, and block on a
# fetch the server holds open -- freezing a shared event loop for every user.
#
# This registry has NO resources and a retriever that always raises, so nothing
# outside the document is ever fetched. A `$ref` into the document itself still
# resolves: the root schema is the base resource, and in-document pointers never
# reach the retriever. A `$ref` that leaves the document now raises, which
# `_schema_allows_null` already treats as "not nullable" -- the same answer it
# has always given a dangling reference.
_NO_REMOTE_REFS: Registry = Registry(retrieve=_refuse_remote_ref)  # type: ignore[call-arg]


def _schema_allows_null(schema: Any, root: Dict[str, Any]) -> bool:
    """Whether one parameter's MCP input schema accepts a JSON ``null``.

    This is a question about the SERVER's schema, not about the Langroid model
    built from it: `_schema_to_field` wraps every non-required parameter in
    `Optional[...]` regardless of nullability, so the generated annotation
    cannot answer it.

    The question is answered by actually validating ``null`` against the
    schema, rather than by inspecting keywords: null's validity depends on
    every sibling keyword at once (an ``anyOf`` with a null branch is still
    not nullable next to ``"enum": [1, 2]``), on ``oneOf`` matching exactly
    one branch, and on ``$ref`` resolution -- an approximation of those rules
    gets each of them wrong in a different way. ``jsonschema`` is always
    importable here: ``mcp``, which ``fastmcp`` requires, depends on it.

    `root` is the document ``$ref`` pointers are written against, so a
    reference anywhere into it resolves -- not only into its ``$defs``.

    A schema that cannot be evaluated at all -- malformed, dangling ``$ref``,
    reference cycle, or a ``$ref`` that points OUTSIDE the document (see
    `_NO_REMOTE_REFS`, which refuses to retrieve one) -- counts as NOT nullable.
    That is the conservative answer: the null is then dropped, exactly as the
    previous `exclude_none=True` behavior did, so a schema we cannot read can
    never turn a working call into a rejected one.

    Args:
        schema: The JSON-Schema node for a single parameter.
        root: The enclosing document, for resolving ``$ref`` pointers.

    Returns:
        True if a ``null`` for this parameter is valid under `schema`.
    """
    # JSON Schema allows a boolean in place of a schema object: `true` accepts
    # every value, `false` rejects every value, null included.
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict):
        return False
    try:
        # `evolve` keeps the validator's resolution context anchored at `root`
        # while validating the parameter's own node. `registry` replaces
        # `jsonschema`'s fetch-anything default; see `_NO_REMOTE_REFS`.
        validator = Draft202012Validator(root, registry=_NO_REMOTE_REFS).evolve(
            schema=schema
        )
        return bool(validator.is_valid(None))
    except Exception:
        # Unresolvable reference, or RecursionError from a self-referential
        # $ref chain. Fall back to the old drop-the-null behavior.
        return False


def _mcp_field(obj: Any, snake: str, camel: str, default: Any = None) -> Any:
    """One field of an ``mcp.types`` model, under whichever name it carries.

    MCP SDK v2 (the SDK ``fastmcp>=4`` is built on) renamed every camelCase
    model field to snake_case: ``Tool.inputSchema`` became
    ``Tool.input_schema``, ``CallToolResult.isError`` became ``is_error``, and
    so on. The old names still resolve there, but only through a shim that
    emits a ``FastMCPDeprecationWarning`` on every access and is slated for
    removal in FastMCP 5. SDK v1 (``fastmcp`` 2.x and 3.x, which this package's
    ``fastmcp>=2.2.5`` floor still admits) has only the camelCase name.

    Reading the snake_case name first therefore gets the modern field with no
    warning, and falls back to the only name the older SDK offers.

    Args:
        obj: The ``mcp.types`` model instance to read.
        snake: The field's MCP SDK v2 name.
        camel: The field's MCP SDK v1 name.
        default: Returned when neither name is present.

    Returns:
        The field's value, or `default`.
    """
    sentinel = object()
    value = getattr(obj, snake, sentinel)
    if value is not sentinel:
        return value
    return getattr(obj, camel, default)


def _nullable_field_names(properties: Dict[str, Any], root: Dict[str, Any]) -> Set[str]:
    """Names of the properties in `properties` whose schema accepts null."""
    return {
        name for name, schema in properties.items() if _schema_allows_null(schema, root)
    }


def _none_exclusions(value: Any) -> Dict[Any, Any]:
    """Build a `model_dump` exclusion map for `None` values not to be sent.

    A `None` is dropped when either:

    - the field was never set, so the `None` is just the Optional placeholder
      `_schema_to_field` gives every non-required parameter; or
    - the field WAS set, but the MCP server's schema for it does not accept
      null. Under strict tool calling (the default for OpenAI models)
      `format_schema_for_strict` removes every default and marks every property
      required, so the model has no way to say "use the default" except to emit
      `null`. Forwarding those nulls makes the server reject the call.

    An explicitly supplied `None` for a parameter the server declares nullable
    is preserved: that is a real argument, and dropping it silently substituted
    the default. Recurses through nested models and containers so the same rule
    applies at every depth, since `format_schema_for_strict` rewrites nested
    objects too.

    Args:
        value: A model, container, or scalar from the tool-message tree.

    Returns:
        A pydantic `exclude` map (nested dicts for nested models/containers).
    """
    exclusions: Dict[Any, Any] = {}
    if isinstance(value, BaseModel):
        nullable: Optional[Set[str]] = getattr(
            type(value), "_mcp_nullable_fields", None
        )
        for name, item in value:
            if item is None:
                unset = name not in value.model_fields_set
                # When nullability is unknown, keep an explicitly set None:
                # that is the argument the caller actually supplied.
                not_nullable = nullable is not None and name not in nullable
                if unset or not_nullable:
                    exclusions[name] = True
                continue
            nested = _none_exclusions(item)
            if nested:
                exclusions[name] = nested
    elif isinstance(value, (list, tuple, dict)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            nested = _none_exclusions(item)
            if nested:
                exclusions[key] = nested
    return exclusions


class FastMCPClient:
    """A client for interacting with a FastMCP server.

    Provides async context manager functionality to safely manage resources.
    """

    logger = logging.getLogger(__name__)
    _cm: Optional[Client[ClientTransport]] = None
    client: Optional[Client[ClientTransport]] = None
    read_timeout_seconds: datetime.timedelta | None = None

    def __init__(
        self,
        server: FastMCPServerSpec,
        persist_connection: bool = False,
        forward_images: bool = True,
        forward_text_resources: bool = False,
        forward_blob_resources: bool = False,
        sampling_handler: SamplingHandler | None = None,  # type: ignore
        roots: RootsList | RootsHandler | None = None,  # type: ignore
        log_handler: LoggingFnT | None = None,
        message_handler: MessageHandlerFnT | None = None,
        read_timeout_seconds: datetime.timedelta | None = None,
        tool_name_prefix: str | None = None,
    ) -> None:
        """Initialize the FastMCPClient.

        Args:
            server: FastMCP server or path to such a server
            tool_name_prefix: Optional namespace prepended to generated Langroid
                tool names as ``<prefix>__<server-tool-name>``. Calls to the MCP
                server continue to use its original tool name.
        """
        self.server = server
        self.client = None
        self._cm = None
        self.sampling_handler = sampling_handler
        self.roots = roots
        self.log_handler = log_handler
        self.message_handler = message_handler
        # Default a slightly larger read timeout for stdio transports on first
        # connects. Allows flaky subprocess servers a bit more time to boot.
        if read_timeout_seconds is None:
            try:
                default_secs = int(os.getenv("LANGROID_MCP_READ_TIMEOUT", "15"))
                self.read_timeout_seconds = datetime.timedelta(seconds=default_secs)
            except Exception:
                self.read_timeout_seconds = None
        else:
            self.read_timeout_seconds = read_timeout_seconds
        if tool_name_prefix is not None and (
            not isinstance(tool_name_prefix, str)
            or re.fullmatch(r"[a-zA-Z0-9_]+", tool_name_prefix) is None
        ):
            raise ValueError(
                "tool_name_prefix must fully match the ASCII pattern " "[a-zA-Z0-9_]+"
            )
        self.persist_connection = persist_connection
        self.forward_text_resources = forward_text_resources
        self.forward_blob_resources = forward_blob_resources
        self.forward_images = forward_images
        self.tool_name_prefix = tool_name_prefix

    async def __aenter__(self) -> "FastMCPClient":
        """Enter the async context manager and connect inner client.

        Always obtain a fresh transport/spec via a factory, then connect.
        If the session initialization fails due to a transient stdio issue
        (e.g., ClosedResourceError / connection closed), retry once with a
        new transport instance for better resilience across fastmcp/mcp
        versions and server launch timing.
        """
        # Always normalize to a server factory and create a fresh spec
        server_factory = self._as_server_factory(self.server)

        # Configurable retry/backoff for transient stdio startup races.
        max_retries = int(os.getenv("LANGROID_MCP_CONNECT_RETRIES", "6"))
        try:
            backoff_base = float(os.getenv("LANGROID_MCP_CONNECT_BACKOFF_BASE", "0.35"))
        except Exception:
            backoff_base = 0.35

        last_err: Optional[BaseException] = None
        for attempt in range(1, max_retries + 1):
            server_spec: FastMCPServerConcrete = server_factory()
            # create inner client context manager
            self._cm = Client(  # type: ignore[assignment]
                server_spec,
                sampling_handler=self.sampling_handler,
                roots=self.roots,
                log_handler=self.log_handler,
                message_handler=self.message_handler,
                timeout=self.read_timeout_seconds,
            )
            try:
                # actually enter it (opens the session)
                self.client = await self._cm.__aenter__()  # type: ignore
                return self
            except (ClosedResourceError, McpError) as e:
                # Common transient failures when a subprocess exits early or
                # closes during initialize. Retry once with a fresh transport.
                self.logger.warning(
                    "FastMCPClient connect attempt %s failed: %s. Retrying...",
                    attempt,
                    e,
                )
                last_err = e
                # ensure we reset _cm/client before retry
                try:
                    if self._cm is not None:
                        await self._cm.__aexit__(None, None, None)  # type: ignore
                except Exception:
                    pass
                self._cm = None
                self.client = None
                # brief backoff to allow server process to finish booting
                try:
                    await asyncio.sleep(min(backoff_base * (2 ** (attempt - 1)), 2.0))
                except Exception:
                    pass
                continue
            except RuntimeError as e:
                # fastmcp wraps ClosedResourceError into RuntimeError
                # "Server session was closed unexpectedly". Treat as transient.
                emsg = str(e)
                if (
                    "Server session was closed unexpectedly" in emsg
                    or "Client failed to connect" in emsg
                ):
                    self.logger.warning(
                        (
                            "FastMCPClient connect attempt %s failed (runtime): %s. "
                            "Retrying..."
                        ),
                        attempt,
                        e,
                    )
                    last_err = e
                    try:
                        if self._cm is not None:
                            await self._cm.__aexit__(None, None, None)  # type: ignore
                    except Exception:
                        pass
                    self._cm = None
                    self.client = None
                    try:
                        await asyncio.sleep(
                            min(backoff_base * (2 ** (attempt - 1)), 2.0)
                        )
                    except Exception:
                        pass
                    continue
                # otherwise re-raise
                raise

        # If we get here both attempts failed
        assert last_err is not None
        raise last_err

    async def connect(self) -> None:
        """Open the underlying session."""
        await self.__aenter__()

    async def close(self) -> None:
        """Close the underlying session."""
        await self.__aexit__(None, None, None)

    async def __aexit__(
        self,
        exc_type: Optional[type[Exception]],
        exc_val: Optional[Exception],
        exc_tb: Optional[Any],
    ) -> None:
        """Exit the async context manager and close inner client."""
        # exit and close the inner fastmcp.Client
        if hasattr(self, "_cm"):
            if self._cm is not None:
                await self._cm.__aexit__(exc_type, exc_val, exc_tb)  # type: ignore
        self.client = None
        self._cm = None

    def __del__(self) -> None:
        """Warn about unclosed persistent connections."""
        if self.client is not None and self.persist_connection:
            import warnings

            warnings.warn(
                f"FastMCPClient with persist_connection=True was not properly closed. "
                f"Connection to {self.server} may leak resources. "
                f"Use 'async with' or call await client.close()",
                ResourceWarning,
                stacklevel=2,
            )

    def _schema_to_field(
        self,
        name: str,
        schema: Any,
        prefix: str,
        is_required: bool = True,
        defs: Optional[Dict[str, Any]] = None,
        ref_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any]:
        """Convert a JSON Schema snippet into a (type, Field) tuple.

        Args:
            name: Name of the field.
            schema: JSON Schema for this field.
            prefix: Prefix to use for nested model names.
            is_required: Whether this field is required (from JSON Schema "required").
            defs: The tool schema's ``$defs`` registry, used to resolve ``$ref``
                nodes into nested models. fastmcp emits pydantic-model params
                (and their nested/union/array members) as a local ``$ref`` into
                ``$defs``.
            ref_cache: Per-tool cache mapping a ``$defs`` name to its already
                built type, so shared models are reused and reference cycles can
                be detected (a name mapped to ``_REF_IN_PROGRESS`` is currently
                being resolved).

        Returns:
            A tuple of (python_type, Field(...)) for create_model.
        """
        if defs is None:
            defs = {}
        if ref_cache is None:
            ref_cache = {}
        if not isinstance(schema, dict):
            default = ... if is_required else None
            return Any, Field(default=default)

        t = schema.get("type")
        # Use schema default if present, otherwise:
        # ... for required fields, None for optional fields
        if "default" in schema:
            default = schema["default"]
        else:
            default = ... if is_required else None
        desc = schema.get("description")
        # $ref → resolve against $defs and build a nested model. fastmcp emits
        # pydantic-model params (and nested/union/array members) as a local
        # ``$ref`` like "#/$defs/Address"; without resolution these degrade to
        # the permissive `Any` fallback below. A ref to an unknown def, or one
        # hit while that same def is still being resolved (a cycle), falls back
        # to `Any`. Resolved types are cached per tool so shared defs are built
        # once and reused.
        ref = schema.get("$ref")
        if "$ref" in schema and (
            not isinstance(ref, str) or not ref.startswith("#/$defs/")
        ):
            return Any, Field(default=default, description=desc)
        if isinstance(ref, str):
            def_name = ref[len("#/$defs/") :]
            if def_name in ref_cache:
                cached = ref_cache[def_name]
                if cached is _REF_IN_PROGRESS:
                    return Any, Field(default=default, description=desc)
                ref_type = cached if is_required else Optional[cached]
                return ref_type, Field(default=default, description=desc)
            resolved = defs.get(def_name)
            if not isinstance(resolved, dict):
                return Any, Field(default=default, description=desc)
            ref_cache[def_name] = _REF_IN_PROGRESS
            built, _ = self._schema_to_field(
                def_name,
                resolved,
                prefix,
                is_required=True,
                defs=defs,
                ref_cache=ref_cache,
            )
            ref_cache[def_name] = built
            ref_type = built if is_required else Optional[built]
            return ref_type, Field(default=default, description=desc)
        # Enum / const → Literal, but only for Literal-compatible scalar values
        # (str/int/bool/None). This takes precedence over the plain `type`
        # branches so the allowed values are preserved for validation and echoed
        # back into the model's JSON schema (which the LLM sees). JSON-Schema
        # enums may also hold floats or objects, which Literal rejects; those
        # fall through to the type-based handling below.
        enum_values = schema.get(
            "enum", [schema["const"]] if "const" in schema else None
        )
        # `enum` must be a list per JSON Schema; guard against malformed
        # metadata (e.g. a bare scalar) so it degrades to type-based handling
        # instead of raising when we iterate.
        if (
            isinstance(enum_values, list)
            and enum_values
            and all(isinstance(v, (str, int, bool)) or v is None for v in enum_values)
        ):
            literal_type = Literal[tuple(enum_values)]  # type: ignore[valid-type]
            if not is_required:
                literal_type = Optional[literal_type]  # type: ignore[assignment]
            return literal_type, Field(default=default, description=desc)
        # Object → nested BaseModel
        if t == "object" and "properties" in schema:
            sub_name = f"{prefix}_{name.capitalize()}"
            sub_fields: Dict[str, Tuple[type, Any]] = {}
            nested_properties = schema.get("properties")
            if not isinstance(nested_properties, dict):
                nested_properties = {}
            # Get required fields for this nested object
            nested_required_list = schema.get("required", [])
            if not isinstance(nested_required_list, list):
                nested_required_list = []
            nested_required = {
                name for name in nested_required_list if isinstance(name, str)
            }
            for k, sub_s in nested_properties.items():
                ftype, fld = self._schema_to_field(
                    sub_name + k,
                    sub_s,
                    sub_name,
                    is_required=k in nested_required,
                    defs=defs,
                    ref_cache=ref_cache,
                )
                sub_fields[k] = (ftype, fld)
            submodel = create_model(  # type: ignore
                sub_name,
                __base__=BaseModel,
                **sub_fields,
            )
            # Record which of this nested object's properties the server
            # declares nullable, so the payload builder can tell an explicit
            # null argument from a strict-mode "use the default" null.
            # `$defs` is the only part of the enclosing document reachable from
            # here, so a nested `$ref` that points elsewhere into it cannot be
            # resolved and its property is treated as non-nullable -- which is
            # the pre-existing drop-the-null behavior, so it is safe.
            submodel._mcp_nullable_fields = _nullable_field_names(  # type: ignore
                nested_properties, {"$defs": defs}
            )
            # Wrap in Optional if not required
            model_type = submodel if is_required else Optional[submodel]
            return model_type, Field(default=default, description=desc)  # type: ignore
        # Array → List of items
        if t == "array" and "items" in schema:
            items_schema = schema.get("items")
            item_type, _ = self._schema_to_field(
                name, items_schema, prefix, defs=defs, ref_cache=ref_cache
            )
            array_type = List[item_type]  # type: ignore
            if not is_required:
                array_type = Optional[array_type]  # type: ignore
            return array_type, Field(default=default, description=desc)  # type: ignore
        # Primitive types
        if t == "string":
            str_type = str if is_required else Optional[str]
            return str_type, Field(default=default, description=desc)
        if t == "integer":
            int_type = int if is_required else Optional[int]
            return int_type, Field(default=default, description=desc)
        if t == "number":
            float_type = float if is_required else Optional[float]
            return float_type, Field(default=default, description=desc)
        if t == "boolean":
            bool_type = bool if is_required else Optional[bool]
            return bool_type, Field(default=default, description=desc)
        # anyOf / oneOf → Union (typing has no XOR, so oneOf also maps to
        # Union). A `{"type": "null"}` branch — or an optional field — makes the
        # result Optional. Each branch is converted recursively.
        sub_schemas = schema.get("anyOf") or schema.get("oneOf")
        if isinstance(sub_schemas, list) and sub_schemas:
            non_null = [
                s
                for s in sub_schemas
                if not (isinstance(s, dict) and s.get("type") == "null")
            ]
            has_null = len(non_null) != len(sub_schemas)
            if non_null:
                member_types = tuple(
                    self._schema_to_field(
                        name,
                        s,
                        prefix,
                        is_required=True,
                        defs=defs,
                        ref_cache=ref_cache,
                    )[0]
                    for s in non_null
                )
                union_type = Union[member_types]  # type: ignore
                if has_null or not is_required:
                    union_type = Optional[union_type]  # type: ignore
                return union_type, Field(default=default, description=desc)
            if has_null:
                return type(None), Field(default=default, description=desc)

        # allOf: a single subschema is just that schema; a multi-schema
        # intersection has no clean typing analogue, so fall back to Any.
        all_of = schema.get("allOf")
        if isinstance(all_of, list) and len(all_of) == 1:
            inner_type, _ = self._schema_to_field(
                name,
                all_of[0],
                prefix,
                is_required=is_required,
                defs=defs,
                ref_cache=ref_cache,
            )
            return inner_type, Field(default=default, description=desc)
        if all_of:
            self.logger.warning("Unsupported allOf schema in field %s; using Any", name)
            return Any, Field(default=default, description=desc)

        # Default fallback
        return Any, Field(default=default, description=desc)

    async def get_tool_async(self, tool_name: str) -> Type[ToolMessage]:
        """
        Create a Langroid ToolMessage subclass from the MCP Tool
        with the given `tool_name`.
        """
        if not self.client:
            if self.persist_connection:
                await self.connect()
                assert self.client
            else:
                raise RuntimeError(
                    "Client not initialized. Use async with FastMCPClient."
                )
        target = await self.get_mcp_tool_async(tool_name)
        if target is None:
            raise ValueError(f"No tool named {tool_name}")
        return self.tool_model_from_mcp_tool(target)

    def tool_model_from_mcp_tool(self, target: Tool) -> Type[ToolMessage]:
        """
        Build a Langroid ToolMessage subclass from an already-fetched MCP
        `Tool` object.

        This is a pure, synchronous, network-free conversion: it performs no
        ``list_tools()`` round-trip. Pair it with a single ``list_tools()`` call
        to build many tools without re-listing the server once per tool
        (see :meth:`get_tools_async`).

        Args:
            target: The raw ``mcp.types.Tool`` (name, description, inputSchema).

        Returns:
            A dynamically created Langroid ToolMessage subclass for `target`.
        """
        mcp_tool_name = getattr(target, "name", None)
        if not isinstance(mcp_tool_name, str) or mcp_tool_name == "":
            raise ValueError(f"Invalid MCP tool name for tool {target!r}")
        tool_name = (
            f"{self.tool_name_prefix}__{mcp_tool_name}"
            if self.tool_name_prefix is not None
            else mcp_tool_name
        )

        input_schema = _mcp_field(target, "input_schema", "inputSchema")
        schema = input_schema if isinstance(input_schema, dict) else {}
        # The whole input schema, kept because the loop below shadows
        # `schema` with each property and because `$ref` pointers are
        # written against this document, not just against its `$defs`.
        root_schema: Dict[str, Any] = schema
        props = schema.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        # Registry of shared subschemas ($defs), used to resolve $ref nodes such
        # as pydantic-model params. Captured before the loop below shadows
        # `schema` with each property's schema.
        defs = schema.get("$defs")
        if not isinstance(defs, dict):
            defs = {}
        # Cache of resolved $ref types, shared across all properties so a def
        # referenced by several params is built once and reused.
        ref_cache: Dict[str, Any] = {}
        # Get the list of required fields from JSON Schema
        required_fields = schema.get("required") or []
        if not isinstance(required_fields, list):
            required_fields = []
        required_field_names = {
            name for name in required_fields if isinstance(name, str)
        }
        fields: Dict[str, Tuple[type, Any]] = {}
        for fname, schema in props.items():
            ftype, fld = self._schema_to_field(
                fname,
                schema,
                tool_name,
                is_required=fname in required_field_names,
                defs=defs,
                ref_cache=ref_cache,
            )
            fields[fname] = (ftype, fld)

        # Convert target.name to CamelCase and add Tool suffix
        parts = tool_name.replace("-", "_").split("_")
        camel_case = "".join(part.capitalize() for part in parts)
        model_name = f"{camel_case}Tool"

        from langroid.agent.tool_message import ToolMessage as _BaseToolMessage

        # IMPORTANT: Avoid clashes with reserved field names in Langroid ToolMessage!
        # First figure out which field names are reserved
        reserved = set(_BaseToolMessage.__annotations__.keys())
        reserved.update(["recipient", "_handler", "name"])
        renamed: Dict[str, str] = {}
        new_fields: Dict[str, Tuple[type, Any]] = {}
        for fname, (ftype, fld) in fields.items():
            if fname in reserved:
                new_name = fname + "__"
                renamed[fname] = new_name
                new_fields[new_name] = (ftype, fld)
            else:
                new_fields[fname] = (ftype, fld)
        # now replace fields with our renamed‐aware mapping
        fields = new_fields

        # create Langroid ToolMessage subclass, with expected fields.
        tool_model = cast(
            Type[ToolMessage],
            create_model(  # type: ignore[call-overload]
                model_name,
                request=(str, tool_name),
                purpose=(
                    str,
                    getattr(target, "description", None) or f"Use the tool {tool_name}",
                ),
                __base__=ToolMessage,
                **fields,
            ),
        )
        # Store ALL client configuration needed to recreate a client
        client_config = {
            # Always store a SERVER FACTORY to ensure a fresh transport per call
            "server": self._as_server_factory(self.server),
            "sampling_handler": self.sampling_handler,
            "roots": self.roots,
            "log_handler": self.log_handler,
            "message_handler": self.message_handler,
            "read_timeout_seconds": self.read_timeout_seconds,
        }

        tool_model._client_config = client_config  # type: ignore [attr-defined]
        tool_model._renamed_fields = renamed  # type: ignore[attr-defined]
        # Nullability is keyed by the model's field names, so apply the same
        # reserved-name renaming the fields went through above.
        nullable_props = _nullable_field_names(props, root_schema)
        tool_model._mcp_nullable_fields = {  # type: ignore[attr-defined]
            renamed.get(name, name) for name in nullable_props
        }
        tool_model._mcp_tool_name = mcp_tool_name  # type: ignore[attr-defined]

        # 2) define an arg-free call_tool_async()
        async def call_tool_async(itself: ToolMessage) -> Any:
            from langroid.agent.tools.mcp.fastmcp_client import FastMCPClient

            # pack up the payload
            # Get exclude fields from model config with proper type checking
            exclude_fields = set()
            model_config = getattr(itself, "model_config", {})
            if (
                isinstance(model_config, dict)
                and "json_schema_extra" in model_config
                and model_config["json_schema_extra"] is not None
                and isinstance(model_config["json_schema_extra"], dict)
                and "exclude" in model_config["json_schema_extra"]
            ):
                exclude_list = model_config["json_schema_extra"]["exclude"]
                if isinstance(exclude_list, (list, set, tuple)):
                    exclude_fields = set(exclude_list)

            # Add standard excluded fields
            exclude_fields.update(["request", "purpose"])

            # Drop the None values the server cannot accept (unset Optional
            # placeholders, and strict-mode nulls for non-nullable params), but
            # forward an explicit null for a parameter the server declares
            # nullable -- that is a real argument, not a missing one.
            exclusions = _none_exclusions(itself)
            exclusions.update({name: True for name in exclude_fields})
            payload = itself.model_dump(exclude=exclusions)

            # restore any renamed fields
            for orig, new in itself.__class__._renamed_fields.items():  # type: ignore
                if new in payload:
                    payload[orig] = payload.pop(new)

            client_cfg = getattr(  # type: ignore
                itself.__class__, "_client_config", None
            )
            if not client_cfg:
                # Fallback or error - ideally _client_config should always exist
                raise RuntimeError(f"Client config missing on {itself.__class__}")

            # Connect the client if not yet connected and keep the connection open
            if self.persist_connection:
                if not self.client:
                    await self.connect()

                return await self.call_mcp_tool(
                    itself.__class__._mcp_tool_name,  # type: ignore[attr-defined]
                    payload,
                )

            # open a fresh client, call the tool, then close
            async with FastMCPClient(**client_cfg) as client:  # type: ignore
                return await client.call_mcp_tool(
                    itself.__class__._mcp_tool_name,  # type: ignore[attr-defined]
                    payload,
                )

        tool_model.call_tool_async = call_tool_async  # type: ignore

        if not hasattr(tool_model, "handle_async"):
            # 3) define handle_async() method with optional agent parameter
            from typing import Union

            async def handle_async(
                self: ToolMessage, agent: Optional[Agent] = None
            ) -> Union[str, Optional[ChatDocument]]:
                """
                Auto-generated handler for MCP tool. Returns ChatDocument with files
                if files are present and agent is provided, otherwise returns text.

                To override: define your own handle_async method with matching signature
                if you need file handling, or simpler signature if you only need text.
                """
                response = await self.call_tool_async()  # type: ignore[attr-defined]
                if response is None:
                    return None

                content, files = response

                # If we have files and an agent is provided, return a ChatDocument
                if files and agent is not None:
                    return agent.create_agent_response(
                        content=content,
                        files=files,
                    )
                else:
                    # Otherwise, just return the text content
                    return str(content) if content is not None else None

            # add the handle_async() method to the tool model
            tool_model.handle_async = handle_async  # type: ignore

        return tool_model

    async def get_tools_async(self) -> List[Type[ToolMessage]]:
        """
        Get all available tools as Langroid ToolMessage classes,
        handling nested schemas, with `handle_async` methods
        """
        if not self.client:
            if self.persist_connection:
                await self.connect()
                assert self.client
            else:
                raise RuntimeError(
                    "Client not initialized. Use async with FastMCPClient."
                )
        resp = await self.client.list_tools()
        return [self.tool_model_from_mcp_tool(t) for t in resp]

    async def get_mcp_tool_async(self, name: str) -> Optional[Tool]:
        """Find the "original" MCP Tool (i.e. of type mcp.types.Tool) on the server
         matching `name`, or None if missing. This contains the metadata for the tool:
         name, description, inputSchema, etc.

        Args:
            name: Name of the tool to look up.

        Returns:
            The raw Tool object from the server, or None.
        """
        if not self.client:
            if self.persist_connection:
                await self.connect()
                assert self.client
            else:
                raise RuntimeError(
                    "Client not initialized. Use async with FastMCPClient."
                )
        resp: List[Tool] = await self.client.list_tools()
        return next((t for t in resp if t.name == name), None)

    @staticmethod
    def _as_server_factory(
        server: FastMCPServerSpec,
    ) -> Callable[[], FastMCPServerConcrete]:
        """Normalize a server spec to a zero-arg factory.

        - If already callable, return as-is.
        - If a ClientTransport instance, return a factory that yields the SAME
          instance. This preserves state for keep-alive stdio transports (e.g.,
          npx/uvx servers) so multi-call workflows can share process state.
          Recreating a fresh transport each call would lose stateful servers
          like `@modelcontextprotocol/server-memory` and break tests.
        - Otherwise return a factory that yields the given spec.
        """
        if callable(server):  # type: ignore[arg-type]
            return server  # type: ignore[return-value]

        if isinstance(server, ClientTransport):
            # Reuse policy split:
            # - Npx/Uvx stdio transports: reuse the SAME instance to preserve
            #   keep-alive subprocess state (stateful MCP servers).
            # - Plain StdioTransport: CLONE a fresh transport to avoid reusing
            #   process/pipes across decorator-time schema fetch and runtime calls
            #   (some stdio servers close after first session, like CLI wrappers).
            try:
                if (
                    not isinstance(NpxStdioTransport, tuple)
                    and isinstance(server, NpxStdioTransport)
                ) or (  # type: ignore[arg-type]
                    not isinstance(UvxStdioTransport, tuple)
                    and isinstance(server, UvxStdioTransport)
                ):  # type: ignore[arg-type]
                    return lambda: server
            except Exception:
                # If optional classes are tuples (import failed), fall through
                pass

            if isinstance(server, StdioTransport):
                # Best‑effort clone with back‑compat: only pass kwargs supported
                # by this installed fastmcp version's StdioTransport.__init__.
                sig = inspect.signature(StdioTransport.__init__)
                params = sig.parameters

                def _pick(name: str, default: Any = None) -> Any:
                    return getattr(server, name, default) if name in params else None

                # Required in all known versions
                cmd = getattr(server, "command", None)
                args = list(getattr(server, "args", []) or [])

                # Optional, filter by signature presence
                env = _pick("env")
                cwd = _pick("cwd")
                keep_alive = _pick("keep_alive")
                log_file = _pick("log_file")

                def _factory() -> StdioTransport:
                    kwargs = {"command": cmd, "args": args}
                    if "env" in params and env is not None:
                        kwargs["env"] = env
                    if "cwd" in params and cwd is not None:
                        kwargs["cwd"] = cwd
                    if "keep_alive" in params and keep_alive is not None:
                        kwargs["keep_alive"] = keep_alive
                    if "log_file" in params and log_file is not None:
                        kwargs["log_file"] = log_file
                    return StdioTransport(**kwargs)  # type: ignore[arg-type]

                return _factory

            # Default for other ClientTransport types: reuse
            return lambda: server

        return lambda: server  # type: ignore[return-value]

    def _convert_tool_result(
        self,
        tool_name: str,
        result: CallToolResult,
    ) -> Optional[str | tuple[str, list[FileAttachment]]]:
        if _mcp_field(result, "is_error", "isError"):
            # Log more detailed error information
            error_content = None
            if result.content and len(result.content) > 0:
                try:
                    error_content = [
                        item.text if hasattr(item, "text") else str(item)
                        for item in result.content
                    ]
                except Exception as e:
                    error_content = [f"Could not extract error content: {str(e)}"]

            self.logger.error(
                f"Error calling MCP tool {tool_name}. Details: {error_content}"
            )
            return f"ERROR: Tool call failed - {error_content}"

        # 1) Collect any plain TextContent first. This preserves legacy behavior
        # for simple servers that return only text. If we have text, prefer it
        # over structuredContent to avoid surprising downstream code.
        results_text: list[str] = [
            item.text for item in result.content if isinstance(item, TextContent)
        ]
        results_file: list[FileAttachment] = []

        # Also collect resources alongside text; callers may want them.
        for item in result.content:
            if isinstance(item, ImageContent) and self.forward_images:
                results_file.append(
                    FileAttachment.from_bytes(
                        b64decode(item.data),
                        mime_type=_mcp_field(item, "mime_type", "mimeType"),
                    )
                )
            elif isinstance(item, EmbeddedResource):
                if (
                    isinstance(item.resource, TextResourceContents)
                    and self.forward_text_resources
                ):
                    results_text.append(item.resource.text)
                elif (
                    isinstance(item.resource, BlobResourceContents)
                    and self.forward_blob_resources
                ):
                    results_file.append(
                        FileAttachment.from_io(
                            BytesIO(b64decode(item.resource.blob)),
                            mime_type=_mcp_field(
                                item.resource, "mime_type", "mimeType"
                            ),
                        )
                    )

        if results_text:
            return "\n".join(results_text), results_file

        # 2) No plain text — use structuredContent if available. To maintain
        # backwards compatibility, unwrap simple shapes like {"result": 5}
        # into "5"; otherwise serialize the full object as JSON for fidelity.
        sc = _mcp_field(result, "structured_content", "structuredContent")
        if sc is not None:
            try:
                # Unwrap primitives directly
                if isinstance(sc, (str, int, float, bool)):
                    return str(sc), results_file
                # Unwrap single-key primitive dicts commonly used by tools
                if (
                    isinstance(sc, dict)
                    and len(sc) == 1
                    and next(iter(sc.values())) is not None
                    and isinstance(next(iter(sc.values())), (str, int, float, bool))
                ):
                    return str(next(iter(sc.values()))), results_file

                # Otherwise, serialize to JSON for rich/structured tools
                import json

                return json.dumps(sc, ensure_ascii=False), results_file
            except Exception:
                return str(sc), results_file

        # 3) Nothing usable — return empty text and any files
        return "", results_file

    async def call_mcp_tool(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> Optional[tuple[str, list[FileAttachment]]]:
        """Call an MCP tool with the given arguments.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Returns:
            The result of the tool call.
        """
        if not self.client:
            if self.persist_connection:
                await self.connect()
                assert self.client
            else:
                raise RuntimeError(
                    "Client not initialized. Use async with FastMCPClient."
                )
        # Output validation happens after the server has executed the tool.
        # Propagate failures: retrying here could repeat a non-idempotent action.
        result: CallToolResult = await self.client.session.call_tool(
            tool_name,
            arguments,
        )
        results = self._convert_tool_result(tool_name, result)

        if isinstance(results, str):
            return results, []

        return results


# ==============================================================================
# Convenience functions (wrappers around FastMCPClient methods)
# These are useful for one-off calls without needing to manage the
# FastMCPClient context explicitly.
# ==============================================================================


async def get_tool_async(
    server: FastMCPServerSpec,
    tool_name: str,
    **client_kwargs: Any,
) -> Type[ToolMessage]:
    """Get a single Langroid ToolMessage subclass for a specific MCP tool name (async).

    This is a convenience wrapper that creates a temporary FastMCPClient.

    Args:
        server: Specification of the FastMCP server to connect to.
        tool_name: The name of the tool to retrieve.
        **client_kwargs: Additional keyword arguments to pass to the
            FastMCPClient constructor (e.g., sampling_handler, roots).

    Returns:
        A dynamically created Langroid ToolMessage subclass representing the
        requested tool.
    """
    async with FastMCPClient(server, **client_kwargs) as client:
        return await client.get_tool_async(tool_name)


def get_tool(
    server: FastMCPServerSpec,
    tool_name: str,
    **client_kwargs: Any,
) -> Type[ToolMessage]:
    """Get a single Langroid ToolMessage subclass
    for a specific MCP tool name (synchronous).

    This is a convenience wrapper that creates a temporary FastMCPClient and runs the
    async `get_tool_async` function using `asyncio.run()`.

    Args:
        server: Specification of the FastMCP server to connect to.
        tool_name: The name of the tool to retrieve.
        **client_kwargs: Additional keyword arguments to pass to the
            FastMCPClient constructor (e.g., sampling_handler, roots).

    Returns:
        A dynamically created Langroid ToolMessage subclass representing the
        requested tool.
    """
    return asyncio.run(get_tool_async(server, tool_name, **client_kwargs))


async def get_tools_async(
    server: FastMCPServerSpec,
    **client_kwargs: Any,
) -> List[Type[ToolMessage]]:
    """Get all available tools as Langroid ToolMessage subclasses (async).

    This is a convenience wrapper that creates a temporary FastMCPClient.

    Args:
        server: Specification of the FastMCP server to connect to.
        **client_kwargs: Additional keyword arguments to pass to the
            FastMCPClient constructor (e.g., sampling_handler, roots).

    Returns:
        A list of dynamically created Langroid ToolMessage subclasses
        representing all available tools on the server.
    """
    async with FastMCPClient(server, **client_kwargs) as client:
        return await client.get_tools_async()


def get_tools(
    server: FastMCPServerSpec,
    **client_kwargs: Any,
) -> List[Type[ToolMessage]]:
    """Get all available tools as Langroid ToolMessage subclasses (synchronous).

    This is a convenience wrapper that creates a temporary FastMCPClient and runs the
    async `get_tools_async` function using `asyncio.run()`.

    Args:
        server: Specification of the FastMCP server to connect to.
        **client_kwargs: Additional keyword arguments to pass to the
            FastMCPClient constructor (e.g., sampling_handler, roots).

    Returns:
        A list of dynamically created Langroid ToolMessage subclasses
        representing all available tools on the server.
    """
    return asyncio.run(get_tools_async(server, **client_kwargs))


async def get_mcp_tool_async(
    server: FastMCPServerSpec,
    name: str,
    **client_kwargs: Any,
) -> Optional[Tool]:
    """Get the raw MCP Tool object for a specific tool name (async).

    This is a convenience wrapper that creates a temporary FastMCPClient to
    retrieve the tool definition from the server.

    Args:
        server: Specification of the FastMCP server to connect to.
        name: The name of the tool to look up.
        **client_kwargs: Additional keyword arguments to pass to the
            FastMCPClient constructor.

    Returns:
        The raw `mcp.types.Tool` object from the server, or `None` if the tool
        is not found.
    """
    async with FastMCPClient(server, **client_kwargs) as client:
        return await client.get_mcp_tool_async(name)


async def get_mcp_tools_async(
    server: FastMCPServerSpec,
    **client_kwargs: Any,
) -> List[Tool]:
    """Get all available raw MCP Tool objects from the server (async).

    This is a convenience wrapper that creates a temporary FastMCPClient to
    retrieve the list of tool definitions from the server.

    Args:
        server: Specification of the FastMCP server to connect to.
        **client_kwargs: Additional keyword arguments to pass to the
            FastMCPClient constructor.

    Returns:
        A list of raw `mcp.types.Tool` objects available on the server.
    """
    async with FastMCPClient(server, **client_kwargs) as client:
        if not client.client:
            raise RuntimeError("Client not initialized. Use async with FastMCPClient.")
        return await client.client.list_tools()
