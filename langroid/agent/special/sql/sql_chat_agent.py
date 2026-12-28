"""
Agent that allows interaction with an SQL database using SQLAlchemy library.
The agent can execute SQL queries in the database and return the result.

Functionality includes:
- adding table and column context
- asking a question about a SQL schema
"""

import logging
import re
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from rich.console import Console

from langroid.exceptions import LangroidImportError
from langroid.mytypes import Entity
from langroid.utils.constants import SEND_TO

try:
    from sqlalchemy import MetaData, Row, create_engine, inspect, text
    from sqlalchemy.engine import Engine
    from sqlalchemy.exc import ResourceClosedError, SQLAlchemyError
    from sqlalchemy.orm import Session, sessionmaker
except ImportError as e:
    raise LangroidImportError(extra="sql", error=str(e))

try:
    # sqlglot is required for the statement-type allowlist enforced in
    # `_validate_query`. Importing it at module load ensures the security
    # guarantee cannot be silently bypassed by a partial/stale install.
    import sqlglot
    from sqlglot import expressions as sqlglot_exp
except ImportError as e:
    raise LangroidImportError(extra="sql", error=str(e))

from langroid.agent.chat_agent import ChatAgent, ChatAgentConfig
from langroid.agent.chat_document import ChatDocument
from langroid.agent.special.sql.utils.description_extractors import (
    extract_schema_descriptions,
)
from langroid.agent.special.sql.utils.populate_metadata import (
    populate_metadata,
    populate_metadata_with_schema_tools,
)
from langroid.agent.special.sql.utils.system_message import (
    DEFAULT_SYS_MSG,
    SCHEMA_TOOLS_SYS_MSG,
)
from langroid.agent.special.sql.utils.tools import (
    GetColumnDescriptionsTool,
    GetTableNamesTool,
    GetTableSchemaTool,
    RunQueryTool,
)
from langroid.agent.tools.orchestration import (
    DonePassTool,
    DoneTool,
    ForwardTool,
    PassTool,
)
from langroid.language_models.base import Role
from langroid.vector_store.base import VectorStoreConfig

logger = logging.getLogger(__name__)

console = Console()

DEFAULT_SQL_CHAT_SYSTEM_MESSAGE = """
{mode}

You do not need to attempt answering a question with just one query. 
You could make a sequence of SQL queries to help you write the final query.
Also if you receive a null or other unexpected result,
(a) make sure you use the available TOOLs correctly, and 
(b) see if you have made an assumption in your SQL query, and try another way, 
   or use `run_query` to explore the database table contents before submitting your 
   final query. For example when searching for "males" you may have used "gender= 'M'",
in your query, because you did not know that the possible genders in the table
are "Male" and "Female". 

Start by asking what I would like to know about the data.

"""

ADDRESSING_INSTRUCTION = """
IMPORTANT - Whenever you are NOT writing a SQL query, make sure you address the user
using {prefix}User (NO SPACE between {prefix} and User). 
You MUST use the EXACT syntax {prefix}User !!!

In other words, you ALWAYS write EITHER:
 - a SQL query using the `run_query` tool, 
 - OR address the user using {prefix}User
"""

DONE_INSTRUCTION = f"""
When you are SURE you have the CORRECT answer to a user's query or request, 
use the `{DoneTool.name()}` with `content` set to the answer or result.
If you DO NOT think you have the answer to the user's query or request,
you SHOULD NOT use the `{DoneTool.name()}` tool.
Instead, you must CONTINUE to improve your queries (tools) to get the correct answer,
and finally use the `{DoneTool.name()}` tool to send the correct answer to the user.
"""


SQL_ERROR_MSG = "There was an error in your SQL Query"


# Dialect-specific SQL patterns that enable code execution, arbitrary file
# access, or other escapes from the database engine. Matched against the raw
# query text (case-insensitive) as a defense-in-depth layer in addition to the
# sqlglot-based statement-type allowlist.
_DANGEROUS_SQL_PATTERNS: List["re.Pattern[str]"] = [
    # PostgreSQL: COPY ... FROM/TO PROGRAM executes shell commands as the DB
    # server OS user.
    re.compile(r"\bcopy\b[\s\S]*\bprogram\b", re.IGNORECASE),
    # PostgreSQL server-side filesystem / log / WAL access. Match the whole
    # pg_read*, pg_stat*, pg_ls*, pg_current_logfile family rather than naming
    # individual functions: near-name functions (pg_read_file vs
    # pg_read_server_file, pg_ls_logdir vs pg_ls_dir, pg_stat_file, ...) all
    # yield the same file/metadata disclosure primitive.
    re.compile(r"\bpg_(read|stat|ls|current_logfile)[A-Za-z0-9_]*\s*\(", re.IGNORECASE),
    re.compile(r"\blo_(import|export)\b", re.IGNORECASE),
    # MySQL/MariaDB filesystem
    re.compile(r"\binto\s+(outfile|dumpfile)\b", re.IGNORECASE),
    re.compile(r"\bload_file\s*\(", re.IGNORECASE),
    re.compile(r"\bload\s+data\b", re.IGNORECASE),
    # SQLite: load_extension enables loading arbitrary shared objects;
    # ATTACH can read/write arbitrary files. The DATABASE keyword is optional
    # per the SQLite grammar (ATTACH [DATABASE] expr AS schema-name), so match
    # both forms.
    re.compile(r"\bload_extension\s*\(", re.IGNORECASE),
    re.compile(r"\battach\b(\s+database)?\s+['\"\w]", re.IGNORECASE),
    # (The SQLite `fileio` file-I/O functions are handled on the AST side only
    # -- see `_DANGEROUS_FUNCTION_NAMES`. A raw-text pattern for names as short
    # and as ordinary as `edit(` or `fsdir(` fires inside string literals and
    # CTE column lists, rejecting legitimate queries, and the AST check already
    # covers every quoting, comment and schema-qualified form.)
    # SQL Server: command execution, OLE automation, and ad-hoc external data
    # sources (OPENDATASOURCE is the connection-string counterpart of
    # OPENROWSET; both can read remote/UNC files).
    re.compile(r"\bxp_cmdshell\b", re.IGNORECASE),
    re.compile(r"\bsp_oacreate\b", re.IGNORECASE),
    re.compile(r"\bsp_oamethod\b", re.IGNORECASE),
    re.compile(r"\b(openrowset|opendatasource)\b", re.IGNORECASE),
    re.compile(r"\bbulk\s+insert\b", re.IGNORECASE),
    # Generic: stored-program creation and procedural language extensions.
    # LANGUAGE / RULE / EVENT TRIGGER / FOREIGN TABLE are additional PostgreSQL
    # primitives that can register attacker-controlled code.
    re.compile(
        r"\bcreate\s+(or\s+replace\s+)?(function|procedure|trigger|language|rule|event\s+trigger|foreign\s+table)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bcreate\s+extension\b", re.IGNORECASE),
]


# AST-side blocklist of dangerous SQL function names, applied after sqlglot
# parses the query. The raw-text regex above can be bypassed by quoted
# identifiers, inline comments, or schema qualification -- e.g.
# `"pg_read_file"(...)`, `pg_read_file/**/(...)`,
# `pg_catalog."pg_read_file"(...)` -- but sqlglot normalizes all those forms
# to the same function-call node, so a name-based check on the parsed tree
# catches every variant (GHSA-6xc5-4r68-67fc).
_DANGEROUS_FUNCTION_NAMES: FrozenSet[str] = frozenset(
    {
        "load_file",  # MySQL/MariaDB filesystem read
        "load_extension",  # SQLite extension loader
        "sp_oacreate",  # MSSQL OLE automation
        "sp_oamethod",  # MSSQL OLE automation
        # SQLite `fileio` extension / CLI shell (GHSA-vqhw-xhff-464q). These
        # are side-effecting functions usable inside a SELECT, so blocking
        # them is what makes the SELECT-only default mean "no write".
        "readfile",  # arbitrary file read
        "writefile",  # arbitrary file (and unix mode / mtime) write
        "fsdir",  # directory enumeration (table-valued)
        "lsdir",  # directory enumeration (fileio alias)
        "edit",  # invokes $VISUAL/$EDITOR -- command execution
    }
)
# Prefix families: any function whose normalized name starts with one of these
# is considered dangerous. Mirrors the `\bpg_(read|stat|ls|current_logfile)...`
# and `\blo_(import|export)\b` regex coverage, but on the parsed AST.
_DANGEROUS_FUNCTION_PREFIXES: Tuple[str, ...] = (
    "pg_read",
    "pg_stat",
    "pg_ls",
    "pg_current_logfile",
    "lo_",
)

# Table-valued functions that are dangerous when named as a plain table.
# SQLite lets a table-valued function take its arguments through
# hidden-column constraints instead of a call: `SELECT data FROM fsdir WHERE
# path = '/etc/passwd'` is equivalent to `fsdir('/etc/passwd')` but parses as
# an ordinary table reference, so neither the function-name check nor any
# `name\s*\(` pattern sees it (https://sqlite.org/vtab.html#tabfunc2).
# Only genuinely table-valued names belong here: a scalar function such as
# `readfile` can never be a table reference, and listing it would only
# mis-reject a user table of that name.
_DANGEROUS_TABLE_NAMES: FrozenSet[str] = frozenset(
    {
        "fsdir",  # SQLite fileio: directory tree, with file contents in `data`
        "lsdir",  # SQLite fileio alias of the above
    }
)


def _cte_names_in_scope(node: Any) -> Set[str]:
    """Names of common-table expressions visible from `node`.

    A CTE is visible to the query its ``WITH`` clause is attached to and to
    anything nested inside that query -- so visibility is decided by walking
    *up* from the reference. Collecting every CTE name in the whole statement
    instead would exempt a reference a CTE does not actually shadow, e.g. a
    CTE confined to a sibling subquery.

    If a node type carries no ``ctes`` accessor the walk contributes nothing,
    so an unrecognized shape errs toward rejecting the reference.

    Args:
        node: Any sqlglot node.

    Returns:
        The set of CTE names, case-folded, in scope at `node`.
    """
    names: Set[str] = set()
    current = node
    while current is not None:
        for cte in getattr(current, "ctes", ()) or ():
            alias = cte.alias_or_name
            if alias:
                # No `.strip()`: SQLite keeps the spaces in a quoted
                # identifier, so a CTE named `" fsdir "` does NOT shadow a
                # reference to `fsdir`, and trimming it would wrongly exempt
                # that reference.
                names.add(alias.lower())
        current = current.parent
    return names


def _dangerous_table_references(stmt: Any) -> Iterator[str]:
    """Yield normalized names of dangerous table-valued functions that `stmt`
    references as a bare table.

    An *unqualified* reference shadowed by a CTE of the same name that is
    visible at that point reads the CTE and touches no filesystem, so it is
    exempt: `WITH fsdir(x) AS (SELECT 1) SELECT * FROM fsdir`. A
    schema-qualified reference is never exempt -- a CTE cannot be
    schema-qualified, so `main.fsdir` addresses the virtual table itself no
    matter what CTEs the statement declares.

    Args:
        stmt: A parsed sqlglot statement.

    Yields:
        Each offending table name, case-folded.
    """
    for table in stmt.find_all(sqlglot_exp.Table):
        # Compared without trimming, for the same reason as in
        # `_cte_names_in_scope`: `" fsdir "` names a different object.
        name = table.name.lower()
        if name not in _DANGEROUS_TABLE_NAMES:
            continue
        # Presence of the qualifier NODE, not truthiness of its name: SQLite
        # accepts `"".fsdir`, for which sqlglot reports `table.db == ""`.
        qualified = (
            table.args.get("db") is not None or table.args.get("catalog") is not None
        )
        if not qualified and name in _cte_names_in_scope(table):
            continue
        yield name


# Opening delimiter of a MySQL/MariaDB version comment. MySQL and MariaDB may
# execute the contents of `/*!... */` (and MariaDB also `/*M!... */`) rather
# than ignoring them, depending on the version number it carries.
# Checked on every dialect: the sequence carries no
# meaning of its own anywhere else, so refusing it unconditionally costs only
# the odd query that mentions it inside some other comment, and removes any
# dependence on correctly detecting that the engine behind the agent is
# MySQL-compatible.
_VERSION_COMMENT_RE: "re.Pattern[str]" = re.compile(r"/\*M?!", re.IGNORECASE)

# A `--` that MySQL and MariaDB do NOT read as a comment: those servers require
# whitespace or a control character after the second dash, while sqlglot (and
# every other dialect) starts a line comment at `--` whatever follows. So on a
# MySQL-compatible engine `--'` is two minus signs and a string opener, and
# everything sqlglot hides inside that "comment" is live SQL.
# `[\x00-\x20]` is space plus every control character, which is what MySQL's
# "whitespace or control character" means (`sql/sql_lex.cc`: the lexer peeks at
# the byte after the second dash and tests `my_isspace || my_iscntrl`). A `--`
# at the very end of the text is reported as well. MySQL does read THAT as a
# comment -- its statement buffer is NUL-terminated and NUL is a control
# character -- so refusing it is an over-rejection, but a free one: nothing can
# hide after it.
_BARE_DASH_COMMENT_RE: "re.Pattern[str]" = re.compile(r"--(?![\x00-\x20])")

# Dialects whose servers apply the rule above.
_DASH_COMMENT_STRICT_DIALECTS: Set[str] = {"mysql", "mariadb"}


def _is_dangerous_function_name(name: str) -> bool:
    """True if `name` (case-folded, unquoted) is a dangerous SQL function."""
    if name in _DANGEROUS_FUNCTION_NAMES:
        return True
    return any(name.startswith(p) for p in _DANGEROUS_FUNCTION_PREFIXES)


def _called_function_names(stmt: Any) -> Iterator[str]:
    """Yield normalized (case-folded, unquoted, schema-stripped) names of
    every function-call node in `stmt` (a parsed sqlglot expression)."""
    for node in stmt.find_all(sqlglot_exp.Func):
        if isinstance(node, sqlglot_exp.Anonymous):
            this = node.this
            if isinstance(this, sqlglot_exp.Expression):
                name = this.name
            else:
                name = str(this) if this is not None else ""
        else:
            # Typed sqlglot Func subclass: its class key is the SQL keyword.
            name = getattr(type(node), "key", "") or ""
        # Strip any schema qualifier that leaked into the name string.
        name = name.rsplit(".", 1)[-1].strip().lower()
        if name:
            yield name


def _version_comment_offsets(query: str, dialect: Optional[str]) -> List[int]:
    """Offsets of MySQL/MariaDB version-comment openers in `query`.

    MySQL and MariaDB do not treat ``/*!... */`` (or MariaDB's ``/*M!... */``)
    as a comment: they may execute what is inside it, depending on the version
    number it carries. sqlglot treats it as a comment either way, so its
    contents never reach the statement-type allowlist while the engine may
    still run them (GHSA-f38q-gq7q-5wcj). Every opener in the raw text is
    reported, including one inside quoted text: telling data from a delimiter
    would need a second reader of the query that agrees with the engine on
    every quoting and comment rule, and sqlglot does not (it reads ``--'`` as
    a line comment where MySQL, without the trailing space, does not). The
    cost of over-rejecting is one refusal message the LLM can act on.

    Args:
        query: The raw query text.
        dialect: Unused; kept so callers need not change.

    Returns:
        The offset of each version-comment opener. Empty for a query the
        caller may go on to classify.
    """
    return [m.start() for m in _VERSION_COMMENT_RE.finditer(query)]


def _bare_dash_comment_offsets(query: str, dialect: Optional[str]) -> List[int]:
    """Offsets of ``--`` sequences MySQL/MariaDB would not read as a comment.

    MySQL and MariaDB require whitespace or a control character after the second
    dash before ``--`` begins a comment; sqlglot starts a line comment at ``--``
    regardless. Everything sqlglot then treats as comment text is live SQL to
    the server, so a statement can be hidden from the statement-type allowlist
    entirely: sqlglot reads ``SELECT 1 --'\\n'; DELETE FROM items -- '`` as one
    ``Select`` whose alias is the string ``; DELETE FROM items -- ``, while
    MySQL reads ``1 - -'\\n'``, then a statement separator, then the ``DELETE``.

    Refuse the query rather than try to classify text that only one side of the
    pair can see -- the same choice `_version_comment_offsets` makes, and for
    the same reason. Every occurrence in the raw text is reported, including
    one inside quoted text: telling data from a delimiter would need a second
    reader of the query that agrees with the engine on every quoting rule, and
    that divergence is what this defect class is made of. The cost is
    over-rejecting the rare arithmetic that writes ``a--1`` with no space, and
    a ``--`` that really is data (``LIKE '%--%'``); the refusal message names a
    rewrite for each.

    This closes the ``--`` divergence only. At least one more of the same shape
    is still open, and needs a non-default ``sql_mode``: under
    ``NO_BACKSLASH_ESCAPES`` sqlglot still honours ``\\'`` as an escape, so
    ``SELECT 'a\\'; DELETE FROM items; -- '`` parses as one ``Select`` whose
    string literal swallows the write, while the server ends the string at
    ``'a\\'`` and runs the ``DELETE`` -- and the trailing ``-- `` is a legal
    comment, so nothing here fires. The same holds for ``"`` under
    ``ANSI_QUOTES``.

    Args:
        query: The raw query text.
        dialect: The sqlglot dialect name, or None if it is not known. Only
            MySQL-compatible servers apply the whitespace rule, so any other
            dialect reports nothing: there, ``--`` really is a comment and
            sqlglot and the engine agree.

    Returns:
        The offset of each such ``--``. Empty for a query the caller may go on
        to classify.
    """
    if dialect not in _DASH_COMMENT_STRICT_DIALECTS:
        return []
    return [m.start() for m in _BARE_DASH_COMMENT_RE.finditer(query)]


def _requote_tsql_aliases(query: str) -> str:
    """Re-render a validated T-SQL query with every alias name quoted.

    T-SQL needs no separator between statements, so SQL Server runs
    ``SELECT 1 DELETE FROM items`` as a ``SELECT`` and then a ``DELETE``, while
    sqlglot reads one ``Select`` whose projection is *aliased* ``DELETE``.
    Validating that parse and then sending the original text to the server
    therefore performs a write the statement allowlist never authorized
    (GHSA-5v53-fvqf-3gq2); ``SELECT * FROM items EXEC ('...')``,
    ``SELECT 1 SHUTDOWN``, ``SELECT 1 CHECKPOINT``, ``SELECT 1 COMMIT`` and
    ``SELECT 1 RECONFIGURE`` are misread the same way.

    A statement keyword that follows a complete expression or table reference
    can only be absorbed as an alias, so quoting alias names and sending the
    re-rendered text makes the server read the statement boundaries the
    validator read: the misread keyword arrives as ``[DELETE]``, a quoted
    identifier that cannot begin a statement. ``]`` inside such an identifier
    is doubled by sqlglot, so the quoting cannot itself be escaped.

    Only alias names are quoted -- not every identifier -- because sqlglot
    renders some valid T-SQL differently when all identifiers are quoted
    (``FROM #tmp`` becomes ``FROM #[tmp]``, which SQL Server rejects). An
    ``Alias`` directly under a function call is skipped as well: sqlglot models
    the type argument of ``PARSE(value AS type)`` that way, and bracketing it
    (``PARSE('1' AS [INT])``) is not valid T-SQL. Nothing reopens, because a
    keyword absorbed inside an argument list follows an *incomplete* statement
    (``SELECT PARSE(``), which cannot start a new one on the server.

    What comes back is NOT the original text with brackets added: it is a full
    sqlglot tsql-to-tsql re-render, whose fidelity is bounded by sqlglot's tsql
    generator, and some rewrites change meaning. Observed:
    ``SYSDATETIME()`` -> ``GETDATE()`` (100ns precision down to ~3.33ms, no
    error), ``APPROX_COUNT_DISTINCT(a)`` -> ``APPROX_DISTINCT(a)`` (not a SQL
    Server function, so the read fails), ``JSON_QUERY(a, '$.x')`` ->
    ``ISNULL(JSON_QUERY(...), JSON_VALUE(...))`` (a value where the original
    gave NULL), ``DATENAME(month, a)`` -> ``FORMAT(...)`` (language dependent),
    ``DATEDIFF(day, a, b)`` gaining CASTs (loses index sargability), and unknown
    function and table-valued-function names upper-cased (breaks on a
    case-sensitive collation). These come from the parse, not the generation, so
    no generator option avoids them -- any mechanism that executes the validated
    tree inherits them. Refusing instead was measured and is worse: a
    keyword-alias denylist derived from sqlglot's own tsql tokenizer misses
    ``SHUTDOWN``, ``CHECKPOINT``, ``RECONFIGURE``, ``BACKUP``, ``RESTORE``,
    ``DENY``, ``DBCC``, ``WAITFOR``, ``THROW``, ``RAISERROR`` and ``SAVE``,
    while refusing ordinary aliases such as ``AS date``, ``AS text``,
    ``AS rows`` and ``AS first``.

    The blast radius is therefore held to queries that actually carry an
    unquoted alias name: when the quoting pass changes nothing, the caller is
    handed back the original text, since no unquoted alias means no keyword was
    absorbed into one.

    Args:
        query: The query text, already accepted by `_validate_query`.

    Returns:
        `query` unchanged when no alias name needed quoting; otherwise the
        parsed statements re-rendered as T-SQL with those names quoted.

    Raises:
        ValueError: If the query cannot be parsed and re-rendered. The caller
            must refuse the query, never fall back to the original text.
    """
    try:
        statements = sqlglot.parse(query, read="tsql")
    except Exception as e:
        raise ValueError(f"it could not be parsed as T-SQL ({e})") from e
    parsed: List[Any] = [stmt for stmt in statements if stmt is not None]
    if not parsed or len(parsed) != len(statements):
        raise ValueError("part of it holds no parseable T-SQL statement")
    rendered: List[str] = []
    quoted_any = False
    for stmt in parsed:
        for node in stmt.walk():
            if isinstance(node, sqlglot_exp.Alias):
                if isinstance(node.parent, sqlglot_exp.Func):
                    # A data type, not an alias: see the note above.
                    continue
                names = [node.args.get("alias")]
            elif isinstance(node, sqlglot_exp.TableAlias):
                names = [node.args.get("this"), *(node.args.get("columns") or [])]
            elif isinstance(node, sqlglot_exp.Column) and isinstance(
                node.parent, sqlglot_exp.Group
            ):
                # After `GROUP BY ... WITH ROLLUP` (or `WITH CUBE`) sqlglot
                # reads a trailing bare keyword as one more grouping column,
                # not as an alias: `... WITH ROLLUP SHUTDOWN`. Quote grouping
                # columns too, so such a keyword reaches the server as an
                # identifier and cannot start a statement.
                names = [node.args.get("this")]
            else:
                continue
            for name in names:
                if isinstance(name, sqlglot_exp.Identifier) and not name.args.get(
                    "quoted"
                ):
                    name.set("quoted", True)
                    quoted_any = True
        rendered.append(stmt.sql("tsql"))
    if not quoted_any:
        return query
    return ";\n".join(rendered)


def _creates_table(into: Any) -> bool:
    """Whether a Select's ``into`` arg names a table rather than a variable.

    ``SELECT ... INTO tbl`` creates and populates a table, but MySQL's
    ``SELECT ... INTO @var`` merely assigns a user variable and writes nothing.
    sqlglot models the latter as a ``Table`` wrapping a ``Parameter``, so the
    target's inner node distinguishes them.

    Args:
        into: The ``into`` arg of a sqlglot ``Select``, or None.

    Returns:
        True if the target names a table.
    """
    if into is None:
        return False
    target = into.this
    if target is None:
        return False
    return not isinstance(getattr(target, "this", None), sqlglot_exp.Parameter)


def _nested_write_kinds(stmt: Any, kind_map: Dict[Any, str]) -> Set[str]:
    """Statement kinds that `stmt` performs *below* its top-level node.

    A statement's top-level node does not determine what it writes. Both

    - ``WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x`` (a
      data-modifying CTE), and
    - ``SELECT * INTO new_tbl FROM t`` (which creates and populates a table)

    parse with a ``Select`` top node, so classifying on that node alone reports
    "SELECT" while the engine still performs the write
    (GHSA-3gpx-vwr3-xvwx / GHSA-wc83-4cvx-p8xc).

    Args:
        stmt: A parsed sqlglot statement.
        kind_map: Mapping of sqlglot expression type to statement-kind name.

    Only independently executable nested statements count. A ``MERGE``'s
    ``WHEN ... THEN UPDATE/INSERT/DELETE`` actions parse as child write nodes
    but are part of the merge itself, so an operator who allows ``MERGE`` must
    not also be forced to allow standalone ``UPDATE``/``INSERT``/``DELETE``.

    Returns:
        The set of kind names written by nested nodes, plus ``"CREATE"`` for
        the ``SELECT ... INTO`` form. Empty for an ordinary read-only query.
    """
    write_types = (
        sqlglot_exp.Insert,
        sqlglot_exp.Update,
        sqlglot_exp.Delete,
        sqlglot_exp.Merge,
        sqlglot_exp.Create,
        sqlglot_exp.Drop,
        sqlglot_exp.Alter,
        sqlglot_exp.TruncateTable,
    )

    # Exempt only the node that *is* a ``WHEN ... THEN`` action, by identity.
    # Exempting everything beneath a ``When`` would also hide a write nested in
    # the WHEN *condition* -- e.g.
    # ``WHEN MATCHED AND EXISTS (WITH x AS (DELETE ...) SELECT * FROM x) THEN
    # UPDATE ...`` -- or one buried inside the action's own subqueries.
    merge_actions = {
        id(when.args["then"])
        for when in stmt.find_all(sqlglot_exp.When)
        if when.args.get("then") is not None
    }

    kinds = {
        kind_map[type(node)]
        for node in stmt.find_all(*write_types)
        if node is not stmt and type(node) in kind_map and id(node) not in merge_actions
    }
    # `SELECT ... INTO tbl` carries no nested Create node; it is flagged by the
    # `into` arg on a Select. Check every Select, not just the top-level one:
    # under a set operation (`SELECT ... INTO t UNION ALL SELECT ...`) the top
    # node is a Union and the `into` sits on a branch.
    selects = list(stmt.find_all(sqlglot_exp.Select))
    if isinstance(stmt, sqlglot_exp.Select):
        selects.append(stmt)
    if any(_creates_table(sel.args.get("into")) for sel in selects):
        kinds.add("CREATE")
    # A procedural block or an unparsed statement nested inside another
    # statement is never part of a read: sqlglot falls back to `Command` for
    # statements it cannot parse, and T-SQL `IF ... BEGIN ... END` parses as an
    # `IfBlock` / `Block`. After `GROUP BY ... WITH ROLLUP` such a block can
    # follow a SELECT with no separator and run as its own statement
    # (GHSA-5v53-fvqf-3gq2), so count it as a COMMAND.
    procedural = (sqlglot_exp.Command, sqlglot_exp.IfBlock, sqlglot_exp.Block)
    if any(node is not stmt for node in stmt.find_all(*procedural)):
        kinds.add("COMMAND")
    return kinds


# Default set of SQL statement types the agent is allowed to execute when
# `allow_dangerous_operations` is False. SELECT-only is safe for Q&A workloads.
_DEFAULT_ALLOWED_STATEMENTS: List[str] = ["SELECT"]


class SQLChatAgentConfig(ChatAgentConfig):
    system_message: str = DEFAULT_SQL_CHAT_SYSTEM_MESSAGE
    user_message: None | str = None
    cache: bool = True  # cache results
    debug: bool = False
    use_helper: bool = True
    is_helper: bool = False
    stream: bool = True  # allow streaming where needed
    database_uri: str = ""  # Database URI
    database_session: None | Session = None  # Database session
    vecdb: None | VectorStoreConfig = None
    context_descriptions: Dict[str, Dict[str, Union[str, Dict[str, str]]]] = {}
    use_schema_tools: bool = False
    multi_schema: bool = False
    # whether the agent is used in a continuous chat with user,
    # as opposed to returning a result from the task.run()
    chat_mode: bool = False
    addressing_prefix: str = ""
    max_result_rows: int | None = None  # limit query results to this
    max_retained_tokens: int | None = None  # limit history of query results to this

    # --- Security controls (see CVE-2026-25879) ---------------------------
    # By default, the agent only executes SELECT statements and rejects any
    # query that matches a known dangerous pattern (e.g. PostgreSQL
    # `COPY ... FROM PROGRAM`, MySQL `INTO OUTFILE`, SQLite `load_extension`,
    # MSSQL `xp_cmdshell`). The LLM-generated SQL is influenceable by prompt
    # injection — including injection via data the LLM reads back from the
    # database — so executing it without restrictions is unsafe when the DB
    # role has elevated privileges.
    #
    # To enable writes: extend allowed_statement_types, e.g. ["SELECT",
    # "INSERT", "UPDATE", "DELETE"]. To disable all checks (only do this with
    # a least-privilege DB role and trusted prompts): set
    # allow_dangerous_operations=True.
    allowed_statement_types: List[str] = list(_DEFAULT_ALLOWED_STATEMENTS)
    allow_dangerous_operations: bool = False

    """
    Optional, but strongly recommended, context descriptions for tables, columns, 
    and relationships. It should be a dictionary where each key is a table name 
    and its value is another dictionary. 

    In this inner dictionary:
    - The 'description' key corresponds to a string description of the table.
    - The 'columns' key corresponds to another dictionary where each key is a 
    column name and its value is a string description of that column.
    - The 'relationships' key corresponds to another dictionary where each key 
    is another table name and the value is a description of the relationship to 
    that table.

    If multi_schema support is enabled, the tables names in the description
    should be of the form 'schema_name.table_name'.

    For example:
    {
        'table1': {
            'description': 'description of table1',
            'columns': {
                'column1': 'description of column1 in table1',
                'column2': 'description of column2 in table1'
            }
        },
        'table2': {
            'description': 'description of table2',
            'columns': {
                'column3': 'description of column3 in table2',
                'column4': 'description of column4 in table2'
            }
        }
    }
    """


class SQLChatAgent(ChatAgent):
    """
    Agent for chatting with a SQL database
    """

    used_run_query: bool = False
    llm_responded: bool = False

    def __init__(self, config: "SQLChatAgentConfig") -> None:
        """Initialize the SQLChatAgent.

        Raises:
            ValueError: If database information is not provided in the config.
        """
        self._validate_config(config)
        self.config: SQLChatAgentConfig = config
        self._init_database()
        self._init_metadata()
        self._init_table_metadata()
        self.final_instructions = ""

        # Caution - this updates the self.config.system_message!
        self._init_system_message()
        super().__init__(config)
        self._init_tools()
        if self.config.is_helper:
            self.system_tool_format_instructions += self.final_instructions

        if self.config.use_helper:
            # helper_config.system_message is now the fully-populated sys msg of
            # the main SQLAgent.
            self.helper_config = self.config.model_copy()
            self.helper_config.is_helper = True
            self.helper_config.use_helper = False
            self.helper_config.chat_mode = False
            self.helper_agent = SQLHelperAgent(self.helper_config)

    def _validate_config(self, config: "SQLChatAgentConfig") -> None:
        """Validate the configuration to ensure all necessary fields are present."""
        if config.database_session is None and config.database_uri is None:
            raise ValueError("Database information must be provided")

    def _init_database(self) -> None:
        """Initialize the database engine and session."""
        if self.config.database_session:
            self.Session = self.config.database_session
            self.engine = self.Session.bind
        else:
            self.engine = create_engine(self.config.database_uri)
            self.Session = sessionmaker(bind=self.engine)()

    def _init_metadata(self) -> None:
        """Initialize the database metadata."""
        if self.engine is None:
            raise ValueError("Database engine is None")
        self.metadata: MetaData | List[MetaData] = []

        if self.config.multi_schema:
            logger.info(
                "Initializing SQLChatAgent with database: %s",
                self.engine,
            )

            self.metadata = []
            inspector = inspect(self.engine)

            for schema in inspector.get_schema_names():
                metadata = MetaData(schema=schema)
                metadata.reflect(self.engine)
                self.metadata.append(metadata)

                logger.info(
                    "Initializing SQLChatAgent with database: %s, schema: %s, "
                    "and tables: %s",
                    self.engine,
                    schema,
                    metadata.tables,
                )
        else:
            self.metadata = MetaData()
            self.metadata.reflect(self.engine)
            logger.info(
                "SQLChatAgent initialized with database: %s and tables: %s",
                self.engine,
                self.metadata.tables,
            )

    def _init_table_metadata(self) -> None:
        """Initialize metadata for the tables present in the database."""
        if not self.config.context_descriptions and isinstance(self.engine, Engine):
            self.config.context_descriptions = extract_schema_descriptions(
                self.engine, self.config.multi_schema
            )

        if self.config.use_schema_tools:
            self.table_metadata = populate_metadata_with_schema_tools(
                self.metadata, self.config.context_descriptions
            )
        else:
            self.table_metadata = populate_metadata(
                self.metadata, self.config.context_descriptions
            )

    def _init_system_message(self) -> None:
        """Initialize the system message."""
        message = self._format_message()
        self.config.system_message = self.config.system_message.format(mode=message)

        if not self.config.allow_dangerous_operations:
            allowed = sorted(
                t.strip().upper() for t in self.config.allowed_statement_types
            )
            self.config.system_message += (
                f"\n\nIMPORTANT - SECURITY POLICY:\n"
                f"You may ONLY issue SQL queries whose top-level statement "
                f"type is one of: {allowed}. Any other statement type "
                f"(e.g. DDL, COPY, EXEC, multi-statement scripts that "
                f"include a disallowed type) will be REJECTED by the "
                f"executor and not run.\n"
            )

        if self.config.chat_mode:
            self.config.addressing_prefix = self.config.addressing_prefix or SEND_TO
            self.config.system_message += ADDRESSING_INSTRUCTION.format(
                prefix=self.config.addressing_prefix
            )
        else:
            self.config.system_message += DONE_INSTRUCTION

    def _init_tools(self) -> None:
        """Initialize sys msg and tools."""
        # Create a custom RunQueryTool class with the desired max_retained_tokens
        if self.config.max_retained_tokens is not None:

            class CustomRunQueryTool(RunQueryTool):
                _max_retained_tokens = self.config.max_retained_tokens

            self.enable_message([CustomRunQueryTool, ForwardTool])
        else:
            self.enable_message([RunQueryTool, ForwardTool])

        if self.config.use_schema_tools:
            self._enable_schema_tools()
        if not self.config.chat_mode:
            self.enable_message(DoneTool)
            self.enable_message(DonePassTool)

    def _format_message(self) -> str:
        if self.engine is None:
            raise ValueError("Database engine is None")

        """Format the system message based on the engine and table metadata."""
        return (
            SCHEMA_TOOLS_SYS_MSG.format(dialect=self.engine.dialect.name)
            if self.config.use_schema_tools
            else DEFAULT_SYS_MSG.format(
                dialect=self.engine.dialect.name, schema_dict=self.table_metadata
            )
        )

    def _enable_schema_tools(self) -> None:
        """Enable tools for schema-related functionalities."""
        self.enable_message(GetTableNamesTool)
        self.enable_message(GetTableSchemaTool)
        self.enable_message(GetColumnDescriptionsTool)

    def llm_response(
        self, message: Optional[str | ChatDocument] = None
    ) -> Optional[ChatDocument]:
        self.llm_responded = True
        self.used_run_query = False
        return super().llm_response(message)

    def user_response(
        self,
        msg: Optional[str | ChatDocument] = None,
    ) -> Optional[ChatDocument]:
        self.llm_responded = False
        self.used_run_query = False
        return super().user_response(msg)

    def _clarify_answer_instruction(self) -> str:
        """
        Prompt to use when asking LLM to clarify intent of
        an already-generated response
        """
        if self.config.chat_mode:
            return f"""
                you must use the TOOL `{ForwardTool.name()}` with the `agent` 
                parameter set to "User"
                """
        else:
            return f"you must use the TOOL `{DonePassTool.name()}`"

    def _clarifying_message(self) -> str:
        tools_instruction = f"""
          For example you may want to use the TOOL
          `{RunQueryTool.name()}` to further explore the database contents
        """
        if self.config.use_schema_tools:
            tools_instruction += """
            OR you may want to use one of the schema tools to 
            explore the database schema
            """
        return f"""
            The intent of your response is not clear:
            - if you intended this to be the FINAL answer to the user's query,
                {self._clarify_answer_instruction()}
            - otherwise, use one of the available tools to make progress 
                to arrive at the final answer.
                {tools_instruction}
            """

    def handle_message_fallback(
        self, message: str | ChatDocument
    ) -> str | ForwardTool | ChatDocument | None:
        """
        We'd end up here if the current msg has no tool.
        If this is from LLM, we may need to handle the scenario where
        it may have "forgotten" to generate a tool.
        """
        if (
            not isinstance(message, ChatDocument)
            or message.metadata.sender != Entity.LLM
        ):
            return None
        if self.config.chat_mode:
            # send any Non-tool msg to the user
            return ForwardTool(agent="User")
        # Agent intent not clear => use the helper agent to
        # do what this agent should have done, e.g. generate tool, etc.
        # This is likelier to succeed since this agent has no "baggage" of
        # prior conversation, other than the system msg, and special
        # "Intent-interpretation" instructions.
        if self._json_schema_available() and self.config.strict_recovery:
            AnyTool = self._get_any_tool_message(optional=False)
            self.set_output_format(
                AnyTool,
                force_tools=True,
                use=True,
                handle=True,
                instructions=True,
            )
            recovery_message = self._strict_recovery_instructions(
                AnyTool, optional=False
            )
            result = self.llm_response(recovery_message)
            # remove the recovery_message (it has User role) from the chat history,
            # else it may cause the LLM to directly use the AnyTool.
            self.delete_last_message(role=Role.USER)  # delete last User-role msg
            return result
        elif self.config.use_helper:
            response = self.helper_agent.llm_response(message)
            tools = self.try_get_tool_messages(response)
            if tools:
                return response
        # fall back on the clarification message
        return self._clarifying_message()

    def retry_query(self, e: Exception, query: str) -> str:
        """
        Generate an error message for a failed SQL query and return it.

        Parameters:
        e (Exception): The exception raised during the SQL query execution.
        query (str): The SQL query that failed.

        Returns:
        str: The error message.
        """
        logger.error(f"SQL Query failed: {query}\nException: {e}")

        # Optional part to be included based on `use_schema_tools`
        optional_schema_description = ""
        if not self.config.use_schema_tools:
            optional_schema_description = f"""\
            This JSON schema maps SQL database structure. It outlines tables, each 
            with a description and columns. Each table is identified by a key, and holds
            a description and a dictionary of columns, with column 
            names as keys and their descriptions as values.
            
            ```json
            {self.config.context_descriptions}
            ```"""

        # Construct the error message
        error_message_template = f"""\
        {SQL_ERROR_MSG}: '{query}'
        {str(e)}
        Run a new query, correcting the errors.
        {optional_schema_description}"""

        return error_message_template

    def _available_tool_names(self) -> str:
        return ",".join(self.llm_tools_usable)

    def _tool_result_llm_answer_prompt(self) -> str:
        """
        Prompt to use at end of tool result,
        to guide LLM, for the case where it wants to answer the user's query
        """
        if self.config.chat_mode:
            assert self.config.addressing_prefix != ""
            return """
                You must EXPLICITLY address the User with 
                the addressing prefix according to your instructions,
                to convey your answer to the User.
                """
        else:
            return f"""
                you must use the `{DoneTool.name()}` with the `content` 
                set to the answer or result
                """

    def _sqlglot_dialect(self) -> Optional[str]:
        """Map the SQLAlchemy dialect name to a sqlglot dialect name."""
        if self.engine is None:
            return None
        name: str = str(self.engine.dialect.name)
        # sqlglot uses 'postgres', not 'postgresql'; 'tsql' for MSSQL; and it
        # has no 'mariadb' dialect, so a MariaDB engine must read as 'mysql'
        # (an unknown dialect name makes `sqlglot.parse` raise, which the
        # validator reports as an unparseable query).
        mapping: Dict[str, str] = {
            "postgresql": "postgres",
            "mssql": "tsql",
            "mariadb": "mysql",
        }
        return mapping.get(name, name)

    def _executable_query(self, query: str) -> str:
        """The SQL text to send to the engine for an already-validated `query`.

        `_validate_query` classifies what sqlglot parsed, so the engine must
        receive what sqlglot parsed and not the raw text -- on SQL Server the
        two can disagree about where one statement ends and the next begins
        (GHSA-5v53-fvqf-3gq2). Other dialects require a separator between
        statements, so sqlglot and the engine agree there and the text is
        passed through unchanged.

        Args:
            query: The query text, already accepted by `_validate_query`.

        Returns:
            The SQL to execute.

        Raises:
            ValueError: If the query cannot be re-rendered for the dialect.
                The caller must refuse the query, never execute `query`.
        """
        if self.config.allow_dangerous_operations:
            return query
        if self._sqlglot_dialect() != "tsql":
            return query
        return _requote_tsql_aliases(query)

    def _validate_query(self, query: str) -> Optional[str]:
        """
        Check whether `query` is permitted under the agent's security config.

        Returns None if the query may be executed, otherwise an error message
        explaining why it was rejected (to be relayed to the LLM).
        """
        if self.config.allow_dangerous_operations:
            return None

        for pat in _DANGEROUS_SQL_PATTERNS:
            if pat.search(query):
                logger.warning(
                    "SQLChatAgent rejected query matching dangerous pattern "
                    f"{pat.pattern!r}: {query!r}"
                )
                return (
                    f"Query REJECTED for safety: it matches a pattern "
                    f"({pat.pattern!r}) that enables code execution, "
                    f"filesystem access, or other unsafe operations. "
                    f"Rewrite the query without using this construct, or ask "
                    f"the operator to set `allow_dangerous_operations=True` "
                    f"on the SQLChatAgent config."
                )

        allowed = {t.strip().upper() for t in self.config.allowed_statement_types}
        dialect = self._sqlglot_dialect()

        # MySQL and MariaDB execute the contents of a `/*!... */` version
        # comment; sqlglot parses it as a comment, so nothing inside one ever
        # reaches the statement-type check below while the engine still runs it
        # (GHSA-f38q-gq7q-5wcj). Refuse the query outright rather than try to
        # classify text that only one side of the pair can see.
        offsets = _version_comment_offsets(query, dialect)
        if offsets:
            logger.warning(
                f"SQLChatAgent rejected query with a version comment at "
                f"{offsets}: {query!r}"
            )
            return (
                "Query REJECTED for safety: it contains a MySQL/MariaDB "
                "version comment (`/*!...*/` or `/*M!...*/`), whose contents "
                "the database executes but the statement-type check cannot "
                "inspect. Rewrite the query without it, or ask the operator "
                "to set `allow_dangerous_operations=True` on the SQLChatAgent "
                "config."
            )

        # A `--` with nothing white after it is not a comment to MySQL or
        # MariaDB, but is one to sqlglot, so a whole statement can hide inside
        # what sqlglot reads as comment text while the engine still runs it.
        dash_offsets = _bare_dash_comment_offsets(query, dialect)
        if dash_offsets:
            logger.warning(
                f"SQLChatAgent rejected query with a `--` not followed by "
                f"whitespace at {dash_offsets}: {query!r}"
            )
            return (
                "Query REJECTED for safety: it contains `--` that is not "
                "followed by whitespace, which MySQL/MariaDB do not read as a "
                "comment while the statement-type check does, so text the "
                "database would run cannot be inspected. Put a space after "
                "`--` to start a comment, write subtraction as `a - -1`, build "
                "a literal two dashes with `CONCAT('-','-')`, or ask the "
                "operator to set `allow_dangerous_operations=True` on the "
                "SQLChatAgent config."
            )

        try:
            statements = sqlglot.parse(query, read=dialect)
        except Exception as e:
            logger.warning(f"sqlglot failed to parse query {query!r}: {e}")
            return (
                f"Query REJECTED for safety: could not be parsed to verify it "
                f"is a {sorted(allowed)} statement ({e}). Rewrite the query "
                f"more simply, or ask the operator to set "
                f"`allow_dangerous_operations=True` on the SQLChatAgent config."
            )

        # A statement sqlglot could not turn into an expression is reported as
        # `None`, and skipping those once let the whole query through
        # unclassified: `/*!50000 DELETE FROM t */` parses to `[None]` because
        # sqlglot reads a MySQL version comment as a comment, while MySQL
        # executes it (GHSA-f38q-gq7q-5wcj). Fail closed instead -- an
        # unparsed fragment cannot be shown to be an allowed statement type.
        # This also refuses a benign empty statement such as a leading `;`,
        # which produces the same leading `None` a hidden write does: both
        # `;SELECT 1` and `/*!50000 DELETE FROM t */;SELECT 1` parse to a
        # `None` followed by the trailing Select, with what sits between them
        # depending on the sqlglot version. So a `None` is no evidence either
        # way about what the engine will run. The rejection names the cause so
        # the LLM can reissue the query.
        parsed: List[Any] = [stmt for stmt in statements if stmt is not None]
        if not parsed or len(parsed) != len(statements):
            logger.warning(
                f"SQLChatAgent rejected query with an unparseable statement "
                f"(allowed: {sorted(allowed)}): {query!r}"
            )
            return (
                f"Query REJECTED for safety: part of it holds no SQL statement "
                f"that could be parsed, so it cannot be verified to be a "
                f"{sorted(allowed)} statement. A query wrapped entirely in a "
                f"comment, or one with an empty statement such as a stray "
                f"semicolon, is rejected for this reason. Reissue it as a "
                f"single plain statement, not wrapped in a comment and with "
                f"no empty statement, or ask the operator to set "
                f"`allow_dangerous_operations=True` on the SQLChatAgent "
                f"config."
            )

        kind_map = {
            sqlglot_exp.Select: "SELECT",
            sqlglot_exp.Insert: "INSERT",
            sqlglot_exp.Update: "UPDATE",
            sqlglot_exp.Delete: "DELETE",
            sqlglot_exp.Merge: "MERGE",
            sqlglot_exp.Create: "CREATE",
            sqlglot_exp.Drop: "DROP",
            sqlglot_exp.Alter: "ALTER",
            sqlglot_exp.TruncateTable: "TRUNCATE",
            sqlglot_exp.Command: "COMMAND",
        }
        for stmt in parsed:
            kind = next(
                (v for k, v in kind_map.items() if isinstance(stmt, k)),
                type(stmt).__name__.upper(),
            )
            if kind not in allowed:
                logger.warning(
                    f"SQLChatAgent rejected {kind} statement (allowed: "
                    f"{sorted(allowed)}): {query!r}"
                )
                return (
                    f"Query REJECTED for safety: statement type {kind!r} is "
                    f"not in the allowed list {sorted(allowed)}. Rewrite the "
                    f"query as one of the allowed statement types, or ask "
                    f"the operator to extend `allowed_statement_types` "
                    f"(or set `allow_dangerous_operations=True`) on the "
                    f"SQLChatAgent config."
                )
            # The top-level node alone does not determine what a statement
            # writes. A data-modifying CTE
            # (``WITH x AS (DELETE ... RETURNING *) SELECT ...``) and
            # ``SELECT ... INTO tbl`` both parse with a ``Select`` top node, so
            # the check above classifies them as SELECT while the engine still
            # performs the write (GHSA-3gpx-vwr3-xvwx / GHSA-wc83-4cvx-p8xc).
            nested = _nested_write_kinds(stmt, kind_map)
            disallowed = sorted(nested - allowed)
            if disallowed:
                logger.warning(
                    f"SQLChatAgent rejected {kind} statement embedding "
                    f"{disallowed} (allowed: {sorted(allowed)}): {query!r}"
                )
                return (
                    f"Query REJECTED for safety: although this parses as a "
                    f"{kind} statement, it embeds {disallowed}, which is not "
                    f"in the allowed list {sorted(allowed)} -- the database "
                    f"would still perform that write. Rewrite the query "
                    f"without the embedded statement, or ask the operator to "
                    f"extend `allowed_statement_types` (or set "
                    f"`allow_dangerous_operations=True`) on the SQLChatAgent "
                    f"config."
                )
            # AST-side dangerous-function check: catches calls that evaded
            # `_DANGEROUS_SQL_PATTERNS` via quoted identifiers, inline comments,
            # or schema qualification (GHSA-6xc5-4r68-67fc).
            for fn_name in _called_function_names(stmt):
                if _is_dangerous_function_name(fn_name):
                    logger.warning(
                        "SQLChatAgent rejected query calling dangerous "
                        f"function {fn_name!r}: {query!r}"
                    )
                    return (
                        f"Query REJECTED for safety: it calls function "
                        f"{fn_name!r}, which enables code execution, "
                        f"filesystem access, or other unsafe operations. "
                        f"Rewrite the query without using this function, or "
                        f"ask the operator to set "
                        f"`allow_dangerous_operations=True` on the "
                        f"SQLChatAgent config."
                    )
            # A table-valued function can take its arguments through
            # hidden-column constraints rather than a call, so it reaches the
            # filesystem while parsing as an ordinary table reference
            # (GHSA-vqhw-xhff-464q).
            for tbl_name in _dangerous_table_references(stmt):
                logger.warning(
                    "SQLChatAgent rejected query referencing dangerous "
                    f"table-valued function {tbl_name!r}: {query!r}"
                )
                return (
                    f"Query REJECTED for safety: it reads from "
                    f"{tbl_name!r}, a table-valued function that exposes "
                    f"filesystem contents. Rewrite the query without it, or "
                    f"ask the operator to set "
                    f"`allow_dangerous_operations=True` on the SQLChatAgent "
                    f"config."
                )
        return None

    def run_query(self, msg: RunQueryTool) -> str:
        """
        Handle a RunQueryTool message by executing a SQL query and returning the result.

        Args:
            msg (RunQueryTool): The tool-message to handle.

        Returns:
            str: The result of executing the SQL query.
        """
        query = msg.query
        session = self.Session
        self.used_run_query = True

        rejection = self._validate_query(query)
        if rejection is None:
            # The engine must run the statements the validator classified, not
            # the raw text: on SQL Server the two disagree about statement
            # boundaries (GHSA-5v53-fvqf-3gq2). Fail closed -- a query that
            # cannot be re-rendered is refused, never executed as written.
            try:
                query = self._executable_query(query)
            except Exception as e:
                logger.warning(
                    f"SQLChatAgent rejected query it could not re-render for "
                    f"the engine ({e}): {msg.query!r}"
                )
                rejection = (
                    f"Query REJECTED for safety: {e}, so the statements the "
                    f"database would run cannot be shown to be the ones that "
                    f"were checked against the allowed list. Reissue it as a "
                    f"single plain statement, or ask the operator to set "
                    f"`allow_dangerous_operations=True` on the SQLChatAgent "
                    f"config."
                )
        if rejection is not None:
            return f"""
        Below is the result from your use of the TOOL `{RunQueryTool.name()}`:
        ==== result ====
        {rejection}
        ================

        Try a different query that complies with the policy above.
        """

        try:
            logger.info(f"Executing SQL query: {query}")

            query_result = session.execute(text(query))
            session.commit()
            try:
                # attempt to fetch results: should work for normal SELECT queries
                rows = query_result.fetchall()
                n_rows = len(rows)
                if self.config.max_result_rows and n_rows > self.config.max_result_rows:
                    rows = rows[: self.config.max_result_rows]
                    logger.warning(
                        f"SQL query produced {n_rows} rows, "
                        f"limiting to {self.config.max_result_rows}"
                    )

                response_message = self._format_rows(rows)
            except ResourceClosedError:
                # If we get here, it's a non-SELECT query (UPDATE, INSERT, DELETE)
                affected_rows = query_result.rowcount  # type: ignore
                response_message = f"""
                    Non-SELECT query executed successfully. 
                    Rows affected: {affected_rows}
                    """

        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Failed to execute query: {query}\n{e}")
            response_message = self.retry_query(e, query)
        finally:
            session.close()

        final_message = f"""
        Below is the result from your use of the TOOL `{RunQueryTool.name()}`:
        ==== result ====
        {response_message}
        ================
        
        If you are READY to ANSWER the ORIGINAL QUERY:
        {self._tool_result_llm_answer_prompt()}
        OTHERWISE:
             continue using one of your available TOOLs:
             {",".join(self.llm_tools_usable)}
        """
        return final_message

    def _format_rows(self, rows: Sequence[Row[Any]]) -> str:
        """
        Format the rows fetched from the query result into a string.

        Args:
            rows (list): List of rows fetched from the query result.

        Returns:
            str: Formatted string representation of rows.
        """
        # TODO: UPDATE FORMATTING
        return (
            ",\n".join(str(row) for row in rows)
            if rows
            else "Query executed successfully."
        )

    def get_table_names(self, msg: GetTableNamesTool) -> str:
        """
        Handle a GetTableNamesTool message by returning the names of all tables in the
        database.

        Returns:
            str: The names of all tables in the database.
        """
        if isinstance(self.metadata, list):
            table_names = [", ".join(md.tables.keys()) for md in self.metadata]
            return ", ".join(table_names)

        return ", ".join(self.metadata.tables.keys())

    def get_table_schema(self, msg: GetTableSchemaTool) -> str:
        """
        Handle a GetTableSchemaTool message by returning the schema of all provided
        tables in the database.

        Returns:
            str: The schema of all provided tables in the database.
        """
        tables = msg.tables
        result = ""
        for table_name in tables:
            table = self.table_metadata.get(table_name)
            if table is not None:
                result += f"{table_name}: {table}\n"
            else:
                result += f"{table_name} is not a valid table name.\n"
        return result

    def get_column_descriptions(self, msg: GetColumnDescriptionsTool) -> str:
        """
        Handle a GetColumnDescriptionsTool message by returning the descriptions of all
        provided columns from the database.

        Returns:
            str: The descriptions of all provided columns from the database.
        """
        table = msg.table
        columns = msg.columns.split(", ")
        result = f"\nTABLE: {table}"
        descriptions = self.config.context_descriptions.get(table)

        for col in columns:
            result += f"\n{col} => {descriptions['columns'][col]}"  # type: ignore
        return result


class SQLHelperAgent(SQLChatAgent):

    def _clarifying_message(self) -> str:
        tools_instruction = f"""
          For example the Agent may have forgotten to use the TOOL
          `{RunQueryTool.name()}` to further explore the database contents
        """
        if self.config.use_schema_tools:
            tools_instruction += """
            OR the agent may have forgotten to use one of the schema tools to 
            explore the database schema
            """

        return f"""
            The intent of the Agent's response is not clear:
            - if you think the Agent intended this as ANSWER to the 
                user's query,
                {self._clarify_answer_instruction()}
            - otherwise, the Agent may have forgotten to 
              use one of the available tools to make progress 
                to arrive at the final answer.
                {tools_instruction}
            """

    def _init_system_message(self) -> None:
        """Set up helper sys msg"""

        # Note that self.config.system_message is already set to the
        # parent SQLAgent's system_message
        self.config.system_message = f"""
                You role is to help INTERPRET the INTENT of an 
                AI agent in a conversation. This Agent was supposed to generate
                a TOOL/Function-call but forgot to do so, and this is where 
                you can help, by trying to generate the appropriate TOOL
                based on your best guess of the Agent's INTENT.
                
                Below are the instructions that were given to this Agent: 
                ===== AGENT INSTRUCTIONS =====
                {self.config.system_message}
                ===== END OF AGENT INSTRUCTIONS =====
                """

        # note that the initial msg in chat history will contain:
        # - system message
        # - tool instructions
        # so the final_instructions will be at the end of this initial msg

        self.final_instructions = f"""        
        You must take note especially of the TOOLs that are
        available to the Agent. Your reasoning process should be as follows:
        
        - If the Agent's message appears to be an ANSWER to the original query,
          {self._clarify_answer_instruction()}.
          CAUTION - You must be absolutely sure that the Agent's message is 
          an ACTUAL ANSWER to the user's query, and not a failed attempt to use 
          a TOOL without JSON, e.g. something like "run_query" or "done_tool"
          without any actual JSON formatting.
           
        - Else, if you think the Agent intended to use some type of SQL
          query tool to READ or UPDATE the table(s), 
          AND it is clear WHICH TOOL is intended as well as the 
          TOOL PARAMETERS, then you must generate the JSON-Formatted
          TOOL with the parameters set based on your understanding.
          Note that the `{RunQueryTool.name()}` is not ONLY for querying the tables,
          but also for UPDATING the tables.
           
        - Else, use the `{PassTool.name()}` to pass the message unchanged.
            CAUTION - ONLY use `{PassTool.name()}` if you think the Agent's response
            is NEITHER an ANSWER, nor an intended SQL QUERY.
        """

    def llm_response(
        self, message: Optional[str | ChatDocument] = None
    ) -> Optional[ChatDocument]:
        if message is None:
            return None
        message_str = message if isinstance(message, str) else message.content
        instruc_msg = f"""
        Below is the MESSAGE from the SQL Agent. 
        Remember your instructions on how to respond based on your understanding
        of the INTENT of this message:        
        {self.final_instructions}
        
        === AGENT MESSAGE =========
        {message_str}
        === END OF AGENT MESSAGE ===
        """
        # user response_forget to avoid accumulating the chat history
        return super().llm_response_forget(instruc_msg)
