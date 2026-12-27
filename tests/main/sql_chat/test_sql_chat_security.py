"""
Unit tests for SQLChatAgent's query validator (CVE-2026-25879 mitigation).

These tests exercise `_validate_query` and `run_query` directly without an
LLM, so they don't require API credentials.
"""

import re

import pytest

from langroid.exceptions import LangroidImportError

try:
    from sqlalchemy import Column, Integer, String, create_engine
    from sqlalchemy.ext.declarative import declarative_base
    from sqlalchemy.orm import sessionmaker
except ImportError as e:
    raise LangroidImportError(extra="sql", error=str(e))

import sqlglot
from sqlglot import expressions as sqlglot_exp

from langroid.agent.special.sql.sql_chat_agent import (
    SQLChatAgent,
    SQLChatAgentConfig,
    _bare_dash_comment_offsets,
    _nested_write_kinds,
    _requote_tsql_aliases,
    _version_comment_offsets,
)
from langroid.agent.special.sql.utils.tools import RunQueryTool

Base = declarative_base()


class Item(Base):
    __tablename__ = "items"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    s = Session()
    s.add(Item(id=1, name="a"))
    s.commit()
    yield s
    s.close()


def _make_agent(session, **cfg_kwargs):
    cfg = SQLChatAgentConfig(
        database_session=session,
        llm=None,
        use_helper=False,
        **cfg_kwargs,
    )
    return SQLChatAgent(cfg)


# ---------------------------------------------------------------------------
# Validator unit tests
# ---------------------------------------------------------------------------


def test_select_allowed_by_default(session):
    agent = _make_agent(session)
    assert agent._validate_query("SELECT * FROM items") is None


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE items",
        "CREATE TABLE x (id int)",
        "ALTER TABLE items ADD COLUMN y int",
        "UPDATE items SET name='b' WHERE id=1",
        "INSERT INTO items (id, name) VALUES (2, 'b')",
        "DELETE FROM items WHERE id=1",
        "TRUNCATE TABLE items",
    ],
)
def test_non_select_blocked_by_default(session, query):
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None
    assert "REJECTED" in rejection


def test_cve_2026_25879_poc_blocked(session):
    """The exact reproducer from the security advisory must be rejected."""
    agent = _make_agent(session)
    poc = (
        "DROP TABLE IF EXISTS log;\n"
        "CREATE TABLE log(content text);\n"
        "COPY log(content) FROM PROGRAM 'id';\n"
        "SELECT * FROM log;"
    )
    rejection = agent._validate_query(poc)
    assert rejection is not None
    assert "REJECTED" in rejection


@pytest.mark.parametrize(
    "query",
    [
        # PostgreSQL: command execution
        "COPY t FROM PROGRAM 'id'",
        "COPY t (c) FROM PROGRAM 'whoami'",
        # PostgreSQL: server-side file read
        "SELECT pg_read_server_files('/etc/passwd')",
        "SELECT pg_read_binary_file('/etc/shadow')",
        "SELECT pg_ls_dir('/')",
        "SELECT lo_import('/etc/passwd')",
        # MySQL: filesystem
        "SELECT * FROM items INTO OUTFILE '/tmp/x'",
        "SELECT * FROM items INTO DUMPFILE '/tmp/x'",
        "SELECT load_file('/etc/passwd')",
        "LOAD DATA INFILE '/etc/passwd' INTO TABLE items",
        # SQLite: arbitrary code / file access
        "SELECT load_extension('/tmp/evil.so')",
        "ATTACH DATABASE '/etc/passwd' AS p",
        # MSSQL: command execution
        "EXEC xp_cmdshell 'id'",
        "EXEC sp_OACreate 'WScript.Shell', @s OUT",
        "SELECT * FROM OPENROWSET('SQLNCLI', 'connstring', 'q')",
        "BULK INSERT t FROM '/etc/passwd'",
        # Generic: stored programs and extensions
        "CREATE FUNCTION evil() RETURNS void AS $$ ... $$ LANGUAGE plpgsql",
        "CREATE OR REPLACE PROCEDURE p() AS ...",
        "CREATE EXTENSION plpython3u",
    ],
)
def test_dangerous_patterns_blocked(session, query):
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None
    assert "REJECTED" in rejection


@pytest.mark.parametrize(
    "query",
    [
        # PostgreSQL: the pg_read_file / pg_stat_file / pg_ls_* /
        # pg_current_logfile family yields the same file/metadata disclosure
        # primitive as pg_read_server_file but uses different function names.
        "SELECT pg_read_file('postgresql.conf')",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_stat_file('postgresql.conf')",
        "SELECT pg_ls_logdir()",
        "SELECT pg_ls_waldir()",
        "SELECT pg_ls_tmpdir()",
        "SELECT pg_ls_archive_statusdir()",
        "SELECT pg_current_logfile()",
        # SQLite: the DATABASE keyword is optional in the ATTACH grammar.
        "ATTACH '/etc/passwd' AS p",
        # MSSQL: OPENDATASOURCE is the connection-string counterpart of
        # OPENROWSET and can read remote/UNC files.
        "SELECT * FROM OPENDATASOURCE('SQLNCLI11', 'Server=remote').db.sys.tables",
    ],
)
def test_dangerous_pg_file_family_blocked(session, query):
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None
    assert "REJECTED" in rejection


def test_benign_pg_functions_not_blocked(session):
    """Non-disclosure pg_* functions must remain allowed (no over-match)."""
    agent = _make_agent(session)
    assert agent._validate_query("SELECT pg_typeof(1)") is None
    assert agent._validate_query("SELECT pg_backend_pid()") is None


def test_multi_statement_with_buried_drop_blocked(session):
    agent = _make_agent(session)
    rejection = agent._validate_query("SELECT 1; DROP TABLE items")
    assert rejection is not None
    assert "REJECTED" in rejection


def test_allow_dangerous_operations_bypasses_all_checks(session):
    agent = _make_agent(session, allow_dangerous_operations=True)
    poc = "DROP TABLE IF EXISTS log;\n" "COPY log(content) FROM PROGRAM 'id';\n"
    assert agent._validate_query(poc) is None
    assert agent._validate_query("DROP TABLE items") is None
    assert agent._validate_query("EXEC xp_cmdshell 'id'") is None


def test_extended_allowlist_permits_writes(session):
    agent = _make_agent(
        session,
        allowed_statement_types=["SELECT", "INSERT", "UPDATE", "DELETE"],
    )
    assert agent._validate_query("UPDATE items SET name='b' WHERE id=1") is None
    assert agent._validate_query("INSERT INTO items VALUES (2, 'b')") is None
    assert agent._validate_query("DELETE FROM items WHERE id=1") is None
    # Still blocks CREATE/DROP even with writes allowed.
    assert agent._validate_query("DROP TABLE items") is not None
    assert agent._validate_query("CREATE TABLE x (id int)") is not None
    # Still blocks dialect-specific dangerous primitives.
    assert agent._validate_query("SELECT load_extension('e')") is not None


# ---------------------------------------------------------------------------
# Integration tests via run_query (no LLM involved)
# ---------------------------------------------------------------------------


def test_run_query_rejects_drop_without_executing(session):
    agent = _make_agent(session)
    result = agent.run_query(RunQueryTool(query="DROP TABLE items"))
    assert "REJECTED" in result
    # The table must still exist after the rejected call.
    rows = session.execute(
        __import__("sqlalchemy").text("SELECT COUNT(*) FROM items")
    ).scalar()
    assert rows == 1


def test_run_query_allows_select(session):
    agent = _make_agent(session)
    result = agent.run_query(RunQueryTool(query="SELECT name FROM items"))
    assert "REJECTED" not in result
    assert "a" in result


def test_run_query_with_dangerous_ops_allowed_runs_drop(session):
    agent = _make_agent(session, allow_dangerous_operations=True)
    result = agent.run_query(RunQueryTool(query="DROP TABLE items"))
    assert "REJECTED" not in result
    # Sanity check that the table actually got dropped.
    with pytest.raises(Exception):
        session.execute(
            __import__("sqlalchemy").text("SELECT COUNT(*) FROM items")
        ).scalar()


# ---------------------------------------------------------------------------
# Regex-blocklist bypass via quoting / comments / schema qualification
# (GHSA-6xc5-4r68-67fc) -- caught by the AST-side function-name check.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        # Quoted identifier: the `"` between name and `(` defeats `\bpg_..\s*\(`.
        "SELECT \"pg_read_file\"('/etc/passwd')",
        # Inline comment between name and `(`.
        "SELECT pg_read_file/**/('/etc/passwd')",
        # Schema-qualified + quoted.
        "SELECT pg_catalog.\"pg_read_file\"('/etc/passwd')",
        # Schema-qualified (unquoted) form -- equivalent function call.
        "SELECT pg_catalog.pg_read_file('/etc/passwd')",
        # Same tricks applied to the rest of the dangerous family.
        "SELECT \"pg_stat_file\"('x')",
        "SELECT pg_ls_logdir/**/()",
        "SELECT pg_catalog.lo_import('/etc/passwd')",
        # Case-folding: validator must be case-insensitive on the AST too.
        "SELECT PG_READ_FILE('/etc/passwd')",
        "SELECT Pg_Catalog.\"Pg_Read_File\"('x')",
    ],
)
def test_ast_dangerous_function_bypasses_blocked(session, query):
    """The reporter's regex bypasses (and equivalents) must be rejected by the
    AST-side function-name check."""
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None
    assert "REJECTED" in rejection


@pytest.mark.parametrize(
    "query",
    [
        # Benign pg_* functions outside the dangerous prefix set must remain
        # allowed (guard against AST-check over-match).
        "SELECT pg_typeof(1)",
        "SELECT pg_backend_pid()",
        # Quoted/schema-qualified forms of benign functions must also pass.
        'SELECT "pg_typeof"(1)',
        "SELECT pg_catalog.pg_backend_pid()",
        # Ordinary user query.
        "SELECT name FROM items",
    ],
)
def test_ast_check_does_not_overmatch_benign_functions(session, query):
    agent = _make_agent(session)
    assert agent._validate_query(query) is None


# ---------------------------------------------------------------------------
# Nested writes: the top-level parse node does not determine what a statement
# writes (GHSA-3gpx-vwr3-xvwx / GHSA-wc83-4cvx-p8xc).
# ---------------------------------------------------------------------------


NESTED_WRITE_QUERIES = [
    # Data-modifying CTEs: top node parses as Select, the CTE still executes.
    "WITH x AS (DELETE FROM items RETURNING *) SELECT count(*) FROM x",
    "WITH x AS (UPDATE items SET name='b' RETURNING *) SELECT * FROM x",
    "WITH x AS (INSERT INTO items VALUES (2,'b') RETURNING *) SELECT * FROM x",
    # Nested a level deeper, to be sure the walk is recursive.
    "WITH a AS (WITH b AS (DELETE FROM items RETURNING *) SELECT * FROM b)"
    " SELECT * FROM a",
    # SELECT ... INTO creates and populates a table; no nested Create node,
    # it is carried on the Select's `into` arg.
    "SELECT * INTO evil FROM items",
]


@pytest.mark.parametrize("query", NESTED_WRITE_QUERIES)
def test_nested_writes_blocked_under_select_only_default(session, query):
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None, f"nested write slipped through: {query}"
    assert "REJECTED" in rejection


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM items",
        "SELECT count(*) FROM items WHERE name = 'a'",
        # A read-only CTE must still be allowed -- the check keys on the
        # embedded statement type, not on the presence of a WITH clause.
        "WITH x AS (SELECT * FROM items) SELECT count(*) FROM x",
        "WITH a AS (SELECT 1 AS n), b AS (SELECT n FROM a) SELECT * FROM b",
    ],
)
def test_read_only_queries_still_allowed(session, query):
    agent = _make_agent(session)
    assert agent._validate_query(query) is None


def test_nested_write_allowed_when_operator_extends_allowlist(session):
    """The gate keys on `allowed_statement_types`, not on nesting itself."""
    agent = _make_agent(
        session,
        allowed_statement_types=["SELECT", "DELETE"],
    )
    query = "WITH x AS (DELETE FROM items RETURNING *) SELECT count(*) FROM x"
    assert agent._validate_query(query) is None
    # An embedded INSERT is still not in the extended allowlist.
    insert_q = (
        "WITH x AS (INSERT INTO items VALUES (2,'b') RETURNING *) SELECT * FROM x"
    )
    assert agent._validate_query(insert_q) is not None


def test_nested_write_bypass_when_dangerous_ops_allowed(session):
    agent = _make_agent(session, allow_dangerous_operations=True)
    query = "WITH x AS (DELETE FROM items RETURNING *) SELECT count(*) FROM x"
    assert agent._validate_query(query) is None


MERGE_QUERY = (
    "MERGE INTO items t USING items s ON t.id = s.id "
    "WHEN MATCHED THEN UPDATE SET name = s.name "
    "WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
)


def test_merge_actions_are_not_treated_as_nested_statements(session):
    """A MERGE's WHEN actions belong to the merge, not to the allowlist.

    sqlglot parses `WHEN MATCHED THEN UPDATE/INSERT/DELETE` as child write
    nodes. Counting them as nested statements would force an operator who
    allows MERGE to also allow standalone UPDATE/INSERT/DELETE.
    """
    agent = _make_agent(session, allowed_statement_types=["MERGE"])
    assert agent._validate_query(MERGE_QUERY) is None


def test_merge_still_blocked_when_not_allowlisted(session):
    agent = _make_agent(session)  # SELECT-only default
    rejection = agent._validate_query(MERGE_QUERY)
    assert rejection is not None
    assert "REJECTED" in rejection


def test_merge_nested_in_cte_is_still_caught(session):
    """Only the top-level MERGE's own actions are exempt."""
    agent = _make_agent(session)
    query = (
        "WITH x AS (MERGE INTO items t USING items s ON t.id = s.id "
        "WHEN MATCHED THEN UPDATE SET name = s.name RETURNING *) "
        "SELECT * FROM x"
    )
    rejection = agent._validate_query(query)
    assert rejection is not None
    assert "REJECTED" in rejection


# ---------------------------------------------------------------------------
# SQLite `fileio` file-I/O functions, callable from inside a plain SELECT
# (GHSA-vqhw-xhff-464q).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        # Plain call form. No raw-text pattern covers these names (see the
        # comment in `_DANGEROUS_SQL_PATTERNS`); every case here, including
        # the plain one, is caught by the AST function-name check.
        "SELECT readfile('/etc/passwd')",
        "SELECT writefile('/tmp/pwn', 'owned')",
        "SELECT writefile('/tmp/pwn', 'owned', 511)",
        "SELECT lsdir('/')",
        "SELECT edit('x')",
        # `fsdir` is table-valued: it appears in FROM, not in the projection.
        "SELECT * FROM fsdir('/')",
        # Quoted identifier: the `"` between name and `(` would defeat a
        # `\bname\s*\(` pattern, which is part of why the check is on the AST.
        "SELECT \"readfile\"('/etc/passwd')",
        "SELECT \"writefile\"('/tmp/pwn', 'owned')",
        # Inline comment between name and `(`.
        "SELECT readfile/**/('/etc/passwd')",
        "SELECT writefile/**/('/tmp/pwn', 'owned')",
        # Schema qualification.
        "SELECT main.readfile('/etc/passwd')",
        "SELECT main.\"writefile\"('/tmp/pwn', 'owned')",
        # Case folding.
        "SELECT READFILE('/etc/passwd')",
        "SELECT WriteFile('/tmp/pwn', 'owned')",
        # Buried in a subquery / CTE, still a SELECT at the top level.
        "WITH x AS (SELECT writefile('/tmp/pwn', 'owned') AS n) SELECT * FROM x",
        "SELECT (SELECT readfile('/etc/passwd')) AS leaked",
        "SELECT name FROM items WHERE readfile('/etc/passwd') IS NOT NULL",
    ],
)
def test_sqlite_file_io_functions_blocked(session, query):
    """SQLite `fileio` file-I/O functions must be rejected under the
    SELECT-only default (GHSA-vqhw-xhff-464q).

    `writefile` performs a filesystem write from inside a plain SELECT, so
    without this check the `allowed_statement_types` allowlist classifies the
    query as SELECT and authorizes a write it never intended to permit.
    """
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None, f"SQLite file-I/O slipped through: {query}"
    assert "REJECTED" in rejection


def test_sqlite_file_io_still_blocked_with_writes_allowed(session):
    """Extending `allowed_statement_types` must not unblock file I/O."""
    agent = _make_agent(
        session,
        allowed_statement_types=["SELECT", "INSERT", "UPDATE", "DELETE"],
    )
    assert agent._validate_query("SELECT readfile('/etc/passwd')") is not None
    assert agent._validate_query("SELECT writefile('/tmp/pwn', 'x')") is not None


def test_sqlite_file_io_bypassed_by_dangerous_ops_flag(session):
    """`allow_dangerous_operations=True` remains a full bypass, by design."""
    agent = _make_agent(session, allow_dangerous_operations=True)
    assert agent._validate_query("SELECT readfile('/etc/passwd')") is None


@pytest.mark.parametrize(
    "query",
    [
        # SQLite lets a table-valued function take its arguments through
        # hidden-column constraints instead of a call, so this reads
        # /etc/passwd while parsing as an ordinary table reference -- no `(`
        # after the name, and the AST node is a Table, not a Func.
        # https://sqlite.org/vtab.html#tabfunc2
        "SELECT data FROM fsdir WHERE path = '/etc/passwd'",
        "SELECT length(data) FROM fsdir WHERE path = 'pyproject.toml'",
        "SELECT name FROM lsdir WHERE path = '/'",
        # Schema-qualified form of the same.
        "SELECT data FROM main.fsdir WHERE path = '/etc/passwd'",
        # Quoted identifier.
        "SELECT data FROM \"fsdir\" WHERE path = '/etc/passwd'",
        # Case folding, and an alias to hide the name downstream.
        "SELECT f.data FROM FSDIR f WHERE f.path = '/etc/passwd'",
        # Joined onto a legitimate table, and buried in a subquery.
        "SELECT i.name, f.data FROM items i, fsdir f WHERE f.path = '/etc/passwd'",
        "SELECT (SELECT data FROM fsdir WHERE path = '/etc/passwd') AS leaked",
        # A decoy CTE must not launder the reference. A CTE cannot be
        # schema-qualified, so `main.fsdir` still addresses the virtual table
        # even while a CTE named `fsdir` is in scope.
        "WITH fsdir(x) AS (SELECT 1) "
        "SELECT length(data) FROM main.fsdir WHERE path = 'pyproject.toml'",
        # ...and a CTE confined to a subquery does not shadow the outer
        # reference, which still resolves to the virtual table.
        "SELECT length(data) FROM fsdir WHERE path = 'pyproject.toml' "
        "AND EXISTS (WITH fsdir AS (SELECT 1) SELECT * FROM fsdir)",
        # ...nor does a quoted CTE name that only *looks* the same: SQLite
        # keeps the spaces, so `" fsdir "` is a different object and the
        # reference still reaches the virtual table.
        'WITH " fsdir "(x) AS (SELECT 1) '
        "SELECT data FROM fsdir WHERE path = '/etc/passwd'",
        # An empty quoted schema is still a qualifier, so the decoy CTE must
        # not exempt it either.
        'WITH fsdir(x) AS (SELECT 1) SELECT data FROM "".fsdir '
        "WHERE path = '/etc/passwd'",
        # Unqualified-looking but qualified forms with no CTE at all.
        "SELECT data FROM \"\".fsdir WHERE path = '/etc/passwd'",
        "SELECT data FROM temp.fsdir WHERE path = '/etc/passwd'",
    ],
)
def test_sqlite_table_valued_file_io_blocked(session, query):
    """A table-valued file-I/O function used as a bare table must be rejected
    (GHSA-vqhw-xhff-464q)."""
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None, f"table-valued file-I/O slipped through: {query}"
    assert "REJECTED" in rejection


@pytest.mark.parametrize(
    "query",
    [
        # Guard against over-match: a column or alias merely *named* like one
        # of the blocked functions is not a call and must stay allowed.
        "SELECT name AS readfile FROM items",
        "SELECT name AS writefile FROM items",
        # A string literal that merely contains a blocked name is not a call.
        # (A raw-text `name\\s*\\(` pattern would reject these.)
        "SELECT 'writefile(x)'",
        "SELECT 'readfile(/etc/passwd)' AS note",
        "SELECT name FROM items WHERE name <> 'edit('",
        # A CTE shadows a same-named table-valued function, so this reads the
        # CTE and touches no filesystem.
        "WITH fsdir(x) AS (SELECT 1) SELECT * FROM fsdir",
        "WITH lsdir AS (SELECT 1 AS x) SELECT x FROM lsdir",
        # The CTE is still in scope for a reference nested inside the query it
        # is attached to, so this reads the CTE too.
        "WITH fsdir(x) AS (SELECT 1) "
        "SELECT (SELECT count(*) FROM fsdir) AS n FROM items",
        # A CTE declared inside a subquery shadows the reference *within* that
        # subquery.
        "SELECT name FROM items WHERE EXISTS "
        "(WITH fsdir AS (SELECT 1 AS x) SELECT x FROM fsdir)",
        # Ordinary reads must be unaffected.
        "SELECT name FROM items WHERE name = 'a'",
        "SELECT count(*) FROM items",
    ],
)
def test_sqlite_file_io_check_does_not_overmatch(session, query):
    agent = _make_agent(session)
    assert agent._validate_query(query) is None


def test_run_query_rejects_writefile_without_executing(session, tmp_path):
    """End-to-end through `run_query`: no file may be created."""
    target = tmp_path / "pwn.txt"
    agent = _make_agent(session)
    result = agent.run_query(RunQueryTool(query=f"SELECT writefile('{target}', 'x')"))
    assert "REJECTED" in result
    assert not target.exists()


# ---------------------------------------------------------------------------
# `_nested_write_kinds` unit tests. The agent fixture is SQLite-backed, so
# dialect-specific parse shapes are exercised against the helper directly with
# an explicit dialect rather than through a fake agent.
# ---------------------------------------------------------------------------

_KIND_MAP = {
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


def _kinds(query: str, dialect: str) -> set:
    return _nested_write_kinds(sqlglot.parse(query, read=dialect)[0], _KIND_MAP)


@pytest.mark.parametrize(
    "dialect, query, expected",
    [
        # MySQL `SELECT ... INTO @var` assigns a user variable and writes
        # nothing; sqlglot models it as Table(this=Parameter(...)). Treating it
        # as a table creation would reject a legitimate read under the
        # SELECT-only default.
        ("mysql", "SELECT name INTO @x FROM items", set()),
        # A real table target still counts.
        ("postgres", "SELECT * INTO evil FROM items", {"CREATE"}),
        ("tsql", "SELECT * INTO evil FROM items", {"CREATE"}),
        # `into` on a branch of a set operation: the top node is a Union, so
        # checking only the top-level Select would miss the table creation.
        (
            "tsql",
            "SELECT 1 AS x INTO new_t UNION ALL SELECT 2",
            {"CREATE"},
        ),
        # Ordinary reads.
        ("postgres", "SELECT * FROM items", set()),
        ("postgres", "WITH x AS (SELECT 1) SELECT * FROM x", set()),
        # Nested DML under a CTE.
        (
            "postgres",
            "WITH x AS (DELETE FROM items RETURNING *) SELECT * FROM x",
            {"DELETE"},
        ),
        # MERGE actions belong to the merge, not to the allowlist.
        (
            "postgres",
            "MERGE INTO a USING b ON a.id = b.id "
            "WHEN MATCHED THEN UPDATE SET a.n = b.n",
            set(),
        ),
        # ...but only the WHEN ... THEN action itself is exempt. A write in the
        # WHEN *condition* is a separate statement and must still be reported,
        # otherwise the exemption becomes a smuggling route.
        (
            "postgres",
            "MERGE INTO a USING b ON a.id = b.id "
            "WHEN MATCHED AND EXISTS ("
            "WITH x AS (DELETE FROM c RETURNING *) SELECT * FROM x"
            ") THEN UPDATE SET a.n = b.n",
            {"DELETE"},
        ),
        # A MERGE nested inside a CTE is still reported, as MERGE.
        (
            "postgres",
            "WITH x AS (MERGE INTO a USING b ON a.id = b.id "
            "WHEN MATCHED THEN UPDATE SET a.n = b.n RETURNING *) SELECT * FROM x",
            {"MERGE"},
        ),
    ],
)
def test_nested_write_kinds_across_dialects(dialect, query, expected):
    assert _kinds(query, dialect) == expected


# ---------------------------------------------------------------------------
# GHSA-f38q-gq7q-5wcj: MySQL/MariaDB version comments.
#
# MySQL and MariaDB may execute the contents of `/*!... */`, and MariaDB also
# those of its own `/*M!... */`, instead of ignoring them -- it turns on the
# version number carried in the comment -- while sqlglot reads
# both as comments. (`/*M!` is MariaDB-only syntax, and it is refused on every
# dialect anyway: a MySQL-compatible server may well be MariaDB, and the agent
# does not ask. A real `mariadb+...` engine now reads as sqlglot's `mysql`
# dialect -- see tests/main/sql_chat/test_sql_chat_sqlglot_compat.py -- so the
# checks here run on such an engine instead of failing closed on an unknown
# dialect, as they did while `mariadb` was passed through unmapped.) A query
# wrapped entirely in one parsed to `[None]`, which the validator skipped, so
# a write ran under the SELECT-only default; a query with one appended parsed
# as an ordinary Select with the payload stashed in the node's comments.
#
# The agent fixture is SQLite-backed, so these assert what the validator
# decides (the only thing that stands between the LLM and the engine), and are
# repeated with the sqlglot dialect forced to `mysql` to match the report.
# ---------------------------------------------------------------------------

_VERSION_COMMENT_QUERIES = [
    # The advisory's proof of concept: the whole statement inside a version
    # comment. sqlglot parses this to `[None]`.
    "/*!50000 DELETE FROM items WHERE id = 1 */",
    "/*!50000 DROP TABLE items */",
    "/*!50000 INSERT INTO items (id, name) VALUES (2, 'b') */",
    # MariaDB's variant, and the no-version form.
    "/*M!50000 DELETE FROM items */",
    "/*! DELETE FROM items */",
    # Appended to a statement that parses cleanly: the top node is a plain
    # Select, so the statement-type check sees nothing wrong.
    "SELECT 1 /*!50000 , 2 */",
    "SELECT /*!50000 1 */ 2",
    "SELECT * FROM items /*!50000 WHERE 1=0 */",
    "SELECT name FROM items WHERE id = 1 /*!40000 OR 1=1 */",
    "SELECT 1 /*M!50000 , 2 */",
    # Terminated, with an ordinary statement stacked after it.
    "/*!50000 DELETE FROM items */;SELECT 1",
]


@pytest.mark.parametrize("query", _VERSION_COMMENT_QUERIES)
def test_ghsa_f38q_version_comment_blocked(session, query):
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None, f"version comment accepted: {query!r}"
    assert "REJECTED" in rejection
    # Name the guard, not just the outcome: a generic "was rejected" would
    # keep passing if some other check started catching these first, and the
    # version-comment guard could then rot unnoticed.
    assert "version comment" in rejection


@pytest.mark.parametrize("query", _VERSION_COMMENT_QUERIES)
def test_ghsa_f38q_version_comment_blocked_on_mysql(session, query, monkeypatch):
    """Same queries under the dialect the advisory was reported against."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "mysql")
    assert agent._sqlglot_dialect() == "mysql"
    rejection = agent._validate_query(query)
    assert rejection is not None, f"version comment accepted: {query!r}"
    assert "REJECTED" in rejection
    assert "version comment" in rejection


def test_ghsa_f38q_outfile_in_a_version_comment_hits_the_pattern_guard(session):
    """`INTO OUTFILE` is refused earlier, by the raw-text pattern.

    Asserted so the claim stays checked rather than assumed: this query
    exercises none of the version-comment code, and would be refused even if
    that code were removed.
    """
    agent = _make_agent(session)
    rejection = agent._validate_query("SELECT 1 /*!50000 INTO OUTFILE '/tmp/x' */")
    assert rejection is not None
    assert "matches a pattern" in rejection


def test_ghsa_f38q_poc_not_executed_via_run_query(session):
    """The advisory's reproducer, through the tool path, leaves the row alone."""
    from sqlalchemy import text

    agent = _make_agent(session)
    result = agent.run_query(
        RunQueryTool(query="/*!50000 DELETE FROM items WHERE id = 1 */")
    )
    assert "REJECTED" in result
    assert "version comment" in result
    assert session.execute(text("SELECT COUNT(*) FROM items")).scalar() == 1


@pytest.mark.parametrize(
    "query",
    [
        # Nothing to execute at all: previously returned "allowed".
        "/* just a note */",
        "-- just a note",
        "",
        "   ",
        # An empty statement produces the same leading `None` a hidden write
        # does: `;SELECT 1` and `/*!50000 DELETE FROM items */;SELECT 1` both
        # parse to a `None` followed by the trailing Select (what sits between
        # them varies by sqlglot version), so a `None` is no evidence either
        # way about what the engine will run. Refusing both is deliberate --
        # failing closed here is half the fix -- and `SELECT 1;;`, which puts
        # the `None` last, is the same class.
        ";SELECT 1",
        "SELECT 1;;",
    ],
)
def test_ghsa_f38q_unparseable_query_rejected(session, query):
    agent = _make_agent(session)
    rejection = agent._validate_query(query)
    assert rejection is not None, f"unparseable query accepted: {query!r}"
    assert "REJECTED" in rejection
    # Every query here must reach THIS guard; the wording is how that is
    # checked. `/*!50000 DELETE FROM items */;SELECT 1` puts a `None` in the
    # same leading position but is refused earlier, by the version-comment
    # guard, so it is asserted in `_VERSION_COMMENT_QUERIES` instead of here.
    # `SELECT 1; /* just a note */` is in neither list: the shape it parses to
    # is version-dependent (sqlglot 23 gives a lone Select, 30 adds a
    # `Semicolon` the statement-type check refuses), and it is not this fix's
    # surface either way.
    assert "holds no SQL statement" in rejection


@pytest.mark.parametrize(
    "query",
    [
        # `/*!` inside quoted text is data, not a delimiter. Masking the
        # tokenizer's quoted spans is what keeps these allowed.
        # Ordinary comments stay allowed.
        "SELECT name FROM items /* by id */",
        "SELECT name FROM items -- by id",
        "/* leading note */ SELECT name FROM items",
        "SELECT name FROM items # trailing note",
        # `#!` and `--!` open a line comment, never a version comment: only
        # `/*` does. Only the spaced `-- !` form is listed here: MySQL needs
        # whitespace after `--` before it reads a comment at all, so the
        # unspaced `--!` is refused by the separate check below --
        # `test_bare_dash_comment_offsets_helper` covers it.
        "SELECT name FROM items #! by id",
        "SELECT name FROM items -- ! by id",
        # Trailing semicolons must not read as an empty extra statement.
        "SELECT name FROM items;",
        "SELECT 1; SELECT 2;",
    ],
)
def test_ghsa_f38q_legitimate_queries_still_allowed(session, query, monkeypatch):
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "mysql")
    assert agent._validate_query(query) is None, f"wrongly rejected: {query!r}"


@pytest.mark.parametrize(
    "query, expected",
    [
        # Offsets of each executable version-comment opener.
        ("SELECT 1 /*!50000 , 2 */", [9]),
        ("SELECT 1 /*M!50000 , 2 */", [9]),
        ("SELECT 1 /*! , 2 */", [9]),
        ("SELECT /*!50000 1 */ 2", [7]),
        ("/*!50000 DELETE FROM items */", [0]),
        # Several in one query.
        ("SELECT /*!1 */ 1 /*!2 */", [7, 17]),
        # Nothing executable.
        ("SELECT 1 /* plain */", []),
        ("SELECT 1", []),
        # Inside quoted text too: telling data from a delimiter would need a
        # reader that agrees with MySQL on every quoting rule, and sqlglot
        # does not (`--'`), so every opener is reported.
        ("SELECT '/*!50000 DELETE FROM items */' AS s", [8]),
        ("SELECT `/*!50000 x` FROM items", [8]),
        # A line comment is not executable, even though its body also starts
        # with `!` -- only the `/*` delimiter makes one. A quoted `/*!` next
        # to such a comment must not be read as that comment's delimiter.
        ("SELECT 1 #! note", []),
        ("SELECT 1 --! note", []),
        ("SELECT '/*! note */' AS s #! note", [8]),
        # ...but a real one alongside quoted text is still reported.
        ("SELECT '/*!' AS a /*!50000 , 2 */", [8, 18]),
    ],
)
def test_version_comment_offsets_helper(query, expected):
    assert _version_comment_offsets(query, "mysql") == expected


@pytest.mark.parametrize(
    "query, expected",
    [
        ("SELECT 1 # see /*! */", [15]),
        ("SELECT 1 -- see /*! */", [16]),
        # ...or inside another block comment, or an optimizer hint.
        ("SELECT 1 /* see /*! */", [16]),
        ("SELECT /*+ QB_NAME(`/*!`) */ 1", [20]),
    ],
)
def test_version_comment_offsets_flags_opener_in_an_inert_position(query, expected):
    """Known, accepted over-rejection: only quoted spans are excluded.

    An opener a server would not act on -- inside a line comment, inside
    another block comment, or inside an optimizer hint -- is still reported.
    Pinned here so it reads as a decision rather than a bug: excluding these
    would need a second, hand-written reader of the query's comment and hint
    extents, which is the divergence this defect class comes from.
    """
    assert _version_comment_offsets(query, "mysql") == expected


def test_version_comment_hidden_by_dash_dash_quote_is_refused() -> None:
    """sqlglot reads ``--'`` as a line comment; MySQL (no space after ``--``)
    does not, so the opener sqlglot sees as quoted text is live to MySQL.
    Every opener in the raw text must therefore be refused."""
    query = "SELECT 1 --'\n' /*!50000 ;DELETE FROM items */ -- '"
    assert _version_comment_offsets(query, "mysql")


# ---------------------------------------------------------------------------
# A `--` with nothing white after it: MySQL and MariaDB require whitespace or a
# control character after the second dash before `--` starts a comment, while
# sqlglot starts one regardless. So text sqlglot reads as comment content is
# live SQL to the server, and a whole statement can hide from the
# statement-type allowlist.
# ---------------------------------------------------------------------------

# sqlglot reads this as one Select aliased `; DELETE FROM items -- `; MySQL
# reads `1 - -'\n'`, a statement separator, then the DELETE.
_DASH_HIDDEN_DELETE = "SELECT 1 --'\n'; DELETE FROM items -- '"


def test_dash_dash_hidden_statement_is_invisible_to_the_parser():
    """The premise: without the raw-text check the allowlist sees one SELECT.

    Pinned separately from the fix so the hole itself is on record: if a later
    sqlglot reads `--\'` the way MySQL does, this test fails and the raw-text
    rejection can be reconsidered.
    """
    statements = sqlglot.parse(_DASH_HIDDEN_DELETE, read="mysql")
    assert len(statements) == 1
    assert isinstance(statements[0], sqlglot_exp.Select)
    assert _nested_write_kinds(statements[0], _KIND_MAP) == set()


@pytest.mark.parametrize("dialect", ["mysql", "mariadb"])
def test_bare_dash_comment_offsets_flags_mysql_compatible_dialects(dialect):
    assert _bare_dash_comment_offsets(_DASH_HIDDEN_DELETE, dialect) == [9]


@pytest.mark.parametrize("dialect", ["postgres", "tsql", "sqlite", None])
def test_bare_dash_comment_offsets_ignores_other_dialects(dialect):
    """Elsewhere `--` really is a comment, so sqlglot and the engine agree."""
    assert _bare_dash_comment_offsets(_DASH_HIDDEN_DELETE, dialect) == []


# GHSA-5v53-fvqf-3gq2: on SQL Server a statement needs no separator, so the
# engine and sqlglot disagree about where a statement ends. `SELECT 1 DELETE
# FROM items` runs a SELECT and then a DELETE on the server, while sqlglot
# reads one Select whose projection is aliased `DELETE` -- so the validator
# approves a write the allowlist never authorized. The fix sends the engine the
# statements the validator parsed, with alias names quoted.
# ---------------------------------------------------------------------------


class _RecordingSession:
    """Wraps a real session and records the SQL text handed to `execute`."""

    def __init__(self, inner):
        self._inner = inner
        self.executed: list = []

    def execute(self, clause, *args, **kwargs):
        self.executed.append(str(clause))
        return self._inner.execute(clause, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


_TSQL_MISREADS = [
    # (query, the keyword the server would run as its own statement)
    ("SELECT 1 DELETE FROM items", "DELETE"),
    ("SELECT 1 DELETE FROM items WHERE id = 1", "DELETE"),
    ("SELECT 1\nDELETE FROM items", "DELETE"),
    ("SELECT * FROM items EXEC ('UPDATE items SET name = 1')", "EXEC"),
    ("SELECT * FROM items EXECUTE ('x')", "EXECUTE"),
    ("SELECT 1 SHUTDOWN", "SHUTDOWN"),
    ("SELECT 1 CHECKPOINT", "CHECKPOINT"),
    ("SELECT 1 COMMIT", "COMMIT"),
    ("SELECT 1 RECONFIGURE", "RECONFIGURE"),
    ("SELECT id FROM items DELETE", "DELETE"),
    # After WITH ROLLUP / WITH CUBE, sqlglot reads the keyword as a grouping
    # column, not an alias.
    ("SELECT id FROM items GROUP BY id WITH ROLLUP SHUTDOWN", "SHUTDOWN"),
    ("SELECT id FROM items GROUP BY id WITH CUBE\nRECONFIGURE", "RECONFIGURE"),
]


@pytest.mark.parametrize("query, keyword", _TSQL_MISREADS)
def test_ghsa_5v53_misread_keyword_is_quoted(query, keyword):
    """The keyword the engine would run as a statement comes back quoted."""
    rendered = _requote_tsql_aliases(query)
    assert f"[{keyword}]" in rendered
    # ...and nowhere does it still stand unquoted, where T-SQL would read it
    # as the start of the next statement.
    assert not re.search(rf"(?<!\[){keyword}\b", rendered, re.IGNORECASE)


def test_ghsa_5v53_bracket_in_a_misread_argument_cannot_escape_the_quoting():
    """A `]` inside the absorbed text is doubled, so it cannot close the
    bracket and reopen a statement."""
    rendered = _requote_tsql_aliases(
        "SELECT * FROM items EXEC ('x] DELETE FROM items --')"
    )
    assert rendered == "SELECT * FROM items AS [EXEC]([x]] DELETE FROM items --])"


@pytest.mark.parametrize(
    "query, expected",
    [
        # Followed by whitespace or a control character: a real comment, which
        # MySQL and sqlglot read the same way.
        ("SELECT 1 -- note", []),
        ("SELECT 1 --\tnote", []),
        ("SELECT 1 --\nSELECT 2", []),
        ("SELECT 1 --", [9]),
        # The reported form, and the same trick with a space inside the string.
        ("SELECT 1 --'x'", [9]),
        ("SELECT 1 --' '", [9]),
        # Arithmetic without a space is over-rejected, knowingly.
        ("SELECT a--1 FROM t", [8]),
        ("SELECT a - -1 FROM t", []),
        # Every occurrence is reported, including inside quoted text.
        ("SELECT '--x' AS s, b--c FROM t", [8, 20]),
        # The form an earlier advisory's tests listed as an ordinary comment:
        # `--!` is not a version comment, and not a MySQL comment either.
        ("SELECT name FROM items --! by id", [23]),
    ],
)
def test_bare_dash_comment_offsets_helper(query, expected):
    assert _bare_dash_comment_offsets(query, "mysql") == expected


@pytest.mark.parametrize("dialect", ["mysql", "mariadb"])
def test_dash_dash_hidden_statement_is_rejected(session, dialect, monkeypatch):
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: dialect)
    assert agent._sqlglot_dialect() == dialect
    rejection = agent._validate_query(_DASH_HIDDEN_DELETE)
    assert rejection is not None
    assert "not followed by whitespace" in rejection


@pytest.mark.parametrize(
    "query, expected",
    [
        # Ordinary reads are passed through essentially as written; only an
        # alias name gains brackets, which is semantically inert in T-SQL.
        ("SELECT id, name FROM items", "SELECT id, name FROM items"),
        (
            "SELECT TOP 5 a, b FROM t WHERE a > 1 ORDER BY b",
            "SELECT TOP 5 a, b FROM t WHERE a > 1 ORDER BY b",
        ),
        (
            "SELECT COUNT(*) AS n FROM items GROUP BY name",
            "SELECT COUNT(*) AS [n] FROM items GROUP BY [name]",
        ),
        ("SELECT 1 AS [DELETE]", "SELECT 1 AS [DELETE]"),
        # Quoting only alias names keeps forms that sqlglot renders wrongly
        # when every identifier is quoted (`#tmp` -> `#[tmp]`) intact.
        ("SELECT * FROM #tmp", "SELECT * FROM #tmp"),
        ("SELECT * FROM items WITH (NOLOCK)", "SELECT * FROM items WITH (NOLOCK)"),
        (
            "SELECT a.x AS xx, b.y FROM a INNER JOIN b ON a.id = b.id",
            "SELECT a.x AS [xx], b.y FROM a INNER JOIN b ON a.id = b.id",
        ),
    ],
)
def test_ghsa_5v53_legitimate_tsql_reads_are_preserved(query, expected):
    assert _requote_tsql_aliases(query) == expected


def test_ghsa_5v53_requote_fails_closed_on_unparseable_tsql():
    """The helper raises rather than hand back text it could not parse."""
    with pytest.raises(ValueError):
        _requote_tsql_aliases("SELECT 1 FROM")


def test_ghsa_5v53_requote_fails_closed_on_a_commented_out_statement():
    with pytest.raises(ValueError):
        _requote_tsql_aliases("/* nothing here */")


@pytest.mark.parametrize("query, keyword", _TSQL_MISREADS)
def test_ghsa_5v53_run_query_sends_the_validated_statement(
    session, query, keyword, monkeypatch
):
    """End to end: the text that reaches the engine carries no bare keyword."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "tsql")
    assert agent._sqlglot_dialect() == "tsql"
    recorder = _RecordingSession(session)
    agent.Session = recorder

    agent.run_query(RunQueryTool(query=query))

    assert len(recorder.executed) == 1, recorder.executed
    sent = recorder.executed[0]
    assert f"[{keyword}]" in sent
    assert not re.search(rf"(?<!\[){keyword}\b", sent, re.IGNORECASE)


def test_ghsa_5v53_run_query_still_returns_rows_for_the_rewritten_select(
    session, monkeypatch
):
    """The rewrite must leave a working SELECT, not just a safe one."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "tsql")
    result = agent.run_query(RunQueryTool(query="SELECT name AS nm FROM items"))
    assert "a" in result


@pytest.mark.parametrize(
    "query",
    [
        "SELECT id, name FROM items",
        "SELECT id FROM items -- a real comment",
        "SELECT id FROM items\n-- trailing note",
        "SELECT a - -1 AS n FROM items",
    ],
)
def test_dash_dash_check_leaves_legitimate_queries_alone(session, query, monkeypatch):
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "mysql")
    assert agent._validate_query(query) is None


def test_dash_dash_check_is_skipped_for_dangerous_operations(session, monkeypatch):
    """`allow_dangerous_operations=True` means the operator supplies the
    sandbox, so `_validate_query` returns before any of these checks."""
    agent = _make_agent(session, allow_dangerous_operations=True)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "mysql")
    assert agent._validate_query(_DASH_HIDDEN_DELETE) is None


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM items",
        "SELECT 1; DELETE FROM items",
        "SELECT * FROM items DELETE FROM items",
    ],
)
def test_ghsa_5v53_plain_writes_are_still_rejected(session, query, monkeypatch):
    """The statement allowlist still refuses the unambiguous forms."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "tsql")
    assert agent._validate_query(query) is not None


@pytest.mark.parametrize("dialect", ["postgres", "mysql", "sqlite", None])
def test_ghsa_5v53_other_dialects_are_passed_through_unchanged(
    session, dialect, monkeypatch
):
    """Only T-SQL lets a statement follow without a separator, so only T-SQL
    is re-rendered; elsewhere the engine receives the text as written."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: dialect)
    query = "SELECT COUNT(*) AS n FROM items"
    assert agent._executable_query(query) == query


def test_ghsa_5v53_dangerous_operations_opt_out_is_honoured(session, monkeypatch):
    """`allow_dangerous_operations=True` means the operator supplies the
    sandbox, so the text is not rewritten."""
    agent = _make_agent(session, allow_dangerous_operations=True)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "tsql")
    query = "SELECT 1 DELETE FROM items"
    assert agent._executable_query(query) == query


@pytest.mark.parametrize(
    "query",
    [
        # Nothing here carries an unquoted alias, so the caller gets the
        # original text back and sqlglot's tsql generator never sees it. Each
        # of these is a rewrite the generator WOULD apply, and some change
        # meaning: SYSDATETIME loses precision silently, APPROX_DISTINCT is
        # not a SQL Server function at all, JSON_QUERY gains an ISNULL that
        # returns a value where the original returned NULL, DATENAME becomes
        # language-dependent FORMAT, DATEDIFF gains sargability-killing CASTs,
        # and an unknown TVF name is upper-cased (fatal on a case-sensitive
        # collation).
        "SELECT SYSDATETIME()",
        "SELECT APPROX_COUNT_DISTINCT(a) FROM t",
        "SELECT JSON_QUERY(a, '$.x') FROM t",
        "SELECT DATENAME(month, a) FROM t",
        "SELECT DATEDIFF(day, a, b) FROM t",
        "SELECT * FROM dbo.myTvf(1)",
        "SELECT * FROM t WHERE a IS NOT NULL",
        "SELECT id, name FROM items",
    ],
)
def test_ghsa_5v53_no_alias_to_quote_means_no_rewrite_at_all(query):
    """A query with no unquoted alias is handed back byte for byte.

    No unquoted alias means no keyword was absorbed into one, so the raw text
    is exactly as safe as the re-render would have been -- and this keeps the
    generator\'s lossy rewrites off the execution path for every such query.
    """
    assert _requote_tsql_aliases(query) is query


def test_ghsa_5v53_a_type_argument_is_not_an_alias():
    """``PARSE(value AS type)`` models its TYPE as an ``Alias``.

    Bracketing it would emit ``PARSE(\'1\' AS [INT])``, which SQL Server
    rejects: the grammar wants a data-type token there, not a delimited
    identifier. An ``Alias`` directly under a function call is therefore
    skipped.
    """
    query = "SELECT PARSE('1' AS INT)"
    assert _requote_tsql_aliases(query) == query


def test_ghsa_5v53_a_keyword_in_an_argument_list_is_left_alone():
    """...and skipping those aliases reopens nothing.

    ``SELECT PARSE(`` is an INCOMPLETE statement, so a keyword absorbed inside
    the argument list cannot begin a new statement on the server -- unlike one
    that follows a complete expression or table reference.
    """
    query = "SELECT PARSE('x' AS DELETE)"
    assert _requote_tsql_aliases(query) == query


def test_ghsa_5v53_a_keyword_alias_is_still_quoted_outside_a_call():
    """The Func exemption must not leak out to the enclosing projection."""
    rendered = _requote_tsql_aliases("SELECT PARSE('1' AS INT) DELETE")
    assert "[DELETE]" in rendered


@pytest.mark.parametrize(
    "query",
    [
        "SELECT [id] FROM items GROUP BY [id] WITH ROLLUP "
        "IF 1 = 1 BEGIN TRUNCATE TABLE items END",
        "SELECT COUNT(*) FROM items GROUP BY [id] WITH CUBE "
        "IF 1 = 1 BEGIN TRUNCATE TABLE items END",
    ],
)
def test_ghsa_5v53_procedural_block_after_rollup_is_refused(
    session, query, monkeypatch
):
    """An IF/BEGIN block sqlglot nests inside the GROUP BY is not a read."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "_sqlglot_dialect", lambda: "tsql")
    assert agent._validate_query(query) is not None
