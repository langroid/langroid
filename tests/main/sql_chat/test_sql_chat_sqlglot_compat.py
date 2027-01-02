"""
Tests for SQLChatAgent's sqlglot compatibility surface.

Two things are pinned here, neither of which the other sql_chat tests can
see, since those run against whatever sqlglot happens to be installed and
against a SQLite engine:

- the declared `sqlglot` lower bound in `pyproject.toml` is high enough that
  every `sqlglot_exp.<Name>` the validator references actually exists
  (`IfBlock` is the newest such name and arrived only in sqlglot 29.0.0, so
  a lower floor permits a sqlglot in which `_validate_query` raises
  AttributeError the first time it is called -- see `MIN_SQLGLOT` below); and
- a MariaDB engine's SQLAlchemy dialect name is translated to a dialect
  sqlglot knows, since sqlglot has no `mariadb` dialect.

No LLM or network access is needed.
"""

import re
from pathlib import Path
from typing import Any, Iterator, List

import pytest
from packaging.version import Version

from langroid.exceptions import LangroidImportError

try:
    from sqlalchemy import Column, Integer, String, create_engine
    from sqlalchemy.engine import Engine
    from sqlalchemy.ext.declarative import declarative_base
    from sqlalchemy.orm import Session, sessionmaker
except ImportError as e:
    raise LangroidImportError(extra="sql", error=str(e))

import sqlglot
from sqlglot import expressions as sqlglot_exp

from langroid.agent.special.sql import sql_chat_agent as sql_chat_agent_module
from langroid.agent.special.sql.sql_chat_agent import SQLChatAgent, SQLChatAgentConfig

Base = declarative_base()

# The empirically determined floor: the OLDEST sqlglot on which the whole SQL
# security suite (tests/main/sql_chat/test_sql_chat_security.py) passes. Both
# ways of measuring it give the same answer now, 29.0.0:
#
# - 29.0.0 is where `_validate_query` stops CRASHING. `_nested_write_kinds`
#   references `sqlglot_exp.IfBlock` (added for GHSA-5v53-fvqf-3gq2, which
#   counts a T-SQL `IF ... BEGIN ... END` nested below a SELECT as a COMMAND),
#   and that class does not exist before sqlglot 29.0.0. Below it the first
#   call raises AttributeError -- which `run_query` does not catch, so every
#   query raises out of the tool handler.
# - 29.0.0 is also where it WORKS: the security suite is `265 passed` at
#   29.0.0 and at every version measured above it, and red at every version
#   measured below it. At 28.10.1, the last release below the floor, all 109
#   failures are that missing `IfBlock`; 25.21.0 adds 4 more, where sqlglot
#   cannot yet parse the T-SQL `PARSE(...)` the requoting tests use.
#
# Measured by installing each candidate into this repo's venv and running
# test_sql_chat_security.py on it, bisecting 25.21.0 (red) .. 30.13.0 (green):
#
#     25.21.0   113 failed, 152 passed
#     27.3.1    109 failed, 156 passed
#     28.0.0    109 failed, 156 passed
#     28.7.0    109 failed, 156 passed
#     28.10.1   109 failed, 156 passed   <- last red
#     29.0.0    265 passed               <- floor
#     29.0.1    265 passed
#     30.0.3    265 passed
#     30.1.0    265 passed
#     30.13.0   265 passed               (the version uv.lock resolves)
#
# Maintained by hand: both tests below check name existence against the
# INSTALLED sqlglot, so neither can catch this constant being wrong. Closing
# that needs a CI job that installs the floor version.
MIN_SQLGLOT: Version = Version("29.0.0")

REPO_ROOT: Path = Path(__file__).resolve().parents[3]


class Item(Base):
    __tablename__ = "items"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)


@pytest.fixture
def session() -> Iterator[Session]:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    s = session_factory()
    s.add(Item(id=1, name="a"))
    s.commit()
    yield s
    s.close()


def _make_agent(session: Session, **cfg_kwargs: Any) -> SQLChatAgent:
    cfg = SQLChatAgentConfig(
        database_session=session,
        llm=None,
        use_helper=False,
        **cfg_kwargs,
    )
    return SQLChatAgent(cfg)


def _version(version: str) -> Version:
    """Parse a version string into a PEP 440 comparable version.

    ``packaging`` is used rather than a hand-rolled numeric split because a
    split that merely truncates at the first non-numeric component makes a
    pre-release compare EQUAL to the release it names: ``29.0.0.dev0``
    would satisfy a ``>=29.0.0`` floor it is actually below. sqlglot does
    publish ``...dev0`` releases, and ``packaging`` orders them correctly.
    It is a pytest dependency, so it is always present where tests run.

    Args:
        version: A PEP 440 version, e.g. ``"29.0.0"`` or ``"30.0.0.dev0"``.

    Returns:
        The parsed version.
    """
    return Version(version)


def _declared_sqlglot_floors() -> List[str]:
    """Read every declared `sqlglot` lower bound from pyproject.toml.

    Returns:
        The version strings of each `sqlglot>=X` requirement, in file order.
    """
    pyproject = REPO_ROOT / "pyproject.toml"
    assert pyproject.is_file(), f"pyproject.toml not found at {pyproject}"
    text = pyproject.read_text()
    return re.findall(r'"sqlglot>=([0-9][0-9.]*)"', text)


# ---------------------------------------------------------------------------
# The declared sqlglot floor
# ---------------------------------------------------------------------------


def test_every_declared_sqlglot_floor_is_high_enough() -> None:
    """All five `sqlglot>=` pins must sit at or above the empirical floor."""
    floors = _declared_sqlglot_floors()
    # The regex finding nothing would make every assertion below vacuous, so
    # assert the read itself worked before asserting what it found.
    assert floors, "no 'sqlglot>=' requirement found in pyproject.toml"
    assert len(floors) == 5, f"expected 5 sqlglot pins, found {len(floors)}"
    assert len(set(floors)) == 1, f"inconsistent sqlglot floors: {set(floors)}"
    for floor in floors:
        assert _version(floor) >= MIN_SQLGLOT, (
            f"declared sqlglot floor {floor} is below {MIN_SQLGLOT}: "
            f"`sqlglot.expressions.IfBlock` is missing before 29.0.0, so "
            f"`_validate_query` raises AttributeError and the security suite "
            f"is red at every lower version -- see MIN_SQLGLOT above"
        )


def test_installed_sqlglot_satisfies_the_declared_floor() -> None:
    """The sqlglot actually installed must satisfy what pyproject declares."""
    floors = _declared_sqlglot_floors()
    assert floors, "no 'sqlglot>=' requirement found in pyproject.toml"
    installed = _version(sqlglot.__version__)
    for floor in floors:
        assert installed >= _version(floor), (
            f"installed sqlglot {sqlglot.__version__} is below the declared "
            f"floor {floor}"
        )


def test_version_comparison_orders_prereleases_below_the_release() -> None:
    """A `...dev0` of the floor must NOT satisfy the floor.

    Pins the ordering the two tests above rely on: a numeric-truncating
    parse would make `29.0.0.dev0` compare equal to `29.0.0` and so pass
    a floor it is below. The two control assertions keep this from passing
    vacuously if `_version` ever stops comparing at all.
    """
    assert _version("29.0.0.dev0") < MIN_SQLGLOT
    assert _version("28.10.1") < MIN_SQLGLOT
    # Controls: the release itself and a later one do satisfy the floor.
    assert _version("29.0.0") >= MIN_SQLGLOT
    assert _version("30.13.0") >= MIN_SQLGLOT


def test_every_referenced_sqlglot_expression_exists() -> None:
    """Every `sqlglot_exp.<Name>` the module uses must exist in sqlglot.

    The names are harvested from the source rather than hard-coded, so a
    newly referenced expression is covered without touching this test.
    """
    source = Path(sql_chat_agent_module.__file__).read_text()
    names = sorted(set(re.findall(r"sqlglot_exp\.([A-Za-z_][A-Za-z0-9_]*)", source)))
    # Guard against a silently empty harvest (a rename of the import alias
    # would otherwise turn this into a test of nothing).
    assert len(names) >= 10, f"suspiciously few sqlglot_exp references: {names}"
    assert "Alter" in names, "expected Alter among the referenced expressions"
    missing = [name for name in names if not hasattr(sqlglot_exp, name)]
    assert missing == [], (
        f"sqlglot {sqlglot.__version__} lacks {missing}; raise the sqlglot "
        f"floor in pyproject.toml"
    )


# ---------------------------------------------------------------------------
# MariaDB dialect mapping
# ---------------------------------------------------------------------------


def _mariadb_engine() -> Engine:
    """Build a real (unconnected) SQLAlchemy engine for MariaDB."""
    engine = create_engine("mariadb+pymysql://u:p@localhost/db")
    assert engine.dialect.name == "mariadb", engine.dialect.name
    return engine


def test_sqlglot_has_no_mariadb_dialect() -> None:
    """Why the mapping is needed: sqlglot knows `mysql`, not `mariadb`."""
    assert sqlglot.parse("SELECT 1", read="mysql")
    with pytest.raises(ValueError, match="Unknown dialect 'mariadb'"):
        sqlglot.parse("SELECT 1", read="mariadb")


def test_sqlglot_dialect_maps_mariadb_to_mysql(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "engine", _mariadb_engine())
    assert agent._sqlglot_dialect() == "mysql"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("mariadb+pymysql://u:p@localhost/db", "mysql"),
        ("mysql+pymysql://u:p@localhost/db", "mysql"),
        ("sqlite:///:memory:", "sqlite"),
    ],
)
def test_sqlglot_dialect_mapping(
    session: Session,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    expected: str,
) -> None:
    """The MariaDB entry must not disturb the other dialect names."""
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "engine", create_engine(url))
    assert agent._sqlglot_dialect() == expected


def test_validator_accepts_a_select_on_a_mariadb_engine(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain SELECT must pass the validator on a MariaDB engine.

    Without the mapping, `sqlglot.parse(..., read="mariadb")` raises and the
    validator refuses every query on such an engine as unparseable.
    """
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "engine", _mariadb_engine())
    assert agent._validate_query("SELECT * FROM items") is None


def test_validator_still_blocks_a_write_on_a_mariadb_engine(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mapping must not weaken the statement-type allowlist.

    The rejection must name the statement type: a bare "was rejected" would
    also pass on an unmapped `mariadb`, where every query is refused as
    unparseable, and so would say nothing about the allowlist.
    """
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "engine", _mariadb_engine())
    rejection = agent._validate_query("DELETE FROM items WHERE id = 1")
    assert rejection is not None
    assert "REJECTED" in rejection
    assert "statement type 'DELETE'" in rejection


def test_validator_still_blocks_version_comments_on_a_mariadb_engine(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GHSA-f38q-gq7q-5wcj's guard still fires on a MariaDB engine.

    The guard runs before `sqlglot.parse`, so this held under the unmapped
    `mariadb` name too; it is asserted here so that making MariaDB queries
    parse at all cannot quietly route around it.
    """
    agent = _make_agent(session)
    monkeypatch.setattr(agent, "engine", _mariadb_engine())
    rejection = agent._validate_query("/*M!50000 DELETE FROM items */")
    assert rejection is not None
    assert "version comment" in rejection
