"""``pct_change(fill_method=<name>)`` must not dispatch arbitrary methods.

``GroupBy.pct_change`` runs ``getattr(self, fill_method)(limit=limit)``, so the
string is a method name that pandas calls without consulting the sandbox's
method allowlist.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from langroid.agent.special.table_chat_agent import (
    PandasEvalTool,
    TableChatAgent,
    TableChatAgentConfig,
)
from langroid.utils.pandas_utils import UnsafeCommandError, sanitize_command

REFUSED = "fill_method of 'pct_change' must be None or one of"


def _pandas_eval(expr: str) -> str:
    """Run *expr* through the real sink, on its default (sandboxed) path."""
    df = pd.DataFrame({"name": ["a", "a", "b", "b"], "x": [1.0, 2.0, 4.0, 5.0]})
    config = TableChatAgentConfig(data=df)
    assert config.full_eval is False
    agent = SimpleNamespace(sent_expression=False, df=df, config=config)
    return str(TableChatAgent.pandas_eval(agent, PandasEvalTool(expression=expr)))


@pytest.mark.parametrize(
    "expr",
    [
        "df.pct_change()",
        "df.pct_change(2)",
        "df.pct_change(1, None)",
        "df.pct_change(periods=2, fill_method=None)",
        "df['x'].pct_change(fill_method='pad')",
        "df['x'].pct_change(fill_method='backfill')",
        "df.groupby('name').pct_change()",
        "df.groupby('name')['x'].pct_change(fill_method='ffill')",
        "df.groupby('name')['x'].pct_change(1, 'bfill')",
    ],
)
def test_legitimate_pct_change_accepted(expr: str) -> None:
    assert sanitize_command(expr) == expr


@pytest.mark.parametrize(
    "expr",
    [
        "df.groupby('name').pct_change(None, 'to_csv')",
        "df.groupby('name').pct_change(fill_method='to_csv')",
        "df.groupby('name')['x'].pct_change(1, 'rolling')",
        "df.groupby('name').pct_change(fill_method='__reduce__')",
        # An allowlisted method that pandas would run, but not a fill method.
        "df.groupby('name').pct_change(fill_method='cummax')",
        # Values the validator cannot see, or that are not a single name.
        "df.groupby('name').pct_change(fill_method=df['x'].name)",
        "df.groupby('name').pct_change(fill_method='to_' + 'csv')",
        "df.groupby('name').pct_change(fill_method=['ffill'])",
        # Nested inside a larger expression.
        "df.groupby('name').pct_change(1, 'to_csv').head(1)",
    ],
)
def test_other_fill_method_refused(expr: str) -> None:
    with pytest.raises(UnsafeCommandError, match=REFUSED):
        sanitize_command(expr)


def test_pandas_eval_refuses_method_name() -> None:
    result = _pandas_eval("df.groupby('name').pct_change(None, 'to_csv')")
    assert "UnsafeCommandError" in result, result
    assert REFUSED in result, result


def test_pandas_eval_still_computes_grouped_pct_change() -> None:
    expr = "df.groupby('name')['x'].pct_change(fill_method=None).max()"
    assert "1.0" in _pandas_eval(expr)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_pandas_really_dispatches_the_name() -> None:
    """Counter-check: unsandboxed, pandas calls whatever method is named.

    ``cummax`` is no fill method, yet it runs: the decreasing group is replaced
    by its running maximum, so its change is 0 rather than -0.5.
    """
    df = pd.DataFrame({"name": ["a", "a"], "x": [4.0, 2.0]})
    grouped = df.groupby("name")["x"]
    assert grouped.pct_change(fill_method=None).iloc[1] == -0.5
    assert grouped.pct_change(fill_method="cummax").iloc[1] == 0.0
