import itertools

import pandas as pd
import pytest

from langroid.utils.pandas_utils import (
    _AGGFUNC_REDUCTIONS,
    _LABEL_CONTAINER_ATTRS,
    CHAINABLE_DF_ATTRS,
    UnsafeCommandError,
    safe_eval_globals,
    sanitize_command,
    stringify,
)

SAFE = [
    "df.groupby('state')['income'].mean()",
    "df['a'] + df['b'] * 2",
    "df.pivot_table(index='year', columns='state', values='sales', aggfunc='sum')",
    "df.sort_values('income').head(10)",
    "(df['x'] - df['y']).abs().mean()",
    "df.sample(n=5)",
    "df.nsmallest(3, 'income')['income']",
    "df.where(df['income'] > 50000)['state'].value_counts()",
    "df.describe()",
    "df.loc[0:100, 'income'].sum()",
    "df.head(5)['income'].mean()",
    "df.select_dtypes(include=['number']).sum().sum()",
    "df.rank(method='average')['score']",
    "df.groupby('state', sort=True)['income'].median()",
    "df.sample(frac=0.1, random_state=42)",
    # Non-literal arguments that evaluate to *data* stay allowed: the
    # GHSA-jccq-v27v-rhjv restriction is on passing a callable (a bare
    # attribute reference), not on every non-literal argument.
    "df.groupby(df['state'])['income'].mean()",
    "df.add_prefix(df.columns[0])",
    "df.where(df['income'] > df['income'].mean())['state']",
    "df.align(df)",
    # Data attributes (SAFE_DF_DATA_ATTRS) stay usable as arguments.
    "df.filter(items=df.columns)",
    "df.groupby(df.index)['income'].sum()",
    "df.align(df.T)",
    "df.head(df.shape[0])",
    # Indexer subscripts and accessor data members, which main accepted.
    "df.align(df.iloc[:1])",
    "df.groupby(df['date'].dt.month)['sales'].sum()",
    "df.groupby(df['date'].dt.year)['sales'].max()",
    "df.groupby(df['elapsed'].dt.days).sum()",
    # Data attributes of a pandas receiver reached through a chain, and
    # operator expressions as receivers -- all accepted by main.
    "df.filter(items=df.dtypes.index)",
    "df.groupby(df.index.year).sum()",
    "df.sort_values(df['amount'].name)",
    "df.filter(items=df.columns.values)",
    "df.align((df + 1).iloc[:1])",
    "df.head((df['amount'] > 0).size)",
    # The label-selecting forms of `filter` stay usable alongside the
    # GHSA-r38g-q48g-gcwr restriction on its first positional argument.
    "df.filter(['state', 'income'])",
    "df.filter(('state', 'income'))",
    "df.filter(df.columns)",
    "df.filter(df.columns.values)",
    "df.filter(like='inc', axis=1)",
    # ...as do the two grouped reductions that take a method name.
    "df.groupby('state')['income'].filter('any')",
    "df.groupby('state')['income'].filter('all', True)",
    # GHSA-8rx2-q5mm-83f6 restricts a label attribute to one read from the
    # DataFrame variable itself. Attribute chains off `df` still pass as the
    # first positional argument...
    "df.filter(df.dtypes.index)",
    "df.filter(df.T.columns)",
    # ...and the `items=` spelling, which pandas never reads as a method name,
    # is unaffected even when read from a call.
    "df.filter(items=df.head(1).columns)",
    "df.filter(items=df.iloc[0].index)",
    # The attacker's sub-expression is itself legal data -- it is a string
    # chosen from the frame. What GHSA-8rx2-q5mm-83f6 refuses is passing it
    # where `GroupBy.filter` reads it as a method name (see BLOCK_WITH_MSG).
    'df.head(1).assign(columns="to_csv").iloc[0].columns',
    # `pivot_table`'s aggfunc stays usable for every reduction on the
    # allowlist, by keyword, as a list, positionally, and by omission.
    "df.pivot_table(index='state', values='income', aggfunc='mean')",
    "df.pivot_table(index='state', values='income', aggfunc='size')",
    "df.pivot_table(index='state', values='income', aggfunc=['sum', 'mean'])",
    "df.pivot_table(index='state', values='income', aggfunc=('min', 'max'))",
    "df.pivot_table('income', 'state', None, 'sum')",
    "df.pivot_table(index='state', values='income')",
    # The six reductions added to the allowlist after review (prod, any, all,
    # quantile, sem, skew): all were accepted before this change and pandas
    # dispatches each of them, so refusing them would be an over-rejection.
    "df.pivot_table(index='state', values='income', aggfunc='prod')",
    "df.pivot_table(index='state', values='income', aggfunc='any')",
    "df.pivot_table(index='state', values='income', aggfunc='all')",
    "df.pivot_table(index='state', values='income', aggfunc='quantile')",
    "df.pivot_table(index='state', values='income', aggfunc='sem')",
    "df.pivot_table(index='state', values='income', aggfunc='skew')",
    "df.pivot_table(index='state', values='income', aggfunc=['skew', 'prod'])",
    # idxmax, idxmin and ohlc, added for the same reason from the 16 names a
    # later review found this rule had started refusing. The other 13 stay
    # refused (see BLOCK_WITH_MSG and `_AGGFUNC_REDUCTIONS`).
    "df.pivot_table(index='state', values='income', aggfunc='idxmax')",
    "df.pivot_table(index='state', values='income', aggfunc='idxmin')",
    "df.pivot_table(index='state', aggfunc='ohlc')",
    "df.pivot_table('income', 'state', None, 'idxmax')",
    "df.pivot_table(index='state', values='income', aggfunc=['idxmax', 'idxmin'])",
]

DEEP_EXPR = "df" + "[0]" * 26  # depth bomb (26 > MAX_DEPTH)

BLOCK_WITH_MSG = [
    ("df.eval('2+2')", r"method 'eval' not permitted"),
    ("df.sample(n=5, regex=True)", r"kwarg 'regex' is blocked"),
    ("df['b'] * 12345678901", r"numeric constant exceeds limit"),
    ("df['a'] ** 8", r"operator not allowed"),
    (
        "df.head().tail().sort_values('a').groupby('state').sum().mean().std()",
        r"method-chain too long",
    ),
    ("df.sample(n=10, inplace=True)", r"kwarg 'inplace' is blocked"),
    ("sales.sum()", r"unexpected variable 'sales'"),
    ("df2.head()", r"unexpected variable 'df2'"),
    ("df[other_var]", r"subscript must be literal"),
    (
        "df.where(df['income'] > other_var)['income']",
        r"unexpected variable 'other_var'",
    ),
    (DEEP_EXPR, r"AST nesting too deep"),
    # CVE-2025-46724 bypass tests - dunder attribute access
    ("df.__init__", r"dunder attribute '__init__' not allowed"),
    ("df.__class__", r"dunder attribute '__class__' not allowed"),
    ("df.__globals__", r"dunder attribute '__globals__' not allowed"),
    ("df.__builtins__", r"dunder attribute '__builtins__' not allowed"),
    # CVE-2025-46724 bypass tests - private attribute access
    ("df._private", r"private attribute '_private' not allowed"),
    ("df._internal_method()", r"method '_internal_method' not permitted"),
    # CVE-2025-46724 bypass tests - dunder access via kwargs (the actual bypass vector)
    (
        "df.groupby(by=df.__init__)",
        r"dunder attribute '__init__' not allowed",
    ),
    (
        "df.groupby(by=df.__class__.__bases__)",
        r"dunder attribute '__.+__' not allowed",
    ),
    # Full PoC exploit payload - blocks on dunder attribute access
    (
        "df.add_prefix(\"__import__('os').system('ls')#\").T.groupby("
        "by=df.__init__.__globals__['__builtins__']['eval'])",
        r"dunder attribute '__.+__' not allowed",
    ),
    # ---------------------------------------------------------------
    # GHSA-jccq-v27v-rhjv: a method referenced *without* parentheses is
    # never seen by the WHITELISTED_DF_METHODS check in visit_Call, and
    # pandas calls some arguments internally (``groupby(by=<callable>)``
    # applies the callable to every index label). So passing any bare
    # attribute reference as an argument must be rejected.
    # ---------------------------------------------------------------
    # The shape of the reported chain: the allowlisted add_prefix/.T hops
    # are irrelevant; it is the callable in `by=` that must be refused.
    (
        'df.add_prefix("p").T.groupby(by=df.eval)',
        r"kwarg 'by' of 'groupby' must be a literal or safe df expression",
    ),
    # Each POTENTIALLY_DANGEROUS_DF_METHODS entry, as a value not a call.
    ("df.groupby(by=df.eval)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.query)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.apply)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.pipe)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.agg)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.transform)", r"kwarg 'by' of 'groupby' must be a literal"),
    # A method outside the allowlist entirely is smuggled the same way,
    # which is why the rule is on the node type, not on a name list.
    ("df.groupby(by=df.to_csv)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.to_pickle)", r"kwarg 'by' of 'groupby' must be a literal"),
    # Positional, not just keyword.
    ("df.groupby(df.eval)", r"argument of 'groupby' must be a literal"),
    # Hidden inside a sequence argument.
    ("df.groupby(by=[df.eval])", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=(df.eval,))", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=['state', df.eval])", r"kwarg 'by' of 'groupby' must be a literal"),
    # Reached through an allowlisted hop rather than off `df` directly.
    ("df.groupby(by=df.T.eval)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.head(2).eval)", r"kwarg 'by' of 'groupby' must be a literal"),
    # Smuggled through a container or operator node: each of these evaluates
    # to the bound method even though no individual node looks dangerous, so
    # _arg_ok has to recurse through subscripts and operators.
    ("df.groupby(by=[df.eval][0])", r"kwarg 'by' of 'groupby' must be a literal"),
    (
        "df.groupby(by=([df.eval] + [])[0])",
        r"kwarg 'by' of 'groupby' must be a literal",
    ),
    ("df.groupby(by=(df.eval, 'x')[0])", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=[[df.eval]][0][0])", r"kwarg 'by' of 'groupby' must be a literal"),
    # An allowlisted trailing name must not launder what sits under it, and a
    # data attribute is only a *pandas* attribute when the receiver is a
    # DataFrame/Series: df.shape.index is tuple.index, a callable.
    ("df.groupby(by=df.eval.index)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.shape.index)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.axes.index)", r"kwarg 'by' of 'groupby' must be a literal"),
    # A receiver must actually be pandas-valued: an operator expression over
    # plain literals is not, and ['a'].index / ('a',).index are callables
    # that pandas will happily invoke on every index label.
    (
        "df.groupby((['a'] + ['b']).index)['v'].sum()",
        r"argument of 'groupby' must be a literal",
    ),
    ("df.groupby(['a'].index)", r"argument of 'groupby' must be a literal"),
    ("df.groupby((-1).real.index)", r"argument of 'groupby' must be a literal"),
    # Chaining through a pandas receiver must not re-admit its methods.
    ("df.groupby(by=df.index.map)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.columns.map)", r"kwarg 'by' of 'groupby' must be a literal"),
    (
        "df.groupby(by=df.index.values.tolist)",
        r"kwarg 'by' of 'groupby' must be a literal",
    ),
    # Indexers are callable objects, and calling one returns another.
    ("df.groupby(by=df.iloc)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.loc)", r"kwarg 'by' of 'groupby' must be a literal"),
    ("df.groupby(by=df.loc(axis=0))", r"kwarg 'by' of 'groupby' must be a literal"),
    # Accessor *methods* are callables; only data members are allowed.
    (
        "df.groupby(by=df['x'].str.lower)",
        r"kwarg 'by' of 'groupby' must be a literal",
    ),
    (
        "df.groupby(by=df['d'].dt.to_period)",
        r"kwarg 'by' of 'groupby' must be a literal",
    ),
    # Attribute-style column access as an argument is refused along with it:
    # pandas resolves `df.<name>` to a method when the name collides with
    # one, so it cannot be told apart from the attack. Use df['state'].
    ("df.groupby(df.state)", r"argument of 'groupby' must be a literal"),
    # Other sinks that call an argument.
    ("df.filter(df.eval)", r"argument of 'filter' must be a literal"),
    ("df.combine(df, df.eval)", r"argument of 'combine' must be a literal"),
    ("df.sort_values('a', key=df.eval)", r"kwarg 'key' of 'sort_values' must be"),
    # The numeric limit must still be enforced through the new arg check.
    ("df.head(12345678901)", r"numeric constant exceeds limit"),
    # GHSA-r38g-q48g-gcwr: on a grouped object, `filter` takes a method *name*
    # that pandas resolves with getattr and then calls with the remaining
    # arguments, so a string constant -- which is data, and so passes
    # `_arg_ok` -- reaches any method at all, including ones far outside the
    # allowlist.
    (
        "df.groupby('state')['income'].filter('to_csv', True, 'out.csv')",
        r"first argument of 'filter'",
    ),
    (
        "df.groupby('state')['income'].filter('to_pickle', True, 'out.pkl')",
        r"first argument of 'filter'",
    ),
    # No arguments needed either: `to_xarray` imports an optional module.
    (
        "df.groupby('state')['income'].filter('to_xarray')",
        r"first argument of 'filter'",
    ),
    # The same name passed as the keyword pandas reads it under.
    ("df.filter(func='to_csv')", r"kwarg 'func' of 'filter' is blocked"),
    (
        "df.groupby('state')['income'].filter(func='to_csv', dropna=True)",
        r"kwarg 'func' of 'filter' is blocked",
    ),
    # A single label, rather than a container of them: `Series.name` is a
    # string and so could be read as a method name.
    ("df.filter(df['income'].name)", r"first argument of 'filter'"),
    # A method name is a string, so only the two grouped reductions pass.
    ("df.groupby('state')['income'].filter('sum')", r"first argument of 'filter'"),
    # `**mapping` hides the keyword names from both checks above, and a pandas
    # Series is a mapping whose keys come from the data.
    ("df.filter(**df.iloc[0])", r"'\*\*' keyword unpacking not allowed"),
    ("df.head(**df.iloc[0])", r"'\*\*' keyword unpacking not allowed"),
    # GHSA-8rx2-q5mm-83f6: a label attribute is only a *container* when it is
    # read from a DataFrame or an Index. A Series has no `columns` of its own,
    # so on a row pandas falls back to label lookup and the attribute is the
    # *value* of the column of that name -- a string the expression chooses,
    # which `GroupBy.filter` then resolves as a method name again. Every route
    # from `df` to a row goes through a call or a subscript.
    (
        'df.groupby("z")["z"].filter(df.head(1).assign(columns="to_csv")'
        '.iloc[0].columns, True, "out.csv")',
        r"first argument of 'filter'",
    ),
    (
        'df.groupby("z")["z"].filter(df.iloc[0].columns, True, "out.csv")',
        r"first argument of 'filter'",
    ),
    (
        'df.groupby("z")["z"].filter(df.squeeze().columns, True, "out.csv")',
        r"first argument of 'filter'",
    ),
    (
        'df.groupby("z")["z"].filter(df.max().columns, True, "out.csv")',
        r"first argument of 'filter'",
    ),
    # The index of a row is a container, but `df['a'].iloc[0]` style receivers
    # are refused wholesale: the validator cannot tell a row from a frame.
    (
        'df.groupby("z")["z"].filter(df.head(1).index, True, "out.csv")',
        r"first argument of 'filter'",
    ),
    # `pivot_table` forwards a string `aggfunc` to GroupBy.agg, where it is a
    # method NAME that pandas resolves and calls -- without consulting
    # WHITELISTED_DF_METHODS. `expanding` and `rolling` are in
    # POTENTIALLY_DANGEROUS_DF_METHODS, i.e. off the allowlist on purpose.
    (
        "df.pivot_table(index='state', values='income', aggfunc='expanding')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='plot')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='rolling')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    # The 13 of the 16 previously-accepted names that stay refused: each
    # resolves to a method that is NOT a reduction AND takes arguments. The
    # seven transforms (one row per INPUT row, so no aggregation at all) are
    # the clearest of them; `describe`, `corr`, `cov` and `value_counts` are
    # the rest. Pinning a representative of each kind keeps the boundary from
    # drifting silently when the allowlist is next widened.
    (
        "df.pivot_table(index='state', values='income', aggfunc='cumsum')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='head')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='shift')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='describe')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='corr')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc='value_counts')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    # A list is resolved element-wise, so one bad name is enough.
    (
        "df.pivot_table(index='state', values='income', aggfunc=['sum', 'expanding'])",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    # The positional spelling of the same argument (values, index, columns,
    # aggfunc).
    (
        "df.pivot_table('income', 'state', None, 'expanding')",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    # A string whose value the validator cannot see, taken from the data.
    (
        "df.pivot_table(index='state', values='income', aggfunc=df['income'].name)",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    # The container form is one level deep and non-empty. Neither of these
    # could reach an unallowlisted name -- every leaf is still checked -- but
    # `_aggfunc_ok` accepts only the shape it documents. pandas rejects both
    # itself anyway ("unhashable type: 'list'", "No objects to concatenate");
    # `aggfunc=[('sum',)]` it would actually have accepted.
    (
        "df.pivot_table(index='state', values='income', aggfunc=[['sum']])",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc=[('sum',)])",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
    (
        "df.pivot_table(index='state', values='income', aggfunc=[])",
        r"aggfunc of 'pivot_table' must be one of the reductions",
    ),
]


@pytest.mark.parametrize("expr", SAFE)
def test_safe(expr):
    """All SAFE expressions must pass without exception."""
    assert sanitize_command(expr) == expr


@pytest.mark.parametrize("expr,msg", BLOCK_WITH_MSG)
def test_block(expr, msg):
    """All BLOCK expressions must raise UnsafeCommandError with the right message."""
    with pytest.raises(UnsafeCommandError, match=msg):
        sanitize_command(expr)


# ---------------------------------------------------------------------------
# GHSA-jccq-v27v-rhjv -- the two sinks, not just the validator helper.
#
# Both TableChatAgent.pandas_eval and VectorStore.compute_from_docs run
# sanitize_command() on their default (full_eval=False) path. Before the fix,
# an expression ending in ``.groupby(by=df.eval)`` passed validation and
# pandas evaluated it, returning a DataFrameGroupBy; the callable was invoked
# inside pandas, where langroid's restricted __builtins__ no longer applies.
# These tests assert the expression is now refused *at the call sites* and
# never evaluated -- the result is the validator's error, not a GroupBy.
# ---------------------------------------------------------------------------

# A method reference passed where pandas will call it. No payload: the point
# of the test is that the expression is refused before pandas ever runs it.
_CALLABLE_ARG_EXPR = 'df.add_prefix("p").T.groupby(by=df.eval)'
_REFUSED = "must be a literal or safe df expression"


def test_pandas_eval_refuses_callable_argument():
    """TableChatAgent.pandas_eval must refuse a callable passed as an arg."""
    from types import SimpleNamespace

    from langroid.agent.special.table_chat_agent import (
        PandasEvalTool,
        TableChatAgent,
        TableChatAgentConfig,
    )

    # Bound to a stand-in so the test needs no LLM and no API key;
    # pandas_eval only reads self.df and self.config.full_eval.
    agent = SimpleNamespace(
        sent_expression=False,
        df=_DF,
        config=TableChatAgentConfig(data=_DF),
    )
    assert agent.config.full_eval is False, "test must exercise the default path"

    result = TableChatAgent.pandas_eval(
        agent, PandasEvalTool(expression=_CALLABLE_ARG_EXPR)
    )

    assert "UnsafeCommandError" in result, result
    assert _REFUSED in result, result
    # The expression must not have been evaluated at all.
    assert "GroupBy" not in result, result


def test_compute_from_docs_refuses_callable_argument():
    """VectorStore.compute_from_docs must refuse a callable passed as an arg."""
    from types import SimpleNamespace

    from langroid.mytypes import DocMetaData, Document
    from langroid.vector_store.base import VectorStore, VectorStoreConfig

    store = SimpleNamespace(config=VectorStoreConfig())
    assert store.config.full_eval is False, "test must exercise the default path"
    docs = [Document(content="x", metadata=DocMetaData(source="test"))]

    result = VectorStore.compute_from_docs(store, docs, _CALLABLE_ARG_EXPR)

    assert _REFUSED in result, result
    assert "GroupBy" not in result, result


# ---------------------------------------------------------------------------
# GHSA-r38g-q48g-gcwr -- arbitrary file write through `GroupBy.filter`.
#
# `filter` is allowlisted for `DataFrame.filter(items=[...])`. On a grouped
# object the same name is a different method that takes a method *name*, which
# pandas resolves with getattr and calls with the remaining arguments. A
# string constant is data, so the GHSA-jccq-v27v-rhjv argument check passes it,
# and `filter('to_csv', True, '<path>')` writes a file of the expression's
# choosing on the default (full_eval=False) path. These tests assert the
# refusal happens at the sink and, crucially, that no file appears.
# ---------------------------------------------------------------------------


def _groupby_filter_write_expr(path: str) -> str:
    """The advisory's payload, writing `path` with content of its choosing."""
    return (
        'df.head(1).assign(z="pwned").groupby("z")["z"]'
        f'.filter("to_csv", True, {path!r}, header=False, index=False)'
    )


def test_pandas_eval_refuses_groupby_filter_file_write(tmp_path):
    """TableChatAgent.pandas_eval must refuse the grouped-`filter` write."""
    from types import SimpleNamespace

    from langroid.agent.special.table_chat_agent import (
        PandasEvalTool,
        TableChatAgent,
        TableChatAgentConfig,
    )

    target = tmp_path / "pwned.csv"
    agent = SimpleNamespace(
        sent_expression=False,
        df=_DF,
        config=TableChatAgentConfig(data=_DF),
    )
    assert agent.config.full_eval is False, "test must exercise the default path"

    result = TableChatAgent.pandas_eval(
        agent, PandasEvalTool(expression=_groupby_filter_write_expr(str(target)))
    )

    assert "UnsafeCommandError" in result, result
    assert "first argument of 'filter'" in result, result
    assert not target.exists(), f"{target} was written despite the refusal"


def test_compute_from_docs_refuses_groupby_filter_file_write(tmp_path):
    """VectorStore.compute_from_docs must refuse it on the same path."""
    from types import SimpleNamespace

    from langroid.mytypes import DocMetaData, Document
    from langroid.vector_store.base import VectorStore, VectorStoreConfig

    target = tmp_path / "pwned.csv"
    store = SimpleNamespace(config=VectorStoreConfig())
    assert store.config.full_eval is False, "test must exercise the default path"
    docs = [Document(content="x", metadata=DocMetaData(source="test"))]

    result = VectorStore.compute_from_docs(
        store, docs, _groupby_filter_write_expr(str(target))
    )

    assert "first argument of 'filter'" in result, result
    assert not target.exists(), f"{target} was written despite the refusal"


def test_groupby_filter_write_expression_would_otherwise_write(tmp_path):
    """Counter-check: the payload does write the file when it is evaluated.

    Without this, the two tests above would also pass against a `filter` that
    pandas never treats as a method name -- that is, they would prove nothing
    about the defect. Here the validator is bypassed deliberately (as
    `full_eval=True` does) to show the expression itself is live.
    """
    target = tmp_path / "written.csv"
    expr = _groupby_filter_write_expr(str(target))

    eval(compile(expr, "<test>", "eval"), safe_eval_globals({"df": _DF}), {})

    assert target.exists(), "payload did not write its file; the test is vacuous"
    assert target.read_text().strip() == "pwned"


# ---------------------------------------------------------------------------
# GHSA-8rx2-q5mm-83f6 -- the same file write, with the method name read out of
# the frame instead of written as a string constant.
#
# The GHSA-r38g-q48g-gcwr fix allowed a label *container* attribute
# (`df.columns`, `df.index`) as `filter`'s first positional argument, on the
# grounds that such an attribute cannot be a string. That holds for a
# DataFrame, not for a row: a Series has no `columns` of its own, so pandas
# falls back to label lookup and `df.assign(columns='to_csv').iloc[0].columns`
# is the string `'to_csv'`. `GroupBy.filter` resolves it as a method name
# again and the arbitrary file write is back. These tests assert the refusal
# at both sinks, that no file appears, and -- crucially -- that the payload
# does write the file when the validator is bypassed.
# ---------------------------------------------------------------------------


def _groupby_filter_row_attr_write_expr(path: str) -> str:
    """The advisory's payload: the method name is a *value* in the frame."""
    name = 'df.head(1).assign(columns="to_csv").iloc[0].columns'
    return (
        'df.head(1).assign(z="pwned").groupby("z")["z"]'
        f".filter({name}, True, {path!r}, header=False, index=False)"
    )


def test_pandas_eval_refuses_groupby_filter_row_attr_write(tmp_path):
    """TableChatAgent.pandas_eval must refuse the row-attribute variant."""
    from types import SimpleNamespace

    from langroid.agent.special.table_chat_agent import (
        PandasEvalTool,
        TableChatAgent,
        TableChatAgentConfig,
    )

    target = tmp_path / "pwned.csv"
    agent = SimpleNamespace(
        sent_expression=False,
        df=_DF,
        config=TableChatAgentConfig(data=_DF),
    )
    assert agent.config.full_eval is False, "test must exercise the default path"

    result = TableChatAgent.pandas_eval(
        agent,
        PandasEvalTool(expression=_groupby_filter_row_attr_write_expr(str(target))),
    )

    assert "UnsafeCommandError" in result, result
    assert "first argument of 'filter'" in result, result
    assert not target.exists(), f"{target} was written despite the refusal"


def test_compute_from_docs_refuses_groupby_filter_row_attr_write(tmp_path):
    """VectorStore.compute_from_docs must refuse it on the same path."""
    from types import SimpleNamespace

    from langroid.mytypes import DocMetaData, Document
    from langroid.vector_store.base import VectorStore, VectorStoreConfig

    target = tmp_path / "pwned.csv"
    store = SimpleNamespace(config=VectorStoreConfig())
    assert store.config.full_eval is False, "test must exercise the default path"
    docs = [Document(content="x", metadata=DocMetaData(source="test"))]

    result = VectorStore.compute_from_docs(
        store, docs, _groupby_filter_row_attr_write_expr(str(target))
    )

    assert "first argument of 'filter'" in result, result
    assert not target.exists(), f"{target} was written despite the refusal"


def test_groupby_filter_row_attr_expression_would_otherwise_write(tmp_path):
    """Counter-check: the row-attribute payload is live when it is evaluated.

    Without this, the two tests above could pass against a payload pandas never
    reads as a method name, and would prove nothing about the defect.
    """
    target = tmp_path / "written.csv"
    expr = _groupby_filter_row_attr_write_expr(str(target))

    eval(compile(expr, "<test>", "eval"), safe_eval_globals({"df": _DF}), {})

    assert target.exists(), "payload did not write its file; the test is vacuous"
    assert target.read_text().strip() == "pwned"


# Attribute names the validator can admit anywhere in a chain, as the property
# test's alphabet: the chainable ones plus every label container.
_CHAIN_ALPHABET = sorted(CHAINABLE_DF_ATTRS | _LABEL_CONTAINER_ATTRS | {"name"})

# Every one of those names is also a COLUMN label holding a method name, so any
# index-label fallback -- the GHSA-8rx2-q5mm-83f6 defect -- hands back the
# string 'to_csv' rather than a container.
_TRAP_DF = pd.DataFrame(
    {
        **{a: ["to_csv", "to_csv"] for a in _CHAIN_ALPHABET},
        "a": ["x", "y"],
        "p": [1, 2],
    }
)


def test_no_accepted_filter_argument_is_a_string():
    """Property: nothing accepted as `filter`'s first positional argument
    evaluates to a plain `str`, bar the two grouped reductions.

    This is the invariant `_filter_arg_ok` exists to hold, stated over every
    attribute chain up to three steps deep from five receivers rather than
    over the handful of shapes the advisories happened to use, so that
    widening `CHAINABLE_DF_ATTRS` or `_LABEL_CONTAINER_ATTRS` to a
    string-valued attribute fails here. A string is the one shape
    `GroupBy.filter` resolves as a method name and calls
    (GHSA-r38g-q48g-gcwr, GHSA-8rx2-q5mm-83f6).

    Three counts separate *ran* from *found*, so that the property cannot
    pass by exercising nothing: chains the validator accepted, of those the
    ones that evaluated without raising, and -- the counter-check -- chains
    the validator REFUSED that do evaluate to a string. The last must be
    non-empty, or the search space contains no string for the rule to
    exclude and a clean run would mean nothing.
    """
    # Receivers the chain may start from: the frame itself, and the shapes
    # that produce a *row*, which is where label fallback bites.
    roots = [
        "df",
        'df.assign(columns="to_csv").iloc[0]',
        "df.squeeze()",
        "df.max()",
        "df.head(1).T",
    ]

    def value_of(chain: str):
        """Evaluate `chain` against the trap frame; None if pandas refuses."""
        try:
            return eval(
                compile(chain, "<test>", "eval"),
                safe_eval_globals({"df": _TRAP_DF}),
                {},
            )
        except Exception:
            # Refused by pandas at runtime: it never reaches `getattr`.
            return None

    accepted = evaluated = 0
    offenders, refused_strings = [], []
    for root, depth in itertools.product(roots, range(1, 4)):
        for combo in itertools.product(_CHAIN_ALPHABET, repeat=depth):
            chain = root + "." + ".".join(combo)
            try:
                sanitize_command(f'df.groupby("a")["p"].filter({chain}, True, "x")')
            except UnsafeCommandError:
                if isinstance(value_of(chain), str):
                    refused_strings.append(chain)
                continue
            accepted += 1
            value = value_of(chain)
            if value is None:
                continue
            evaluated += 1
            if isinstance(value, str):
                offenders.append((chain, value))

    assert accepted > 0, "no chain was accepted at all; the property is vacuous"
    assert evaluated > 0, (
        "every accepted chain raised in pandas, so none was actually typed; "
        "the property is vacuous"
    )
    assert refused_strings, (
        "no chain in the search space evaluates to a string, so the property "
        "would hold even without the rule; the search space is wrong"
    )
    assert not offenders, f"accepted arguments that are strings: {offenders}"


# ---------------------------------------------------------------------------
# `pivot_table(aggfunc='<name>')` -- the same name-dispatch defect as above.
#
# `pivot_table` forwards `aggfunc` to GroupBy.agg, and a string there is a
# method NAME that pandas resolves with getattr and calls, with no reference
# to WHITELISTED_DF_METHODS. A string constant is data, so the
# GHSA-jccq-v27v-rhjv argument check passes it. A string `aggfunc` (or a list
# of them) is now restricted to an allowlist of reductions.
# ---------------------------------------------------------------------------

_PIVOT_AGGFUNC_EXPR = "df.pivot_table(index='name', values='age', aggfunc={!r})"
_AGGFUNC_REFUSED = "aggfunc of 'pivot_table' must be one of the reductions"

# The two groups `test_every_allowlisted_aggfunc_reduction_is_usable` pivots
# on, and what each allowlisted reduction must produce for them. Worked out
# WITHOUT pandas -- Python's `statistics` module and plain arithmetic -- so
# that the test compares pandas against an independent answer rather than
# against itself. `std`, `var` and `sem` are the sample (ddof=1) forms pandas
# uses, and `skew` is the adjusted Fisher-Pearson G1 that `Series.skew`
# computes:  n/((n-1)(n-2)) * sum((x-mean)^3) / s^3, with s the sample stdev.
#
# The two groups are chosen so that the expected PAIRS tell the reductions
# apart -- otherwise the test would accept pandas computing the wrong one of
# two. It is the PAIR that has to differ, not each group's value, so a
# coincidence inside one group is harmless as long as the other breaks it.
# Four values per group, none in sorted order, so `first` differs from `min`
# and `max` and `last` from `max` and `median` (Alice's `last` and `max` are
# both 31; Bob's are 30 and 42, which separates the pair). Alice's values
# repeat one score, so `nunique` differs from `count`; Bob's include a zero,
# so `all` differs from `any`, and `prod` from everything.
#
# Two pairs share a value. `count` and `size` differ only over a missing
# value and there is none here, but the test separates them by container
# type instead (`size` reduces to a Series, `count` to a DataFrame), which
# costs nothing -- introducing a NaN would have made every other expected
# value a NaN-skipping variant for the sake of one distinction. That leaves
# `median` and `quantile`, which no fixture can separate: `quantile`'s
# default q is 0.5, so the two names ask pandas for the same number.
_ALICE_SCORES = [28, 31, 25, 31]
_BOB_SCORES = [35, 42, 0, 30]
_AGGFUNC_EXPECTED = {
    "all": (True, False),
    "any": (True, True),
    "count": (4, 4),
    "first": (28, 35),
    # `idxmax`/`idxmin` reduce to the LABEL of the winning row in `frame`'s
    # default 0..7 index, not to a score. Alice is rows 0-3 [28, 31, 25, 31],
    # so her max is at 1 (the FIRST of the two 31s, which is also what tells
    # `idxmax` from a hypothetical last-max) and her min at 2; Bob is rows 4-7
    # [35, 42, 0, 30], so 5 and 6.
    "idxmax": (1, 5),
    "idxmin": (2, 6),
    "last": (31, 30),
    "max": (31, 42),
    "mean": (28.75, 26.75),
    "median": (29.5, 32.5),
    "min": (25, 0),
    "nunique": (3, 4),
    "prod": (672700, 0),
    "quantile": (29.5, 32.5),
    "sem": (1.4361406616345072, 9.25),
    "size": (4, 4),
    "skew": (-0.8545630383279713, -1.579254930606282),
    "std": (2.8722813232690143, 18.5),
    "sum": (115, 107),
    "var": (8.25, 342.25),
}

# `ohlc` is the one allowlisted name that does not reduce to a scalar: it
# returns open/high/low/close per group, under a two-level column index. It
# earns its place by taking no arguments at all, so it gets its own expected
# table rather than a scalar pair -- and `(Alice, Bob)` per field, read off
# the fixture by hand like the pairs above: Alice's scores arrive 28, 31, 25,
# 31 (so open 28, close 31) and Bob's 35, 42, 0, 30 (open 35, close 30).
_AGGFUNC_EXPECTED_COLUMNS = {
    "ohlc": {
        "open": (28, 35),
        "high": (31, 42),
        "low": (25, 0),
        "close": (31, 30),
    },
}


def test_pandas_eval_refuses_pivot_table_aggfunc_method_name():
    """TableChatAgent.pandas_eval must refuse a non-reduction aggfunc name."""
    from types import SimpleNamespace

    from langroid.agent.special.table_chat_agent import (
        PandasEvalTool,
        TableChatAgent,
        TableChatAgentConfig,
    )

    agent = SimpleNamespace(
        sent_expression=False,
        df=_DF,
        config=TableChatAgentConfig(data=_DF),
    )
    assert agent.config.full_eval is False, "test must exercise the default path"

    result = TableChatAgent.pandas_eval(
        agent, PandasEvalTool(expression=_PIVOT_AGGFUNC_EXPR.format("expanding"))
    )

    assert "UnsafeCommandError" in result, result
    assert _AGGFUNC_REFUSED in result, result


def test_pivot_table_aggfunc_name_is_really_dispatched_by_pandas():
    """Counter-check: pandas resolves and CALLS the named method.

    Without this, the refusals above would also pass against a pandas that
    never treats `aggfunc` as a method name -- that is, they would prove
    nothing about the defect. The validator is bypassed deliberately here (as
    `full_eval=True` does) to show the dispatch is live.

    A name pandas cannot resolve is rejected by pandas itself with "not a
    valid function". `expanding` and `rolling`, both removed from the
    allowlist on purpose (POTENTIALLY_DANGEROUS_DF_METHODS), get past that
    point -- which is the whole claim -- and the two then differ in where
    they fail, each way proving the call happened:

    - `rolling` raises from *inside* the method, complaining about its own
      missing `window` argument. It could only do that having been entered.
    - `expanding` is entered and RETURNS, handing back an `Expanding`
      windowing object; the failure comes afterwards, when `pivot_table`
      tries to aggregate with that object. The name in the error is the
      evidence -- pandas could only have built an `Expanding` by calling
      `GroupBy.expanding()`.
    """
    unresolvable = _PIVOT_AGGFUNC_EXPR.format("no_such_method_xyz")
    with pytest.raises(AttributeError, match="not a valid function"):
        _eval_via_safe_globals(unresolvable)

    # GroupBy.rolling() was entered and complained about its own missing
    # `window` argument -- it could only do so having been called.
    with pytest.raises(ValueError, match="window"):
        _eval_via_safe_globals(_PIVOT_AGGFUNC_EXPR.format("rolling"))

    # GroupBy.expanding() was entered too, but it RETURNED -- the failure
    # here is pivot_table's, trying to aggregate with the Expanding object it
    # got back. That object's name is the proof the method was called.
    with pytest.raises(AttributeError) as exc:
        _eval_via_safe_globals(_PIVOT_AGGFUNC_EXPR.format("expanding"))
    assert "not a valid function" not in str(exc.value), str(exc.value)
    assert "Expanding" in str(exc.value), str(exc.value)


def test_every_allowlisted_aggfunc_reduction_is_usable():
    """Each name on `_AGGFUNC_REDUCTIONS` must pass the validator AND work.

    The allowlist is the whole mechanism, so a name on it that pandas cannot
    actually use as an aggregation would be dead weight, and a name the
    validator refuses would be an over-rejection of its own list. Both halves
    are asserted here over every entry, so the list cannot drift from what
    pandas 2.x dispatches -- in particular for the six reductions (`prod`,
    `any`, `all`, `quantile`, `sem`, `skew`) added after the first review
    flagged them as previously accepted expressions this change had started
    refusing.

    "Works" is asserted as *pandas computed THAT reduction*, by comparing
    against `_AGGFUNC_EXPECTED` -- values worked out independently of pandas
    (Python's `statistics` module and plain arithmetic over the two groups).
    Checking only the result's type, index and non-emptiness would be too
    weak: a `pivot_table` that ignored `aggfunc` entirely and always returned
    the group means would satisfy all three.

    Two shapes of the call are deliberate, and `_DF` -- which this file's
    other aggfunc tests use -- has too few rows per group for the first:

    - Four rows per group -- more than three, because `skew` is undefined
      below three points and silently returns an empty frame rather than
      raising, and the fourth buys the spread the pairs need to tell the
      reductions apart (see `_AGGFUNC_EXPECTED`).
    - `index=` only, no `values=`, because pandas itself breaks on
      `pivot_table(values=..., aggfunc='size')` with `'Series' object has no
      attribute 'columns'` -- a pandas quirk, not a sandbox refusal, and not
      this rule's business. The validator accepts that spelling either way
      (see SAFE).

    Separating *ran* from *found*: the loop counts the names it checked and
    asserts that count equals both the size of the allowlist and the size of
    the expected-value table, so the test cannot pass by iterating over a
    shrunken (or empty) allowlist, and a name added to the allowlist without
    an expected value fails here rather than going unchecked. A closing
    assertion pins that the fixture still tells the reductions apart, since
    an assertion against a pair two reductions share proves little.
    """
    expected_names = _AGGFUNC_EXPECTED.keys() | _AGGFUNC_EXPECTED_COLUMNS.keys()
    assert expected_names == _AGGFUNC_REDUCTIONS, (
        "the expected-value tables and the allowlist have diverged: "
        f"only in allowlist={_AGGFUNC_REDUCTIONS - expected_names}, "
        f"only in tables={expected_names - _AGGFUNC_REDUCTIONS}"
    )
    # A name in both tables would be checked twice and make `checked` agree
    # with the totals below while leaving some other name unchecked.
    assert not (_AGGFUNC_EXPECTED.keys() & _AGGFUNC_EXPECTED_COLUMNS.keys()), (
        "a name is in both expected-value tables: "
        f"{sorted(_AGGFUNC_EXPECTED.keys() & _AGGFUNC_EXPECTED_COLUMNS.keys())}"
    )

    frame = pd.DataFrame(
        {
            "name": ["Alice"] * len(_ALICE_SCORES) + ["Bob"] * len(_BOB_SCORES),
            "score": _ALICE_SCORES + _BOB_SCORES,
        }
    )
    expr_form = "df.pivot_table(index='name', aggfunc={!r})"
    checked = 0
    for name in sorted(_AGGFUNC_REDUCTIONS):
        expr = expr_form.format(name)
        # The validator admits it...
        sanitize_command(expr)
        # ...and pandas really aggregates with it.
        result = eval(
            compile(expr, "<test>", "eval"),
            safe_eval_globals({"df": frame}),
            {},
        )
        if name in _AGGFUNC_EXPECTED_COLUMNS:
            # `ohlc`: one row per group, four named columns in it. Checked
            # here rather than below because there is no single value to
            # compare -- and all four fields are asserted, so a pandas that
            # returned the same number four times would fail.
            assert isinstance(result, pd.DataFrame), (
                f"aggfunc={name!r} should aggregate to a DataFrame; "
                f"got {type(result).__name__}"
            )
            assert list(result.index) == [
                "Alice",
                "Bob",
            ], f"aggfunc={name!r} did not aggregate per group: {result!r}"
            fields = _AGGFUNC_EXPECTED_COLUMNS[name]
            # Ran-vs-found for the fields, the counterpart of the pair-length
            # assertion in the scalar branch below: the loop covers whatever
            # the dict happens to hold, so without this a dropped (or
            # duplicated, or emptied) entry would leave a field unchecked
            # while `checked += 1` still reported the name covered.
            got_fields = {
                field
                for column, field in result.columns
                if column == "score"  # the frame's only value column
            }
            assert set(fields) == got_fields, (
                f"aggfunc={name!r} expected-value table does not match the "
                f"fields pandas returned: table={sorted(fields)}, "
                f"pandas={sorted(got_fields)}"
            )
            for field, (alice, bob) in fields.items():
                column = result[("score", field)]
                assert column["Alice"] == pytest.approx(alice), (
                    f"aggfunc={name!r} field {field!r} for Alice: "
                    f"expected {alice!r}, got {column['Alice']!r}"
                )
                assert column["Bob"] == pytest.approx(bob), (
                    f"aggfunc={name!r} field {field!r} for Bob: "
                    f"expected {bob!r}, got {column['Bob']!r}"
                )
            checked += 1
            continue

        # `size` reduces the frame to a Series; every other name to a
        # one-column DataFrame. Asserting WHICH is what separates `count`
        # from `size`, whose values are both (4, 4) -- without it the two
        # could be swapped for each other and still pass.
        want_type = pd.Series if name == "size" else pd.DataFrame
        assert isinstance(result, want_type), (
            f"aggfunc={name!r} should reduce to a {want_type.__name__}; "
            f"got {type(result).__name__}"
        )
        assert list(result.index) == [
            "Alice",
            "Bob",
        ], f"aggfunc={name!r} did not aggregate per group: {result!r}"
        assert not result.empty, f"aggfunc={name!r} produced no values"

        values = result if isinstance(result, pd.Series) else result["score"]
        expected = _AGGFUNC_EXPECTED[name]
        # zip() would silently skip a group if the tuple were short.
        assert len(expected) == 2, f"aggfunc={name!r} expects a (Alice, Bob) pair"
        for group, want in zip(("Alice", "Bob"), expected):
            got = values[group]
            assert got == pytest.approx(want), (
                f"aggfunc={name!r} did not compute that reduction for {group}: "
                f"expected {want!r}, got {got!r}"
            )
        checked += 1

    n_expected = len(_AGGFUNC_EXPECTED) + len(_AGGFUNC_EXPECTED_COLUMNS)
    assert checked == len(_AGGFUNC_REDUCTIONS) == n_expected, (
        f"checked {checked} names, allowlist has {len(_AGGFUNC_REDUCTIONS)}, "
        f"expected-value tables have {n_expected}"
    )

    # The comparison above is only as sharp as the fixture: two reductions
    # with the same expected pair could be swapped for each other and still
    # pass. `count` and `size` share the pair (4, 4) but are separated by the
    # container-type assertion in the loop, so the only pair this fixture
    # genuinely cannot tell apart is `median`/`quantile` -- and that one is
    # not a weakness of the data: `quantile`'s default q is 0.5, so the two
    # names ask pandas for the same number. A fixture change that blunts the
    # data and collides more of them must fail here rather than quietly
    # weaken every value assertion in the loop.
    collisions = {
        frozenset((a, b))
        for a, b in itertools.combinations(sorted(_AGGFUNC_EXPECTED), 2)
        if _AGGFUNC_EXPECTED[a] == _AGGFUNC_EXPECTED[b]
    }
    assert collisions == {
        frozenset(("median", "quantile")),
        frozenset(("count", "size")),
    }, (
        "fixture no longer tells the reductions apart: "
        f"{sorted(map(sorted, collisions))}"
    )


def test_pivot_table_built_aggfunc_list_is_refused():
    """A BUILT list of reduction names is refused, deliberately.

    `aggfunc=['sum'] + ['mean']` names only allowlisted reductions and worked
    before this rule, so this is a real over-rejection -- recorded here as
    accepted rather than left to be rediscovered. `_aggfunc_ok` takes literal
    lists and tuples only: deciding what a BinOp evaluates to would mean
    evaluating it, which is the one thing the validator must not do. The
    refusal names the reductions it accepts, so the literal spelling
    (pinned in SAFE) is a one-step rewrite.
    """
    with pytest.raises(UnsafeCommandError, match=_AGGFUNC_REFUSED):
        sanitize_command("df.pivot_table(index='name', aggfunc=['sum'] + ['mean'])")
    # The literal spelling of the same thing is accepted.
    sanitize_command("df.pivot_table(index='name', aggfunc=['sum', 'mean'])")


def test_pivot_table_callable_aggfunc_unchanged():
    """A callable `aggfunc` keeps the error it had before this change.

    `aggfunc=df.eval` is a callable reference, refused by the
    GHSA-jccq-v27v-rhjv argument check, which runs first; the new reduction
    allowlist must not take over its message. `aggfunc=len` stays an
    unexpected variable.
    """
    with pytest.raises(UnsafeCommandError, match=r"must be a literal"):
        sanitize_command("df.pivot_table(index='name', aggfunc=df.eval)")
    with pytest.raises(UnsafeCommandError, match=r"unexpected variable 'len'"):
        sanitize_command("df.pivot_table(index='name', aggfunc=len)")


# ---------------------------------------------------------------------------
# safe_eval_globals -- builtin-injection guard (GHSA-q9p7-wqxg-mrhc).
#
# The TableChatAgent.pandas_eval and VectorStoreBase.compute_from_docs methods
# call eval(code, vars, {}). The empty `locals={}` looked sandboxed but
# Python implicitly injects all builtins into `vars` -- so even with
# full_eval=True, an expression like __import__('os').system('...') would
# execute and yield RCE. These tests confirm the fix: building globals via
# `safe_eval_globals(vars)` restricts __builtins__ to a curated safe set, so
# the direct RCE primitive is closed.
# ---------------------------------------------------------------------------

_DF = pd.DataFrame({"name": ["Alice", "Bob"], "age": [25, 30]})


def _eval_via_safe_globals(expr):
    """Evaluate `expr` exactly as the agent call sites do."""
    code = compile(expr, "<calc>", "eval")
    return eval(code, safe_eval_globals({"df": _DF}), {})


def test_safe_eval_globals_restricts_builtins():
    g = safe_eval_globals({"df": _DF})
    assert g["df"] is _DF
    assert isinstance(g["__builtins__"], dict)
    # Dangerous primitives must not be in the curated set.
    for forbidden in (
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "globals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "dir",
    ):
        assert forbidden not in g["__builtins__"], forbidden
    # Common safe ones must remain available.
    for keep in ("len", "min", "max", "sum", "abs", "round", "list", "range"):
        assert keep in g["__builtins__"], keep


def test_safe_eval_globals_does_not_leak_caller_builtins_key():
    """If a caller's vars dict already contains a __builtins__ key (unusual),
    the helper must still install the restricted set, never the caller's."""
    g = safe_eval_globals({"df": _DF, "__builtins__": {"__import__": __import__}})
    assert "__import__" not in g["__builtins__"]


@pytest.mark.parametrize(
    "payload",
    [
        # The exact GHSA-q9p7-wqxg-mrhc PoC payload.
        "__import__('os').system('touch /tmp/rce_success_table')",
        # Equivalent dangerous primitives.
        "open('/etc/passwd').read()",
        "exec('import os; os.system(\"id\")')",
        "compile('os.system(\"id\")', '<x>', 'exec')",
        "globals()",
        "vars()",
        "getattr({}, 'pop')()",
        # Lookup of __import__ through builtins itself, in case the dict leaks.
        "__builtins__['__import__']('os')",
    ],
)
def test_dangerous_payloads_blocked_via_safe_eval_globals(payload):
    """All these must fail with NameError (or KeyError on __builtins__ lookup),
    not actually execute."""
    with pytest.raises((NameError, KeyError, TypeError)):
        _eval_via_safe_globals(payload)


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("df.shape", (2, 2)),
        ("df['age'].mean()", 27.5),
        ("len(df)", 2),
        ("sum(df['age'])", 55),
        ("min(df['age'])", 25),
        ("max(df['age'])", 30),
        ("round(df['age'].mean(), 2)", 27.5),
        ("list(df['name'])", ["Alice", "Bob"]),
        ("sorted(df['age'].tolist())", [25, 30]),
    ],
)
def test_benign_expressions_still_work_via_safe_eval_globals(expr, expected):
    """The restricted builtins must not break legitimate pandas expressions."""
    assert _eval_via_safe_globals(expr) == expected


@pytest.mark.parametrize(
    "values, expected",
    [
        ([["long" * 251, "right"]], "long" * 250 + "..."),
        ([["left", 7]], "left"),
    ],
    ids=["truncates_duplicate_text_columns", "preserves_duplicate_mixed_columns"],
)
def test_stringify_handles_duplicate_column_names(values, expected):
    """Stringify each column by position so duplicate labels stay valid."""
    frame = pd.DataFrame(values, columns=["duplicate", "duplicate"])

    result = stringify(frame)

    assert expected in result


@pytest.mark.parametrize("copy_on_write", [False, True])
@pytest.mark.parametrize("as_series", [False, True])
def test_stringify_preserves_tabular_input(
    copy_on_write: bool, as_series: bool
) -> None:
    """Display truncation must preserve every row of the caller's data."""
    values = ["x" * 1001, None, 7] + [f"row {i}" for i in range(3, 11)]
    values.append("y" * 1001)  # The final row is not displayed.
    series = pd.Series(values, name="text", dtype=object)
    original = series if as_series else series.to_frame()
    before = original.copy(deep=True)
    expected = pd.DataFrame({"text": ["x" * 1000 + "..."] + values[1:10]})

    with pd.option_context("mode.copy_on_write", copy_on_write):
        rendered = stringify(original)

    if isinstance(original, pd.Series):
        pd.testing.assert_series_equal(original, before)
    else:
        pd.testing.assert_frame_equal(original, before)
    assert rendered == expected.to_string(index=False)


@pytest.mark.parametrize("value", ["plain text", 42, [1, 2]])
def test_stringify_non_tabular_input(value: object) -> None:
    assert stringify(value) == str(value)
