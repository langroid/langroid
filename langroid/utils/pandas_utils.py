import ast
from typing import Any, Dict

import pandas as pd

COMMON_USE_DF_METHODS = {
    "T",
    "abs",
    "add",
    "add_prefix",
    "add_suffix",
    "agg",
    "aggregate",
    "align",
    "all",
    "any",
    "apply",
    "applymap",
    "assign",
    "at",
    "at_time",
    "between_time",
    "bfill",
    "clip",
    "combine",
    "combine_first",
    "convert_dtypes",
    "corr",
    "corrwith",
    "count",
    "cov",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "describe",
    "diff",
    "dot",
    "drop_duplicates",
    "duplicated",
    "eq",
    "eval",
    "ewm",
    "expanding",
    "explode",
    "filter",
    "first",
    "groupby",
    "head",
    "idxmax",
    "idxmin",
    "infer_objects",
    "interpolate",
    "isin",
    "kurt",
    "kurtosis",
    "last",
    "le",
    "loc",
    "lt",
    "gt",
    "ge",
    "iloc",
    "mask",
    "max",
    "mean",
    "median",
    "melt",
    "min",
    "mode",
    "mul",
    "nlargest",
    "nsmallest",
    "notna",
    "notnull",
    "nunique",
    "pct_change",
    "pipe",
    "pivot",
    "pivot_table",
    "prod",
    "product",
    "quantile",
    "query",
    "rank",
    "replace",
    "resample",
    "rolling",
    "round",
    "sample",
    "select_dtypes",
    "sem",
    "shift",
    "skew",
    "sort_index",
    "sort_values",
    "squeeze",
    "stack",
    "std",
    "sum",
    "tail",
    "transform",
    "transpose",
    "unstack",
    "value_counts",
    "var",
    "where",
    "xs",
}

POTENTIALLY_DANGEROUS_DF_METHODS = {
    "eval",
    "query",
    "apply",
    "applymap",
    "pipe",
    "agg",
    "aggregate",
    "transform",
    "rolling",
    "expanding",
    "resample",
}

WHITELISTED_DF_METHODS = COMMON_USE_DF_METHODS - POTENTIALLY_DANGEROUS_DF_METHODS


# DataFrame attributes that hold *data* rather than a callable, so they stay
# usable as call arguments (e.g. ``df.filter(items=df.columns)``). These are
# allowlists on purpose: any other attribute reference as an argument is
# refused, since a name that collides with a method resolves to that method
# (GHSA-jccq-v27v-rhjv). See :func:`_arg_ok`.
SAFE_DF_DATA_ATTRS = {
    "T",
    "axes",
    "columns",
    "dtype",
    "dtypes",
    "empty",
    "index",
    "name",
    "names",
    "ndim",
    "shape",
    "size",
    "values",
}

# Attributes that evaluate to a pandas object (DataFrame, Series or Index), so
# attribute access may continue through them -- ``df.dtypes.index`` and
# ``df.index.year`` are pandas data. Anything else in SAFE_DF_DATA_ATTRS
# yields a tuple, ndarray or scalar whose own attributes are NOT pandas
# attributes: ``df.shape.index`` is ``tuple.index``, a callable.
# NOTE: ``axes`` is deliberately absent -- it returns a plain list, so
# ``df.axes.index`` would be ``list.index``, a callable.
CHAINABLE_DF_ATTRS = {"T", "columns", "dtypes", "index"}

# Index/position accessors. Usable as the receiver of a subscript
# (``df.iloc[:1]``), never as a value of their own: the indexer object is
# itself callable, and calling it returns another callable indexer.
INDEXER_ATTRS = {"loc", "iloc", "at", "iat"}

# Namespace accessors (``df['d'].dt.month``, ``df['s'].str.len()``).
ACCESSOR_ATTRS = {"cat", "dt", "sparse", "str"}

# Members of those accessors that hold data rather than a callable. Accessor
# *methods* (``.str.lower``) stay refused as references; calling them
# (``.str.lower()``) is a Call and unaffected.
ACCESSOR_DATA_MEMBERS = {
    "categories",
    "codes",
    "components",
    "date",
    "day",
    "days",
    "day_of_week",
    "day_of_year",
    "end_time",
    "dayofweek",
    "dayofyear",
    "days_in_month",
    "daysinmonth",
    "hour",
    "is_leap_year",
    "is_month_end",
    "is_month_start",
    "is_quarter_end",
    "is_quarter_start",
    "is_year_end",
    "is_year_start",
    "microsecond",
    "minute",
    "month",
    "nanosecond",
    "ordered",
    "quarter",
    "second",
    "seconds",
    "start_time",
    "time",
    "tz",
    "week",
    "weekday",
    "weekofyear",
    "year",
}


# Terminal attribute names that hold data, on any pandas receiver. The two
# sets are merged because the same names are data on a DataFrame, a Series
# and an Index: ``df.index.year`` and ``df['d'].dt.year`` are both data.
_DATA_ATTRS = SAFE_DF_DATA_ATTRS | ACCESSOR_DATA_MEMBERS


def _pandas_valued(node: ast.AST) -> bool:
    """Return True if *node* evaluates to a pandas object.

    Attribute access is only meaningful as a *pandas* attribute when the
    receiver is a DataFrame, Series or Index; otherwise an allowlisted name
    belongs to some other object (``df.shape.index`` is ``tuple.index``, a
    callable).

    Args:
        node: The AST node of the receiver.

    Returns:
        True if the node evaluates to a pandas object.
    """
    if isinstance(node, (ast.Name, ast.Call)):
        # NOTE: treating every allowlisted call as pandas-valued is a bet that
        # no whitelisted method returns an object carrying a *dangerous*
        # callable under one of the data-attribute names. The cases found so
        # far are benign -- e.g. GroupBy.size, dict.values, str.index,
        # tuple.index, Timestamp.date -- in that they search, size or convert,
        # and none interprets a string handed to it as Python code or as a
        # module name; the list is not exhaustive. Tightening this would mean
        # mapping each method to its result type (open-ended, and a
        # conservative "unknown" would reject many legitimate expressions);
        # the complete alternative is a runtime check at the two sinks that
        # rejects a callable argument, including one nested in a sequence
        # argument, since pandas accepts a list of groupers.
        return True
    if isinstance(node, ast.BinOp):
        # Arithmetic involving a pandas object yields a pandas object, e.g.
        # ``(df + 1).iloc[:1]``. At least one operand must be pandas-valued:
        # ``(['a'] + ['b']).index`` is ``list.index``, a callable.
        return _pandas_valued(node.left) or _pandas_valued(node.right)
    if isinstance(node, ast.UnaryOp):
        return _pandas_valued(node.operand)
    if isinstance(node, ast.Compare):
        # e.g. ``(df['a'] > 0).size``
        return _pandas_valued(node.left) or any(
            _pandas_valued(c) for c in node.comparators
        )
    if isinstance(node, ast.Subscript):
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr in INDEXER_ATTRS:
            return _pandas_valued(value.value)
        return _pandas_valued(value)
    if isinstance(node, ast.Attribute):
        return node.attr in CHAINABLE_DF_ATTRS and _pandas_valued(node.value)
    return False


BLOCKED_KW = {
    "engine",
    "parser",
    "inplace",
    "regex",
    "dtype",
    "converters",
    "eval",
}
MAX_CHAIN = 6
MAX_DEPTH = 25
NUMERIC_LIMIT = 1_000_000_000


class UnsafeCommandError(ValueError):
    """Raised when a command string violates security policy."""

    pass


def _literal_ok(node: ast.AST) -> bool:
    """Return True if *node* is a safe literal (and within numeric limit)."""
    if isinstance(node, ast.Constant):
        if (
            isinstance(node.value, (int, float, complex))
            and abs(node.value) > NUMERIC_LIMIT
        ):
            raise UnsafeCommandError("numeric constant exceeds limit")
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_literal_ok(elt) for elt in node.elts)
    if isinstance(node, ast.Slice):
        return all(
            sub is None or _literal_ok(sub)
            for sub in (node.lower, node.upper, node.step)
        )
    return False


def _arg_ok(node: ast.AST) -> bool:
    """Return True if *node* may be passed as a call argument.

    Several pandas APIs *call* an argument they are given --
    ``df.groupby(by=<callable>)`` applies it to every index label, for
    instance. :meth:`CommandValidator.visit_Call` only checks the name of a
    method that is being *called*, so an unparenthesized reference such as
    ``df.eval`` is a callable in disguise that would otherwise slip past
    :data:`WHITELISTED_DF_METHODS` and be invoked inside pandas, where
    langroid's restricted ``__builtins__`` no longer applies
    (GHSA-jccq-v27v-rhjv). Methods outside the allowlist entirely
    (``df.to_csv`` and friends) are smuggled the same way, which is why the
    rule is structural rather than a list of method names.

    An argument must therefore evaluate to *data*: a safe literal, a method
    call (itself allowlisted), the DataFrame name, a data attribute from
    :data:`SAFE_DF_DATA_ATTRS`, or a subscript / sequence / arithmetic /
    comparison expression built from those. Every container and operator node
    is recursed into, because a callable is otherwise easily smuggled through
    one -- ``[df.eval][0]`` and ``([df.eval] + [])[0]`` both evaluate to the
    bound method while every individual node looks innocuous.

    Note that attribute-style *column* access (``df.state``) is refused as an
    argument: pandas resolves attribute access to the method whenever the name
    collides with one, so the two cases are indistinguishable here. Use
    ``df['state']`` instead -- the bracket form the agent's system-message
    examples use. Outside argument position ``df.state.mean()`` still works.

    Args:
        node: The AST node of a positional argument or keyword value.

    Returns:
        True if the node is an acceptable argument, False otherwise.

    Raises:
        UnsafeCommandError: If a numeric literal exceeds ``NUMERIC_LIMIT``.
    """
    if _literal_ok(node):
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_arg_ok(elt) for elt in node.elts)
    if isinstance(node, ast.Slice):
        return all(
            sub is None or _arg_ok(sub) for sub in (node.lower, node.upper, node.step)
        )
    if isinstance(node, ast.Subscript):
        # ``visit_Subscript`` already requires a literal index; the *indexed*
        # value still has to be data, or ``[df.eval][0]`` gets through.
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr in INDEXER_ATTRS:
            # ``df.iloc[:1]`` -- indexing an indexer yields data.
            return _pandas_valued(value.value)
        return _arg_ok(value)
    if isinstance(node, ast.BinOp):
        return _arg_ok(node.left) and _arg_ok(node.right)
    if isinstance(node, ast.UnaryOp):
        return _arg_ok(node.operand)
    if isinstance(node, ast.Compare):
        return _arg_ok(node.left) and all(_arg_ok(c) for c in node.comparators)
    if isinstance(node, ast.Attribute):
        if node.attr in INDEXER_ATTRS:
            # The bare indexer object is callable.
            return False
        receiver = node.value
        if isinstance(receiver, ast.Attribute) and receiver.attr in ACCESSOR_ATTRS:
            # ``df['d'].dt.month`` -- a data member of a namespace accessor.
            return node.attr in ACCESSOR_DATA_MEMBERS and _pandas_valued(receiver.value)
        # A data attribute, and only off something pandas-valued, so that
        # ``df.index.year`` works while ``df.shape.index`` does not.
        return node.attr in _DATA_ATTRS and _pandas_valued(receiver)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in INDEXER_ATTRS:
            # ``df.loc(axis=0)`` returns another callable indexer.
            return False
        # Any other allowlisted method call returns data, never a callable.
        return True
    return isinstance(node, ast.Name)


# ``GroupBy.filter`` resolves a method *name* itself, so the two reductions
# below are the only string arguments ``filter`` may receive. See
# :func:`_filter_arg_ok`. Both are allowlisted methods in their own right and
# take no path-like argument.
_GROUPBY_FILTER_REDUCTIONS = {"all", "any"}

# Data attributes that evaluate to a pandas or numpy *container* -- of labels
# (``columns``, ``index``, ``axes``), of values (``values``, ``T``) or of
# dtypes (``dtypes``) -- rather than to a single label. What they have in
# common, and the reason this set exists, is that none of them can be a string
# for pandas to read as a method name. Subset of :data:`SAFE_DF_DATA_ATTRS`;
# see :func:`_filter_arg_ok` for why ``name`` is not among them.
_LABEL_CONTAINER_ATTRS = {"T", "axes", "columns", "dtypes", "index", "values"}


def _attribute_chain_off_df(node: ast.AST) -> bool:
    """Return True if *node* is the DataFrame variable, reached only through
    attribute access.

    An attribute in :data:`_LABEL_CONTAINER_ATTRS` holds a container only when
    the object it is read from *defines* that attribute. A Series defines
    ``index``, ``values``, ``axes`` and ``T``, but not ``columns``: for a name
    it does not define, pandas falls back to index-label lookup, so on a row
    the attribute is the **value** of the entry with that name, and the
    expression chooses that value --
    ``df.assign(columns='to_csv').iloc[0].columns`` is the string ``'to_csv'``
    (GHSA-8rx2-q5mm-83f6, an incomplete fix for GHSA-r38g-q48g-gcwr).

    Every route from the DataFrame to a *row* goes through a call
    (``df.squeeze()``, ``df.max()``) or a subscript (``df.iloc[0]``,
    ``df['a']``), so requiring a pure attribute chain off the variable itself
    rules all of them out. What remains is reachable from the DataFrame by
    attribute alone, and :func:`_arg_ok` / :func:`_pandas_valued` have already
    confined the intermediate steps of that chain to
    :data:`CHAINABLE_DF_ATTRS`: a DataFrame (``df.T``), an Index
    (``df.columns``, ``df.index``) or the dtypes Series (``df.dtypes``). Label
    lookup on that one Series yields a dtype -- a numpy one, an
    ``ExtensionDtype`` for an extension column, or a Series of them where the
    label is duplicated -- and never a string, so no chain this function
    admits can be read as a method name.
    :meth:`CommandValidator.visit_Name` has also rejected every variable but
    the one the caller bound as the data frame; both call sites of
    :func:`sanitize_command` bind a DataFrame to it.

    Args:
        node: The AST node the label attribute is read from.

    Returns:
        True if *node* is an attribute chain rooted at the DataFrame variable.
    """
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


def _filter_arg_ok(node: ast.AST) -> bool:
    """Return True if *node* is an acceptable first argument of ``filter``.

    ``filter`` is allowlisted for ``DataFrame.filter(items=[...])``, which
    selects labels. On a *grouped* object the same name is a different method:
    ``GroupBy.filter(func, dropna, *args, **kwargs)`` accepts a method name and
    pandas resolves it itself -- ``pandas/core/groupby/generic.py`` builds
    ``lambda x: getattr(x, func)(*args, **kwargs)``. So
    ``df.groupby('z')['z'].filter('to_csv', True, '<path>')`` calls a method
    that is *not* on the allowlist, with arguments of its choice, and writes a
    file of its choosing (GHSA-r38g-q48g-gcwr). :func:`_arg_ok` cannot catch
    it: a string constant is data, which is exactly what that check asks for.

    The validator does not know the type of the receiver, so the shape of the
    argument is what distinguishes the two methods. A sequence of labels, or a
    pandas data attribute holding them (``df.columns``, ``df.index``), can only
    be the ``items`` of ``DataFrame.filter``; a method name can only be a
    string. The two reductions in :data:`_GROUPBY_FILTER_REDUCTIONS` stay
    permitted as the one string form that is a genuine grouped filter.

    Refusing everything else costs the positional forms that passed before
    GHSA-r38g-q48g-gcwr but are not one of the shapes above:
    ``filter(<allowlisted call>)``, e.g. ``filter(df.head(2))``; a slice or
    index of a label container, ``filter(df.columns[:2])``; an expression
    building a sequence, ``filter(['a'] + ['b'])``; and -- the one this
    function stopped accepting for GHSA-8rx2-q5mm-83f6, the rest having gone
    with the earlier fix -- a label attribute read from anything but the
    DataFrame variable itself, ``filter(df.head(2).columns)``. Each is still
    accepted under ``items=``, where pandas cannot read it as a method name
    (whether pandas then likes the value is its own business:
    ``items=df.head(2)`` validates but raises, as it did before either fix).
    Also still accepted:
    ``like=``, positional label sequences, and every label attribute reached
    from the variable by attribute access alone: ``df.columns``,
    ``df.columns.values``, ``df.index``, ``df.T.columns``,
    ``df.dtypes.index``, and the two reductions.
    (``filter(df.columns.tolist())`` is refused here too, but
    was refused before this change as well and under its own message, since
    ``tolist`` is not an allowlisted method; ``items=df.columns.tolist()`` is
    refused for the same reason, before and after.)

    Only the FIRST positional argument is restricted, because that is the one
    pandas reads as ``func``. Of the rest, index 1 is ``GroupBy.filter``'s own
    ``dropna`` and the remainder are forwarded to the resolved method, which
    here can only be ``all``/``any``; those are harmless, and :func:`_arg_ok`
    still checks every argument's shape.

    Args:
        node: The AST node of the first positional argument of ``filter``.

    Returns:
        True if the node is either one of the two reductions in
        :data:`_GROUPBY_FILTER_REDUCTIONS`, which pandas does read as a method
        name, or a shape that cannot evaluate to a string at all: a sequence
        display, whose elements :func:`_arg_ok` checks, or a label, value or
        dtype attribute read off the data frame -- which is a container, or,
        reached through ``dtypes``, a dtype.
    """
    if isinstance(node, ast.Constant):
        return node.value in _GROUPBY_FILTER_REDUCTIONS
    if isinstance(node, (ast.Tuple, ast.List)):
        # A sequence of labels: ``df.filter(['a', 'b'])``. Elements are
        # checked by `_arg_ok` as usual.
        return True
    if isinstance(node, ast.Attribute):
        # ``df.columns`` / ``df.index`` / ``df.columns.values``: a container of
        # labels, which pandas cannot read as a method name. `_arg_ok` has
        # already confirmed it is a data attribute off a pandas object.
        # ``name`` is excluded although it is such an attribute: it evaluates
        # to a single *string* (a column label, or an index label that may come
        # from the data), which is the one shape this check exists to refuse.
        # The attribute must also be read from the DataFrame variable itself:
        # on a *row* the same name is a column's value, which the expression
        # picks (GHSA-8rx2-q5mm-83f6). See :func:`_attribute_chain_off_df`.
        return node.attr in _LABEL_CONTAINER_ATTRS and _attribute_chain_off_df(
            node.value
        )
    return False


# The reductions a string ``aggfunc`` may name. See :func:`_aggfunc_ok`. All
# are reductions that return a scalar per group and take no path-like
# argument; all but ``size`` are allowlisted methods in their own right
# (:data:`WHITELISTED_DF_METHODS`) and none is in
# :data:`POTENTIALLY_DANGEROUS_DF_METHODS`, while ``size`` is a count
# (:data:`SAFE_DF_DATA_ATTRS` holds it as a DataFrame data attribute, and on a
# grouped object it is the group-count method).
#
# ``prod``, ``any``, ``all``, ``quantile``, ``sem`` and ``skew`` were added
# after the first review: pandas dispatches each of them as an aggregation and
# all were accepted before this rule existed, so leaving them off refused
# working expressions rather than closing anything.
# ``test_every_allowlisted_aggfunc_reduction_is_usable`` pins both halves of
# that claim -- each name validates, and each really aggregates.
#
# ``idxmax``, ``idxmin`` and ``ohlc`` were added for the same reason, from the
# 16 names a review found this rule had started refusing although pandas does
# dispatch each as an aggregation. The other 13 OF THOSE 16 are deliberately
# left off, because each resolves to a method that is NOT a reduction and
# takes arguments, so what a caller got would be shaped by whatever pandas'
# defaults for those arguments happen to be:
#
#   - ``cumsum``, ``cumprod``, ``rank``, ``ffill``, ``bfill``, ``head``,
#     ``tail`` are transforms -- they return a row per INPUT row, not per
#     group (verified against pandas 2.3.3: a 4-row, 2-group frame comes back
#     with 4 rows), so they do not aggregate at all;
#   - ``diff`` and ``shift`` are transforms too, differing only in what
#     ``pivot_table`` then does with the result;
#   - ``describe`` returns eight statistics per group; ``corr`` and ``cov``
#     return a per-group correlation/covariance (a MATRIX once there is more
#     than one value column), and on `DataFrameGroupBy` -- which is what
#     ``pivot_table`` dispatches on -- both take only defaulted arguments,
#     unlike the `SeriesGroupBy` spelling where ``other`` is required;
#   - ``value_counts`` raises inside pandas in the ``values=`` spelling
#     (``'Series' object has no attribute 'columns'``).
#
# That list is the complement WITHIN those 16 names, NOT the whole refused
# set. Sweeping every public `DataFrameGroupBy` attribute through
# ``pivot_table`` on pandas 2.3.3 turns up more names that dispatch and stay
# refused -- ``cummax``, ``cummin``, ``cumcount``, ``ngroup``, ``pct_change``,
# ``sample`` (nondeterministic) and the deprecated ``dtypes`` property, which
# takes no arguments at all and so is refused on the "not a reduction" half
# alone. None of them was in the 16, so none was in scope for this widening;
# anyone widening the list again should re-run that sweep rather than read
# the 13 above as exhaustive.
#
# ``ohlc`` is the one addition that is not a scalar reduction: it returns
# open/high/low/close per group. It qualifies because it takes NO arguments,
# so there is nothing for a caller to steer. Like ``size`` it is a
# GroupBy-only method and so is not in :data:`WHITELISTED_DF_METHODS` (there
# is no ``DataFrame.ohlc``); it is in no other list either, and in particular
# not in :data:`POTENTIALLY_DANGEROUS_DF_METHODS`.
_AGGFUNC_REDUCTIONS = {
    "all",
    "any",
    "count",
    "first",
    "idxmax",
    "idxmin",
    "last",
    "max",
    "mean",
    "median",
    "min",
    "nunique",
    "ohlc",
    "prod",
    "quantile",
    "sem",
    "size",
    "skew",
    "std",
    "sum",
    "var",
}

# Position of ``aggfunc`` in ``DataFrame.pivot_table(values, index, columns,
# aggfunc, ...)``, for the positional spelling of the same argument.
_PIVOT_TABLE_AGGFUNC_POS = 3


def _aggfunc_ok(node: ast.AST) -> bool:
    """Return True if *node* is an acceptable ``aggfunc`` of ``pivot_table``.

    ``DataFrame.pivot_table`` forwards ``aggfunc`` to ``GroupBy.agg``, and a
    *string* there is a method NAME that pandas resolves itself and calls with
    no arguments. The name is never checked against
    :data:`WHITELISTED_DF_METHODS`, so ``aggfunc='expanding'`` calls
    ``GroupBy.expanding()`` and ``aggfunc='rolling'`` likewise enters its
    method -- both members of :data:`POTENTIALLY_DANGEROUS_DF_METHODS`, i.e.
    removed from the allowlist on purpose. The same spelling also reaches
    dunder and private attributes (``'__reduce__'``, ``'_value_counts'``),
    which :meth:`CommandValidator.visit_Attribute` refuses when they are
    written as attributes. :func:`_arg_ok` cannot catch this: a string
    constant is data, which is exactly what that check asks for. This is the
    same name-dispatch defect that ``GroupBy.filter`` had; see
    :func:`_filter_arg_ok`.

    Since the argument's only legitimate string forms are the aggregations,
    the fix is an allowlist of reductions rather than a check on shape: a
    constant must name one of :data:`_AGGFUNC_REDUCTIONS`, and a list or tuple
    (``aggfunc=['sum', 'mean']``, which pandas resolves element-wise) must
    hold only those. Every other node is refused. For most of them that costs
    nothing, since a string whose value this check cannot see is exactly the
    hole being closed -- a data-derived one such as ``df['income'].name``
    included.

    It does over-reject one harmless shape: an expression that *builds* a list
    of literal reduction names, such as ``aggfunc=['sum'] + ['mean']``, worked
    before this rule and is refused now. Recognised and accepted, not
    overlooked -- evaluating such an expression is the one thing this
    validator must not do, and the refusal names the reductions it will take,
    so the literal spelling is a one-step rewrite. (The same already applied
    to ``filter``; see :func:`_filter_arg_ok`.)

    A callable ``aggfunc`` is unaffected by this function: a reference such as
    ``aggfunc=df.eval`` is already refused by :func:`_arg_ok`, which runs
    first and reports its own message, and a bare name such as ``aggfunc=len``
    by :meth:`CommandValidator.visit_Name`.

    The container form is exactly one level deep and must not be empty. A
    nested container is refused even where pandas would tolerate it
    (``aggfunc=[('sum',)]`` happens to work, since a tuple is hashable and
    pandas uses it as a column key before resolving the name inside), as is
    ``aggfunc=[]``, which pandas rejects itself with "No objects to
    concatenate". Neither is a way to reach an unallowlisted name -- every
    leaf would still have to be one of :data:`_AGGFUNC_REDUCTIONS` -- but
    accepting shapes this function does not describe is how the next gap gets
    missed, so the check is kept to the contract in the paragraph above.

    Args:
        node: The AST node of the ``aggfunc`` argument, by keyword or in
            position :data:`_PIVOT_TABLE_AGGFUNC_POS`.

    Returns:
        True if the node can only name an allowlisted reduction.
    """
    if isinstance(node, ast.Constant):
        return node.value in _AGGFUNC_REDUCTIONS
    if isinstance(node, (ast.Tuple, ast.List)):
        return len(node.elts) > 0 and all(
            isinstance(elt, ast.Constant) and elt.value in _AGGFUNC_REDUCTIONS
            for elt in node.elts
        )
    return False


# The values ``fill_method`` of ``pct_change`` may take: the fill methods pandas
# documents, and ``None`` (no filling). See :func:`_fill_method_ok`.
_PCT_CHANGE_FILL_METHODS = {None, "backfill", "bfill", "ffill", "pad"}

# Position of ``fill_method`` in ``pct_change(periods, fill_method, ...)``, the
# same on a DataFrame, a Series and a grouped object.
_PCT_CHANGE_FILL_METHOD_POS = 1


def _fill_method_ok(node: ast.AST) -> bool:
    """Return True if *node* is an acceptable ``fill_method`` of ``pct_change``.

    ``GroupBy.pct_change`` runs ``getattr(self, fill_method)(limit=limit)``, so
    a string there is a method NAME that pandas calls without reference to
    :data:`WHITELISTED_DF_METHODS` -- the same defect as in ``GroupBy.filter``
    (:func:`_filter_arg_ok`) and ``pivot_table`` (:func:`_aggfunc_ok`).

    Only a literal is accepted: a computed value, such as one read from the
    data, could be any string. The validator does not know the receiver's type,
    so the rule also covers ``DataFrame.pct_change``, which accepts no other
    values anyway.

    Args:
        node: The AST node of the ``fill_method`` argument, by keyword or in
            position :data:`_PCT_CHANGE_FILL_METHOD_POS`.

    Returns:
        True if the node is a literal in :data:`_PCT_CHANGE_FILL_METHODS`.
    """
    return isinstance(node, ast.Constant) and node.value in _PCT_CHANGE_FILL_METHODS


class CommandValidator(ast.NodeVisitor):
    """AST walker that enforces the security policy."""

    # Comparison operators we allow
    ALLOWED_CMPOP = (ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)

    # Arithmetic operators we allow (power ** intentionally omitted)
    ALLOWED_BINOP = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
    ALLOWED_UNARY = (ast.UAdd, ast.USub)

    # Node whitelist
    ALLOWED_NODES = (
        ast.Expression,
        ast.Attribute,
        ast.Name,
        ast.Load,
        ast.Call,
        ast.Subscript,
        ast.Constant,
        ast.Tuple,
        ast.List,
        ast.Slice,
        ast.keyword,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        *ALLOWED_BINOP,
        *ALLOWED_UNARY,
        *ALLOWED_CMPOP,
    )

    def __init__(self, df_name: str = "df"):
        self.df_name = df_name
        self.depth = 0
        self.chain = 0

    # Depth guard
    def generic_visit(self, node: ast.AST) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise UnsafeCommandError("AST nesting too deep")
        super().generic_visit(node)
        self.depth -= 1

    # Literal validation
    def visit_Constant(self, node: ast.Constant) -> None:
        _literal_ok(node)

    # Arithmetic
    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not isinstance(node.op, self.ALLOWED_BINOP):
            raise UnsafeCommandError("operator not allowed")
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, self.ALLOWED_UNARY):
            raise UnsafeCommandError("unary operator not allowed")
        self.generic_visit(node)

    # Comparisons
    def visit_Compare(self, node: ast.Compare) -> None:
        if not all(isinstance(op, self.ALLOWED_CMPOP) for op in node.ops):
            raise UnsafeCommandError("comparison operator not allowed")
        for comp in node.comparators:
            _literal_ok(comp)
        self.generic_visit(node)

    # Subscripts
    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not _literal_ok(node.slice):
            raise UnsafeCommandError("subscript must be literal")
        self.generic_visit(node)

    # Attribute access
    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Block dunder attributes to prevent access to __init__, __globals__, etc.
        if node.attr.startswith("__") and node.attr.endswith("__"):
            raise UnsafeCommandError(f"dunder attribute '{node.attr}' not allowed")
        # Block single underscore private attributes as well for defense in depth
        if node.attr.startswith("_") and node.attr not in WHITELISTED_DF_METHODS:
            raise UnsafeCommandError(f"private attribute '{node.attr}' not allowed")
        self.generic_visit(node)

    # Method calls
    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Attribute):
            raise UnsafeCommandError("only DataFrame method calls allowed")

        method = node.func.attr
        self.chain += 1
        if self.chain > MAX_CHAIN:
            raise UnsafeCommandError("method-chain too long")
        if method not in WHITELISTED_DF_METHODS:
            raise UnsafeCommandError(f"method '{method}' not permitted")

        # Blocked kwargs are rejected by name regardless of their value.
        # ``**mapping`` has no name here (``kw.arg`` is None) and so hides every
        # keyword it carries from this check and from the ``filter`` rule
        # below. A pandas Series is a mapping, so ``f(**df.iloc[0])`` would
        # otherwise pass `_arg_ok` as data while supplying keywords taken from
        # the data (GHSA-r38g-q48g-gcwr). No legitimate expression the agent
        # generates needs it.
        for kw in node.keywords:
            if kw.arg is None:
                raise UnsafeCommandError("'**' keyword unpacking not allowed")
            if kw.arg in BLOCKED_KW:
                raise UnsafeCommandError(f"kwarg '{kw.arg}' is blocked")

        # Walk the subtree first, so that the more specific policies (dunder
        # and private attributes, unexpected variables, numeric limits) report
        # their own error rather than the generic argument-shape one below.
        try:
            self.generic_visit(node)
        finally:
            self.chain -= 1

        # Argument shape: an argument must be data, never a callable
        # (GHSA-jccq-v27v-rhjv). See :func:`_arg_ok`.
        for kw in node.keywords:
            if not _arg_ok(kw.value):
                raise UnsafeCommandError(
                    f"kwarg '{kw.arg}' of '{method}' must be a literal "
                    "or safe df expression"
                )
        for arg in node.args:
            if not _arg_ok(arg):
                raise UnsafeCommandError(
                    f"argument of '{method}' must be a literal " "or safe df expression"
                )

        # ``filter`` names two different methods depending on the receiver, and
        # the grouped one takes a method *name* that pandas resolves itself
        # (GHSA-r38g-q48g-gcwr). Checked last, so that the rules above report
        # their own, more specific error first.
        if method == "filter":
            if any(kw.arg == "func" for kw in node.keywords):
                raise UnsafeCommandError(
                    "kwarg 'func' of 'filter' is blocked: it names a method "
                    "for pandas to call"
                )
            if node.args and not _filter_arg_ok(node.args[0]):
                raise UnsafeCommandError(
                    "first argument of 'filter' must be a sequence of labels, "
                    "a label attribute read from the data frame itself such "
                    "as df.columns, or 'any'/'all'; pass anything else as "
                    "items=..., which pandas never reads as a method name"
                )

        # ``pivot_table``'s ``aggfunc`` is a method *name* that pandas resolves
        # itself, bypassing the method allowlist. See :func:`_aggfunc_ok`.
        # Checked last, for the same reason as ``filter`` above.
        if method == "pivot_table":
            aggfuncs = [kw.value for kw in node.keywords if kw.arg == "aggfunc"]
            if len(node.args) > _PIVOT_TABLE_AGGFUNC_POS:
                aggfuncs.append(node.args[_PIVOT_TABLE_AGGFUNC_POS])
            if not all(_aggfunc_ok(a) for a in aggfuncs):
                raise UnsafeCommandError(
                    "aggfunc of 'pivot_table' must be one of the reductions "
                    + ", ".join(sorted(_AGGFUNC_REDUCTIONS))
                    + ", or a list of them"
                )

        # ``pct_change``'s ``fill_method`` is likewise a method *name* on a
        # grouped object. See :func:`_fill_method_ok`.
        if method == "pct_change":
            fills = [kw.value for kw in node.keywords if kw.arg == "fill_method"]
            if len(node.args) > _PCT_CHANGE_FILL_METHOD_POS:
                fills.append(node.args[_PCT_CHANGE_FILL_METHOD_POS])
            if not all(_fill_method_ok(f) for f in fills):
                raise UnsafeCommandError(
                    "fill_method of 'pct_change' must be None or one of "
                    + ", ".join(sorted(m for m in _PCT_CHANGE_FILL_METHODS if m))
                )

    # Names
    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self.df_name:
            raise UnsafeCommandError(f"unexpected variable '{node.id}'")

    # Top-level gate
    def visit(self, node: ast.AST) -> None:
        if not isinstance(node, self.ALLOWED_NODES):
            raise UnsafeCommandError(f"disallowed node {type(node).__name__}")
        super().visit(node)


def sanitize_command(expr: str, df_name: str = "df") -> str:
    """
    Validate *expr*; return it unchanged if it passes all rules,
    else raise UnsafeCommandError with the first violation encountered.
    """
    tree = ast.parse(expr, mode="eval")
    CommandValidator(df_name).visit(tree)
    return expr


# Curated ``__builtins__`` dict for ``eval()`` calls on LLM-generated pandas
# expressions (GHSA-q9p7-wqxg-mrhc). Without this, Python implicitly injects
# the full builtins into eval's globals -- so even with an empty ``locals={}``
# and ``full_eval=True``, an expression like
# ``__import__('os').system('...')`` would execute and yield RCE. Restricting
# builtins to this curated read-only set closes the direct primitive while
# leaving enough functionality for typical pandas expressions.
_SAFE_BUILTINS: Dict[str, Any] = {
    # Constants
    "True": True,
    "False": False,
    "None": None,
    # Safe builtins occasionally used in pandas-style expressions
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def safe_eval_globals(local_vars: Dict[str, Any]) -> Dict[str, Any]:
    """Return a globals dict for :func:`eval` with ``__builtins__`` restricted
    to a safe read-only set, so that bare names such as ``__import__``,
    ``eval``, ``exec`` and ``open`` do not resolve via Python's implicit
    builtin injection.

    This is defence in depth for expressions that have already passed
    :func:`sanitize_command`. It is not a sandbox on its own and does not make
    an unvalidated (``full_eval=True``) expression safe; see SECURITY.md.

    Args:
        local_vars: User-provided variables to expose to the eval'd
            expression (e.g. ``{"df": <DataFrame>}``).

    Returns:
        A new dict suitable as the ``globals`` argument of ``eval()``.
    """
    return {**local_vars, "__builtins__": _SAFE_BUILTINS}


def stringify(x: Any) -> str:
    # Convert x to DataFrame if it is not one already
    if isinstance(x, pd.Series):
        df = x.head(10).to_frame().copy()
    elif not isinstance(x, pd.DataFrame):
        return str(x)
    else:
        df = x.head(10).copy()

    # Truncate long text columns to 1000 characters
    for position in range(df.shape[1]):
        column = df.iloc[:, position]
        if column.dtype == object:
            df.isetitem(
                position,
                column.apply(
                    lambda item: (
                        (item[:1000] + "...")
                        if isinstance(item, str) and len(item) > 1000
                        else item
                    )
                ),
            )

    # Convert to string
    return df.to_string(index=False)  # type: ignore
