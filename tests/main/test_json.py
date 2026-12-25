import json

import pytest

from langroid.parsing.parse_json import (
    extract_top_level_json,
    parse_imperfect_json,
    top_level_json_field,
)


@pytest.mark.parametrize(
    "s, expected",
    [
        ("nothing to see here", []),
        (
            '{\n"key": \n"value \n with unescaped \nnewline"\n}',
            ['{"key": "value \\n with unescaped \\nnewline"}'],
        ),
        (
            '{\n"key": \n"value \\n with escaped \\nnewline"}',
            ['{"key": "value \\n with escaped \\nnewline"}'],
        ),
        (
            """
            Ok, thank you.
            {
                "request": "file_exists",
                "filename": "test.txt"
            }
            Hope you can tell me!
        """,
            ["""
            {
                "request": "file_exists",
                "filename": "test.txt"
            }
            """],
        ),
        (
            """
        [1, 2, 3]
        """,
            [],
        ),  # should not recognize array as json
        # The below case has lots of json headaches/failures:
        # trailing commans and forgotten quotes
        (
            """
            {
            key_no_quotes: "value",
            "key": value_no_quote,
            key1: value with spaces,
            key2: 24,
            key3: { "a": b, "c": d e, 
               "f": g h k,
               }, },
            """,
            ["""
                {
                "key_no_quotes": "value",
                "key": "value_no_quote",
                "key1": "value with spaces",
                "key2": 24,
                "key3": {"a": "b", "c": "d e", "f": "g h k"}
                }
                """],
        ),
    ],
)
def test_extract_top_level_json(s, expected):
    top_level_jsons = extract_top_level_json(s)
    top_level_jsons = [json.loads(s.replace("'", '"')) for s in top_level_jsons]
    expected = [json.loads(s.replace("'", '"')) for s in expected]
    assert len(top_level_jsons) == len(expected)
    assert top_level_jsons == expected


@pytest.mark.parametrize(
    "input_json,expected_output",
    [
        # TODO - this aspect of parse_imperfect_json is NOT used anywhere --
        # if we do want to use it, how do we rationalize this behavior?
        (
            '{"key": "value \n with unescaped \nnewline"}',
            {"key": "value \n with unescaped \nnewline"},
        ),
        (
            '{"key": "value \\n with escaped \\nnewline"}',
            {"key": "value \n with escaped \nnewline"},
        ),
        ('{"key": "value", "number": 42}', {"key": "value", "number": 42}),
        (
            r'{"url": "https:\/\/example.org\/path"}',
            {"url": "https://example.org/path"},
        ),
        (r'{"text": "\ud83d\ude00"}', {"text": "😀"}),
        (
            r'{"\ud83d\ude00": {"url": "https:\/\/example.org"}}',
            {"😀": {"url": "https://example.org"}},
        ),
        (
            r'["https:\/\/example.org", "\ud83d\ude00"]',
            ["https://example.org", "😀"],
        ),
        (
            r'{"path": "C:\\work\\file.txt", "literal": "\\ud83d\\ude00"}',
            {"path": r"C:\work\file.txt", "literal": r"\ud83d\ude00"},
        ),
        (
            '{"key": "value", "number": 42,}',
            {"key": "value", "number": 42},
        ),  # extra comma
        ('{"key": null}', {"key": None}),
        ('{"t": true, "f": false}', {"t": True, "f": False}),
        ("{'key': 'value'}", {"key": "value"}),
        ("{'key': (1, 2, 3)}", {"key": (1, 2, 3)}),
        ("{key: 'value'}", {"key": "value"}),
        ("{'key': value}", {"key": "value"}),
        ("{key: value}", {"key": "value"}),
        (
            '{"key": "you said "hello" yesterday"}',  # did not escape inner quotes
            {"key": 'you said "hello" yesterday'},
        ),
        ("[1, 2, 3]", [1, 2, 3]),
        (
            """
    {
        "string": "Hello, World!",
        "number": 42,
        "float": 3.14,
        "boolean": true,
        "null": null,
        "array": [1, 2, 3],
        "object": {"nested": "value"},
        "mixed_array": [1, "two", {"three": 3}]
    }
    """,
            {
                "string": "Hello, World!",
                "number": 42,
                "float": 3.14,
                "boolean": True,
                "null": None,
                "array": [1, 2, 3],
                "object": {"nested": "value"},
                "mixed_array": [1, "two", {"three": 3}],
            },
        ),
    ],
)
def test_parse_imperfect_json(input_json, expected_output):
    assert parse_imperfect_json(input_json) == expected_output


@pytest.mark.parametrize(
    "invalid_input",
    [
        "",
        "not a json string",
        "True",  # This is a valid Python literal, but not a dict or list
        "42",  # This is a valid Python literal, but not a dict or list
    ],
)
def test_invalid_json_raises_error(invalid_input):
    with pytest.raises(ValueError):
        parse_imperfect_json(invalid_input)


@pytest.mark.parametrize(
    "sloppy, expected",
    [
        # The shape langroid actually sees from weaker LLMs: a tool call with
        # unquoted values, followed by a nested object.
        (
            '{\n  request: foo,\n  args: bar baz,\n  opts: {"a": b, "c": d e}\n}',
            {"request": "foo", "args": "bar baz", "opts": {"a": "b", "c": "d e"}},
        ),
        (
            "{\n  request: run_query,\n  query: SELECT * FROM t,\n"
            '  filters: {"col": x, "op": eq}\n}',
            {
                "request": "run_query",
                "query": "SELECT * FROM t",
                "filters": {"col": "x", "op": "eq"},
            },
        ),
    ],
)
def test_repair_keeps_unquoted_value_fields(sloppy, expected):
    """Every key must survive repair, including after an unquoted value.

    json-repair 0.61.3 changed this: an unquoted value followed by another key
    and a nested object absorbs the next key/value pair into the value, so the
    field is silently dropped rather than parsed. That is a data-loss bug for
    us, since this is exactly the shape sloppy LLM tool calls take, and it is
    why `pyproject.toml` caps json-repair below 0.61.3. If this test starts
    failing after a dependency bump, the cap was lifted too far -- do not
    "fix" it by relaxing the assertion.
    """
    assert parse_imperfect_json(sloppy) == expected


@pytest.mark.parametrize(
    "s, field, expected",
    [
        # Scalar JSON should return "" (no crash)
        ("{1}", "recipient", ""),
        ('{"a": 1}', "a", 1),
        # Dict with field
        ('{"recipient": "Alice"}', "recipient", "Alice"),
        # List of dicts
        ('[{"recipient": "Bob"}]', "recipient", "Bob"),
        # Mixed text with dict
        ('Some text {"recipient": "Charlie"} more text', "recipient", "Charlie"),
        # Field not found
        ('{"other": "value"}', "recipient", ""),
    ],
)
def test_top_level_json_field(s, field, expected):
    assert top_level_json_field(s, field) == expected


def test_top_level_json_field_never_crashes():
    """Test that top_level_json_field never crashes with malformed inputs."""
    # Test cases that should not crash, just return ""
    malformed_inputs = [
        "",  # Empty string
        "not json at all",  # No JSON
        "{broken json",  # Incomplete JSON
        '{"key": undefined}',  # JavaScript-style undefined (gets repaired)
        "{\"malformed\": 'quotes'}",  # Wrong quotes
        "}{",  # Backwards braces
        "{{{",  # Nested unclosed
        '{"key": null, "key2": }',  # Trailing comma with no value
        '{"recipient": }',  # Field exists but no value
    ]

    for malformed in malformed_inputs:
        # Should never crash, just return empty string or found value
        result = top_level_json_field(malformed, "recipient")
        assert isinstance(result, (str, int, float, bool, type(None)))


DOUBLED_BRACE_ARGS = '{{"query": "weather in Paris"}}'
"""Tool args an LLM emits when the prompt was written as a Python format string.

As a Python literal this is a *set* containing a dict, so `ast.literal_eval`
raises `TypeError: unhashable type: 'dict'` -- not ValueError/SyntaxError.
"""


def test_parse_imperfect_json_doubled_brace():
    """A doubled brace must fall through to repair_json, not raise TypeError.

    See langroid issue #1311: the TypeError from `ast.literal_eval` escaped
    `parse_imperfect_json` entirely, skipping the repair_json and YAML
    fallbacks, so callers never saw the documented ValueError either.
    """
    assert parse_imperfect_json(DOUBLED_BRACE_ARGS) == {"query": "weather in Paris"}


def test_parse_function_args_doubled_brace():
    """`OpenAIGPT._parse_function_args` must parse doubled-brace tool args.

    It catches only (SyntaxError, ValueError), so a TypeError raised deeper
    down propagated out to the caller instead of being handled here.
    """
    from langroid.language_models.openai_gpt import OpenAIGPT

    content, args_dict = OpenAIGPT._parse_function_args(DOUBLED_BRACE_ARGS)
    assert content == ""
    assert args_dict == {"query": "weather in Paris"}


def test_tool_call_from_dict_doubled_brace():
    """The `tool_calls` path matters more than the legacy `function_call` one.

    `OpenAIToolCall.from_dict` reaches `parse_imperfect_json` through
    `LLMFunctionCall.from_dict`, and its caller in `openai_gpt.py` also catches
    only (ValueError, SyntaxError) -- so before this fix one doubled-brace tool
    call killed the parse of the WHOLE response, not just its own arguments.
    """
    from langroid.language_models.base import OpenAIToolCall

    tool_call = OpenAIToolCall.from_dict(
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "search", "arguments": DOUBLED_BRACE_ARGS},
        }
    )
    assert tool_call.function is not None
    assert tool_call.function.arguments == {"query": "weather in Paris"}
