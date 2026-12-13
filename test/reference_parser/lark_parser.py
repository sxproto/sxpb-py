import json
import math
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Union

from lark import Lark, Transformer, v_args
from lark.exceptions import LarkError, VisitError

from sxpb.exceptions import SxpbParseError
from sxpb.jsonutil import to_plain_types
from sxpb.types import SxpbDict, SxpbList, SxpbLone, SxpbMany, SxpbMesg, SxpbNest

GRAMMAR = (Path(__file__).parent / "grammar.lark").read_text()
NUM_INT = re.compile(r"^[+-]?\d+$", re.ASCII)
NUMBER = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$", re.ASCII)
BARE_ATOM = re.compile(
    r"^(?:--[^ \t\n\v\f\r;\"()]*|\.\.[^ \t\n\v\f\r;\"()]*|-|\.|"
    r"[-.]?[^-+.0123456789 \t\n\v\f\r;\"()][^ \t\n\v\f\r;\"()]*)$"
)

Json = Union[dict[str, Any], list[Any], str, int, float, bool, None]

_TOKEN_TRANSLATIONS = {
    "BARE": "an unquoted word (e.g., key_name)",
    "BOOLEAN": "a boolean (+true or +false)",
    "EMPTY_STRING": "an empty quoted string",
    "ESCAPED_STRING": 'a quoted string (e.g., "hello world")',
    "LPAR": "an opening parenthesis `(`",
    "MULTILINE_STRING": 'a multiline string (e.g., """...""")',
    "NONEMPTY_ESCAPED_STRING": 'a quoted string (e.g., "hello world")',
    "PLAIN": "an unquoted string",
    "RPAR": "a closing parenthesis `)`",
    "SIGNED_NUMBER": "a number (e.g., 123, -4.5, +1e6)",
}


def _format_lark_error(error: Any, text: str) -> str:
    expected_tokens = getattr(error, "expected", getattr(error, "allowed", None))
    if hasattr(error, "char"):
        token = getattr(error, "token", None)
        found = (
            f"'{token.value}'"
            if token
            else f"character '{getattr(error, 'char', '?')}'"
        )
        message = f"Found an unexpected {found}."
    else:
        message = "Unexpected end of input."

    get_context = getattr(error, "get_context", None)
    context = get_context(text) if callable(get_context) else ""
    if context:
        message += f"\n\n{context}"

    if expected_tokens:
        message += "\n\nExpected one of the following:\n"
        for token_name in sorted(expected_tokens):
            description = _TOKEN_TRANSLATIONS.get(token_name, token_name)
            message += f"  - {description}\n"
    return message


_SIMPLE_ESCAPE_VALUES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


def _decode_quoted_content(content: str) -> str:
    try:
        return _decode_segments(content)
    except ValueError as exc:
        raise SxpbParseError(str(exc)) from exc


def _decode_segments(content: str) -> str:
    result: list[str] = []
    i = 0
    while i < len(content):
        char = content[i]
        if char == "\r":
            i += 1
            continue
        if char != "\\":
            result.append(char)
            i += 1
            continue
        if i + 1 >= len(content):
            raise ValueError("Unterminated escape sequence in quoted string")

        escaped = content[i + 1]
        if escaped == "\n":
            i += 2
            continue
        if escaped == "\r" and i + 2 < len(content) and content[i + 2] == "\n":
            i += 3
            continue
        if escaped in _SIMPLE_ESCAPE_VALUES:
            result.append(_SIMPLE_ESCAPE_VALUES[escaped])
            i += 2
            continue
        if escaped == "u" and i + 6 <= len(content):
            end = i + 6
            first_codepoint = int(content[i + 2 : end], 16)
            if (
                0xD800 <= first_codepoint <= 0xDBFF
                and content.startswith("\\u", end)
                and end + 6 <= len(content)
            ):
                end += 6
            decoded = json.loads(f'"{content[i:end]}"')
            decoded.encode("utf-8")
            result.append(decoded)
            i = end
            continue
        raise ValueError(f"Unknown escape sequence: \\{escaped}")
    return "".join(result)


class UnquotedString(str):
    pass


class PlainString(UnquotedString):
    """A reserved-prefix atom accepted only after string context exists."""


@dataclass
class AppendOperation:
    path: list[str]
    items: list[Any]


@dataclass
class ScalarAtom:
    """Defer conversion until the list kind is known."""

    spelling: str
    line: int

    @cached_property
    def value(self):
        if self.spelling in ("+true", "+false"):
            return self.spelling == "+true"
        if NUM_INT.match(self.spelling):
            try:
                return int(self.spelling)
            except ValueError as exc:
                raise SxpbParseError("Number out of range.") from exc
        value = float(self.spelling)
        if not math.isfinite(value):
            raise SxpbParseError(f"Line {self.line}: Number must be finite.")
        return value


def _normalize_item(item, kind):
    if kind == "string" and isinstance(item, ScalarAtom):
        return item.spelling
    incoming = _element_kind(item)
    if kind == "bool" and incoming == "number":
        if (
            isinstance(item.value, int)
            and not item.spelling.startswith("-")
            and item.value in (0, 1)
        ):
            return bool(item.value)
        raise SxpbParseError(f"Line {item.line}: Expected a boolean.")
    if incoming != kind:
        raise SxpbParseError("Incompatible list element.")
    if isinstance(item, ScalarAtom):
        return item.value
    return str(item) if isinstance(item, UnquotedString) else item


def _normalize_array(items, *, kind):
    return SxpbList([_normalize_item(item, kind) for item in items])


def _normalize_manyof_body(items, *, kind=None):
    result = SxpbMany()
    for item in items:
        if isinstance(item, tuple):
            name, value = item
        else:
            name, value = "", _normalize_item(item, kind)
        result.append(SxpbLone({name: value}))
    return result


def _element_kind(item):
    if isinstance(item, ScalarAtom):
        item = item.value
    if isinstance(item, (SxpbMesg, SxpbDict)):
        return "message"
    if isinstance(item, str):
        return "string"
    if isinstance(item, bool):
        return "bool"
    if isinstance(item, (int, float)):
        return "number"
    raise SxpbParseError("Unsupported list item.")


def _apply_append(message, operation):
    target = message
    for key in operation.path:
        if not isinstance(target, (SxpbMesg, SxpbDict)):
            raise SxpbParseError(
                "Expected message or dict in append operation keypath."
            )
        if key not in target:
            raise SxpbParseError("Unknown append target.")
        target = target[key]

    appended = _normalize_list(target, operation.items)
    target.extend(appended)


def _normalize_list(target, items):
    if not isinstance(target, SxpbMany) and type(target) is not SxpbList:
        raise SxpbParseError("Expected append target to be an array or manyof.")

    manyof = isinstance(target, SxpbMany)
    if manyof:
        seed = next((entry[""] for entry in reversed(target) if "" in entry), None)
    else:
        seed = target[0] if target else None
    if seed is None:
        seed = next((item for item in items if not isinstance(item, tuple)), None)
        if isinstance(seed, PlainString):
            raise SxpbParseError("A bare word cannot begin with a reserved prefix.")
    kind = _element_kind(seed) if seed is not None else None
    if manyof:
        return _normalize_manyof_body(items, kind=kind)
    return _normalize_array(items, kind=kind)


class SexpTransformer(Transformer):
    def BARE(self, s):
        return UnquotedString(s.value)

    def PLAIN(self, s):
        return PlainString(s.value)

    def SUBNEST_PLAIN_NAME(self, s):
        return str(s)

    def SIGNED_NUMBER(self, token):
        return ScalarAtom(token.value, token.line)

    BOOLEAN = SIGNED_NUMBER

    def NONEMPTY_ESCAPED_STRING(self, s):
        return _decode_quoted_content(s.value[1:-1])

    def EMPTY_STRING(self, _):
        return ""

    def ESCAPED_STRING(self, s):
        return _decode_quoted_content(s.value[1:-1])

    def MULTILINE_STRING(self, s):
        return _decode_quoted_content(s.value[3:-3])

    @v_args(inline=True)
    def field_name(self, name):
        if not name:
            raise SxpbParseError("Empty name.")
        return str(name)

    subnest_name = field_name

    def string_body(self, atoms):
        string_parts = []
        for i, v in enumerate(atoms):
            string_parts.append(v)
            if i + 1 < len(atoms):
                is_unquoted = isinstance(v, UnquotedString)
                next_v = atoms[i + 1]
                next_is_unquoted = isinstance(next_v, UnquotedString)
                if is_unquoted and next_is_unquoted:
                    string_parts.append(" ")
        return "".join(string_parts)

    def scalar_body(self, items):
        val = items[0]
        if isinstance(val, ScalarAtom):
            return val.value
        if isinstance(val, UnquotedString):
            return str(val)
        return val

    def message_body(self, fields):
        message = SxpbMesg()
        for field in fields:
            if isinstance(field, AppendOperation):
                _apply_append(message, field)
                continue
            key, val = field
            if key in message:
                raise SxpbParseError(
                    "Duplicate field name. Use explicit append syntax for list fields."
                )
            message[key] = val
        return message

    def APPEND_ATOM(self, atom):
        spelling = atom.value
        if spelling in ("+true", "+false") or NUMBER.match(spelling):
            return ScalarAtom(spelling, atom.line)
        if BARE_ATOM.match(spelling):
            return UnquotedString(spelling)
        return PlainString(spelling)

    def list_payload(self, items):
        return items[1:]

    def append_field(self, items):
        path, payload = items
        return AppendOperation(path, payload)

    def edit_path(self, items):
        return items

    def any_field(self, items):
        key, value = items
        return key, value

    def loneof_field(self, items):
        key, subkey, value = items
        return key, SxpbLone({subkey: value})

    def discriminated_dict(self, items):
        # items[0] is DICT_DISCRIM, items[1] is message_body
        return SxpbDict(items[1])

    def discriminated_manyof(self, items):
        _, (name, value), body = items
        return SxpbMany([SxpbLone({name: value}), *body])

    def list_body(self, items):
        return _normalize_list(SxpbList(), items)

    def manyof_body(self, items):
        return _normalize_list(SxpbMany(), items)

    def anonymous_message(self, items):
        return self.message_body(items[1:])

    def discriminated_string(self, items):
        # items[0] is STRING_DISCRIM (marker)
        # items[1:] is content
        return self.string_body(items[1:])

    def anonymous_discriminated_string(self, items):
        return self.string_body(items[1:])

    def discriminated_list(self, items):
        return items[1]

    def discriminated_nest(self, items):
        # items: [NEST_DISCRIM, nest_body]
        return items[-1]

    def nest_body(self, items):
        return SxpbNest(items)

    def nonempty_nest_body(self, items):
        return SxpbNest(items)

    @v_args(inline=True)
    def nest_leaf(self, leaf: str) -> str:
        if isinstance(leaf, UnquotedString):
            return str(leaf)
        return leaf

    def nest_subfield(self, items):
        # items: [subnest_name, optional NEST_DISCRIM, subnest_body]
        key = items[0]
        body = items[-1]
        return SxpbLone({key: body})

    def implicit_subnest_body(self, items):
        return SxpbNest(items)

    def anonymous_discriminated_nest(self, items):
        return SxpbLone({"": items[-1]})

    def discriminated_string_nest_subfield(self, items):
        # items: [subnest_name, discriminated_string]
        # discriminated_string already returns string
        key = items[0]
        content = items[1]
        return SxpbLone({key: SxpbNest([content])})


sxpb_parser = Lark(GRAMMAR, start="start")


def loads(text: str, precise: bool = False) -> Json:
    try:
        tree = sxpb_parser.parse(text)
        data = SexpTransformer().transform(tree)
    except VisitError as error:
        raise error.orig_exc from error
    except LarkError as e:
        raise SxpbParseError(_format_lark_error(e, text)) from e
    if not precise:
        return to_plain_types(data)
    return data


def load(path: str, precise: bool = False) -> Json:
    with open(path, "r", encoding="utf-8") as f:
        return loads(f.read(), precise=precise)
