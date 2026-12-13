from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Union

from lark import Lark, Token, Transformer, v_args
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


Keypath = list[Union[str, int]]


@dataclass
class FieldPayload:
    kind: type[SxpbMesg | SxpbDict]
    fields: list[Any]


@dataclass
class AppendOperation:
    keypath: Keypath
    payload: FieldPayload | list[Any] | SxpbNest


@dataclass
class DeleteOperation:
    keypath: Keypath


@dataclass
class AssignmentOperation:
    keypath: Keypath
    source: str


@dataclass
class ArithmeticOperation:
    keypath: Keypath
    amount: int | float
    subtract: bool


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


def _resolve_edit_key(parent, step):
    if isinstance(step, int):
        if not isinstance(parent, (SxpbList, SxpbMany)):
            raise SxpbParseError("Expected an array, manyof, or nest for an index.")
        if step >= len(parent):
            raise SxpbParseError("Index out of range.")
        return step
    if isinstance(parent, SxpbNest):
        return _nest_index(parent, step)
    if not isinstance(parent, (SxpbMesg, SxpbDict)):
        raise SxpbParseError("Expected a message, dict, or nest for a name.")
    if step not in parent:
        raise SxpbParseError("Unknown edit target.")
    return step


def _edit_slot_value(parent, key):
    item = parent[key]
    if isinstance(parent, (SxpbNest, SxpbMany)) and isinstance(item, SxpbLone):
        return next(iter(item.values()))
    return item


def _resolve_edit_slot(parent, keypath):
    for step in keypath[:-1]:
        parent = _edit_slot_value(parent, _resolve_edit_key(parent, step))
    return parent, _resolve_edit_key(parent, keypath[-1])


def _nest_index(nest, key):
    matches = [
        i
        for i, item in enumerate(nest)
        if item == key or (isinstance(item, SxpbLone) and key in item)
    ]
    if len(matches) != 1:
        raise SxpbParseError("Expected exactly one matching nest entry.")
    return matches[0]


def _apply_arithmetic(parent, key, operation):
    target = _edit_slot_value(parent, key)
    if type(target) not in (int, float):
        raise SxpbParseError("Expected a number for arithmetic.")
    try:
        if operation.subtract:
            result = target - operation.amount
        else:
            result = target + operation.amount
        if type(result) is int:
            str(result)
    except (OverflowError, ValueError) as exc:
        raise SxpbParseError("Number out of range in arithmetic.") from exc
    if isinstance(result, float) and not math.isfinite(result):
        raise SxpbParseError("Arithmetic result must be finite.")
    parent[key] = result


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


def _append_items(target, items):
    if (
        type(target) is SxpbList
        and not target
        and items
        and isinstance(items[0], tuple)
    ):
        target = SxpbMany()
    normalized = _normalize_list(target, items)
    target.extend(normalized)
    return target


class SexpTransformer(Transformer):
    def __init__(self, source):
        super().__init__()
        self.source = source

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
        self._apply_message_fields(message, fields)
        return message

    def _apply_message_fields(self, message, fields):
        for field in fields:
            if isinstance(field, tuple):
                key, val = field
                if key in message:
                    raise SxpbParseError(
                        "Duplicate field name. Use explicit append syntax for list fields."
                    )
                message[key] = val
                continue

            self._apply_edit(message, field)

    def _apply_edit(self, root, edit):
        parent, key = _resolve_edit_slot(root, edit.keypath)
        if isinstance(edit, DeleteOperation):
            del parent[key]
            return
        if isinstance(parent, SxpbMany):
            parent = parent[key]
            key = next(iter(parent))
        if isinstance(edit, AppendOperation):
            target = _edit_slot_value(parent, key)
            result = self._apply_append(target, edit.payload)
            if result is not target:
                parent[key] = result
        elif isinstance(edit, ArithmeticOperation):
            _apply_arithmetic(parent, key, edit)
        elif isinstance(edit, AssignmentOperation):
            self._apply_assignment(parent, key, edit)

    def _apply_assignment(self, parent, key, operation):
        def parse_as(rule):
            return _parse(operation.source, rule)

        step = operation.keypath[-1]
        target = _edit_slot_value(parent, key)
        if isinstance(parent, SxpbNest):
            if isinstance(step, int):
                parent[key] = parse_as("nest_item")
            elif operation.source:
                parent[key] = SxpbLone({step: parse_as("discriminated_nest")})
            else:
                parent[key] = step
        elif isinstance(target, SxpbMesg):
            parent[key] = parse_as("message_body")
        elif isinstance(parent, SxpbList) or key == "":
            parent[key] = _normalize_item(
                parse_as("append_item"), _element_kind(target)
            )
        elif isinstance(target, SxpbDict):
            parent[key] = parse_as("discriminated_dict")
        elif isinstance(target, SxpbNest):
            parent[key] = parse_as("discriminated_nest")
        elif isinstance(target, (SxpbList, SxpbMany)):
            initial, *edits = parse_as("list_payload")
            result = _normalize_list(type(target)(), initial)
            parent[key] = self._apply_list_edits(result, edits)
        elif isinstance(target, SxpbLone):
            raise SxpbParseError("Cannot assign a loneof directly.")
        else:
            parent[key] = parse_as("scalar_body")

    def _apply_append(self, target, payload):
        if isinstance(payload, FieldPayload):
            if not isinstance(target, payload.kind):
                raise SxpbParseError("Field discriminator disagrees with target kind.")
            self._apply_message_fields(target, payload.fields)
            return target
        if isinstance(payload, SxpbNest):
            if not isinstance(target, SxpbNest):
                raise SxpbParseError("Expected a nest for a nest payload.")
            return self._apply_nest_entries(target, payload)
        initial, *edits = payload
        target = _append_items(target, initial)
        return self._apply_list_edits(target, edits)

    def _apply_list_edits(self, target, edits):
        for edit, items in zip(edits[::2], edits[1::2]):
            self._apply_edit(target, edit)
            if items:
                target = _append_items(target, items)
        return target

    def _apply_nest_entries(self, target, entries):
        for entry in entries:
            if isinstance(entry, (str, SxpbLone)):
                target.append(entry)
            else:
                self._apply_edit(target, entry)
        return target

    def APPEND_ATOM(self, atom):
        spelling = atom.value
        if spelling in ("+true", "+false") or NUMBER.match(spelling):
            return ScalarAtom(spelling, atom.line)
        if BARE_ATOM.match(spelling):
            return UnquotedString(spelling)
        return PlainString(spelling)

    def field_payload(self, items):
        if items and isinstance(items[0], Token) and items[0].type == "DICT_DISCRIM":
            return FieldPayload(SxpbDict, items[1:])
        return FieldPayload(SxpbMesg, items)

    def nest_payload(self, items):
        return SxpbNest(items[1:])

    def list_payload(self, items):
        return items[1:]

    def append_items(self, items):
        return items

    def append_field(self, items):
        _, keypath, payload = items
        return AppendOperation(keypath, payload)

    def delete_field(self, items):
        _, keypath = items
        return DeleteOperation(keypath)

    def assign_field(self, items):
        _, keypath, payload = items
        meta = payload.meta
        source = "" if meta.empty else self.source[meta.start_pos : meta.end_pos]
        return AssignmentOperation(keypath, source)

    def arithmetic_field(self, items):
        operator, keypath, operand = items
        return ArithmeticOperation(keypath, operand.value, subtract=operator == "-.")

    def EDIT_INDEX(self, token):
        try:
            return int(token)
        except ValueError as exc:
            raise SxpbParseError("Index out of range.") from exc

    def keypath(self, items):
        return items

    def any_field(self, items):
        key, value, *edits = items
        if edits:
            value = self._apply_list_edits(value, edits)
        return key, value

    def loneof_field(self, items):
        key, subkey, value = items
        return key, SxpbLone({subkey: value})

    def discriminated_dict(self, items):
        # items[0] is DICT_DISCRIM, items[1] is message_body
        return SxpbDict(items[1])

    def discriminated_manyof(self, items):
        _, (name, value), body, *edits = items
        target = SxpbMany([SxpbLone({name: value}), *body])
        return self._apply_list_edits(target, edits)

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
        _, target, *edits = items
        return self._apply_list_edits(target, edits)

    def discriminated_nest(self, items):
        # items: [NEST_DISCRIM, nest_body]
        return items[-1]

    def nest_body(self, items):
        return self._apply_nest_entries(SxpbNest(), items)

    nonempty_nest_body = nest_body
    implicit_subnest_body = nest_body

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

    def anonymous_discriminated_nest(self, items):
        return SxpbLone({"": items[-1]})

    def discriminated_string_nest_subfield(self, items):
        # items: [subnest_name, discriminated_string]
        # discriminated_string already returns string
        key = items[0]
        content = items[1]
        return SxpbLone({key: SxpbNest([content])})


sxpb_parser = Lark(
    GRAMMAR,
    start=[
        "start",
        "message_body",
        "scalar_body",
        "nest_item",
        "append_item",
        "discriminated_dict",
        "discriminated_nest",
        "list_payload",
    ],
    propagate_positions=True,
)


def _parse(text, rule):
    tree = sxpb_parser.parse(text, start=rule)
    try:
        return SexpTransformer(text).transform(tree)
    except VisitError as error:
        raise error.orig_exc from error


def loads(text: str, precise: bool = False) -> Json:
    try:
        data = _parse(text, "start")
    except LarkError as e:
        raise SxpbParseError(_format_lark_error(e, text)) from e
    if not precise:
        return to_plain_types(data)
    return data


def load(path: str, precise: bool = False) -> Json:
    with open(path, "r", encoding="utf-8") as f:
        return loads(f.read(), precise=precise)
