"""Hand-rolled recursive descent parser for SxPB.

Mirrors test/reference_parser/grammar.lark rule-for-rule.
Produces SxPB types directly (SxpbDict, SxpbList, SxpbLone, SxpbMany, SxpbNest)
without an intermediate parse tree or transformer.

~100x faster than the Lark Earley parser.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Union

from .exceptions import SxpbParseError
from .jsonutil import to_plain_types
from .types import SxpbDict, SxpbList, SxpbLone, SxpbMany, SxpbMesg, SxpbNest

Json = Union[dict[str, Any], list[Any], str, int, float, bool, None]

# ── tokenizer ────────────────────────────────────────────────────────────────

# Character classification
_WS = frozenset(" \t\n\r\f\v")
_ATOM_END = _WS | frozenset('();"')


class _Token:
    """Lightweight token — just a (type, value, line) triple."""

    __slots__ = ("kind", "value", "line")

    def __init__(self, kind: str, value: Any, line: int) -> None:
        self.kind = kind
        self.value = value
        self.line = line

    def __repr__(self) -> str:
        return f"Token({self.kind!r}, {self.value!r}, L{self.line})"


# Token kinds matching grammar terminal names
LPAREN = "LPAREN"
RPAREN = "RPAREN"
DICT_DISCRIM = "DICT_DISCRIM"  # ()
LIST_DISCRIM = "LIST_DISCRIM"  # (())
NEST_DISCRIM = "NEST_DISCRIM"  # ("")
STRING_DISCRIM = "STRING_DISCRIM"  # ""
BARE = "BARE"  # unquoted word (starts with non-digit/special)
PLAIN = "PLAIN"  # any non-whitespace, non-paren chars
QUOTED_STRING = "QUOTED_STRING"  # "..." (JSON-escaped)
MULTILINE_STRING = "MULTILINE_STRING"  # """..."""
NUMBER = "SIGNED_NUMBER"  # Raw numeric spelling; converted only in scalar contexts.
BOOLEAN = "BOOLEAN"  # Raw +true or +false spelling; converted only as a scalar.
END = "END"  # end of input


_TOKEN_NAMES = {
    LPAREN: "'('",
    RPAREN: "')'",
    LIST_DISCRIM: "array or manyof marker (())",
    NEST_DISCRIM: 'nest marker ("")',
    DICT_DISCRIM: "dict marker ()",
    NUMBER: "number",
    END: "end of input",
}


def _describe(token: _Token) -> str:
    return _TOKEN_NAMES.get(token.kind, repr(token.value))


# Pre-compiled patterns for the tokenizer
_RE_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$", re.ASCII)
_RE_LIST_DISCRIM = re.compile(r"\(\s*\(\s*\)\s*\)", re.ASCII)
_RE_NEST_DISCRIM = re.compile(r'\(\s*""\s*\)', re.ASCII)
_RE_DICT_DISCRIM = re.compile(r"\(\s*\)", re.ASCII)
# Keep this prefix logic in parity with Fildesh's has_sxpb_bare_prefix().
_RE_BARE = re.compile(
    r"^(--[^ \t\n\v\f\r;\"()]*|\.\.[^ \t\n\v\f\r;\"()]*|-|\.|"
    r"[-.]?[^-+.0123456789 \t\n\v\f\r;\"()][^ \t\n\v\f\r;\"()]*)$"
)


def _has_sxpb_special_prefix(s: str) -> bool:
    """Match Fildesh's has_sxpb_special_prefix() exactly."""
    if not s:
        return False
    if s[0] == "+":
        return True
    if s[0] in "-.":
        if len(s) == 1 or s[0] == s[1]:
            return False
        return s[1] in "+-."
    return False


def _number(token: _Token) -> int | float:
    try:
        if re.fullmatch(r"[+-]?[0-9]+", token.value):
            return int(token.value)
        value = float(token.value)
    except ValueError:
        raise _SxpbSyntaxError("Number out of range.", token.line) from None
    if not math.isfinite(value):
        raise _SxpbSyntaxError("Number must be finite.", token.line)
    return value


def _boolean_from_spelling(spelling: str) -> bool:
    return spelling == "+true"


class _SxpbSyntaxError(SxpbParseError):
    """Parse error with line number context."""

    def __init__(self, msg: str, line: int, near: str = "") -> None:
        self.line = line
        self.near = near
        super().__init__(msg)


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
    """Decode quoted content with the same rules as the grammar parser."""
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
            if any(0xD800 <= ord(c) <= 0xDFFF for c in decoded):
                raise ValueError("Unpaired Unicode surrogate")
            result.append(decoded)
            i = end
            continue
        raise ValueError(f"Unknown escape sequence: \\{escaped}")
    return "".join(result)


def _tokenize(text: str):
    """Yield tokens from SxPB source text.

    Tokenizer processes characters directly.  Discriminators like ``()``,
    ``(())``, ``(\"\")``, and ``\"\"`` are recognized as single tokens by
    peeking ahead, which mirrors the priority behaviour of the Lark regex
    terminals.
    """
    pos = 0
    n = len(text)
    line = 1

    while pos < n:
        ch = text[pos]

        # Whitespace
        if ch in _WS:
            if ch == "\n":
                line += 1
            pos += 1
            continue

        # Comment
        if ch == ";":
            while pos < n and text[pos] != "\n":
                pos += 1
            continue

        # Discriminators tolerate whitespace internally, but not comments.
        if ch == "(":
            for kind, pattern in (
                (LIST_DISCRIM, _RE_LIST_DISCRIM),
                (NEST_DISCRIM, _RE_NEST_DISCRIM),
                (DICT_DISCRIM, _RE_DICT_DISCRIM),
            ):
                match = pattern.match(text, pos)
                if match is not None:
                    lexeme = match.group()
                    yield _Token(kind, None, line)
                    line += lexeme.count("\n")
                    pos = match.end()
                    break
            else:
                match = None
            if match is not None:
                continue

        # STRING_DISCRIM: ""
        if (
            ch == '"'
            and pos + 1 < n
            and text[pos + 1] == '"'
            and (pos + 2 >= n or text[pos + 2] != '"')
        ):
            yield _Token(STRING_DISCRIM, None, line)
            pos += 2
            continue

        # Structural parens
        if ch == "(":
            yield _Token(LPAREN, None, line)
            pos += 1
            continue
        if ch == ")":
            yield _Token(RPAREN, None, line)
            pos += 1
            continue

        # Multiline string: """..."""
        if ch == '"' and pos + 2 < n and text[pos : pos + 3] == '"""':
            pos += 3  # skip opening """
            start = pos
            while pos + 2 < n and text[pos : pos + 3] != '"""':
                if text[pos] == "\n":
                    line += 1
                pos += 1
            if pos + 2 >= n:
                raise _SxpbSyntaxError(
                    "Unterminated multiline string", line, text[start : start + 20]
                )
            raw = text[start:pos]
            pos += 3  # skip closing """
            try:
                value = _decode_quoted_content(raw)
            except ValueError as e:
                raise _SxpbSyntaxError(str(e), line, raw[:20]) from e
            yield _Token(MULTILINE_STRING, value, line)
            continue

        # Quoted string: "..." (JSON-style escaping)
        if ch == '"':
            pos += 1  # skip opening quote
            start = pos
            while pos < n and text[pos] != '"':
                if text[pos] == "\\" and pos + 1 < n:
                    if text[pos + 1] == "\n":
                        line += 1
                    pos += 2  # skip escape sequence
                else:
                    if text[pos] == "\n":
                        line += 1
                    pos += 1
            if pos >= n:
                raise _SxpbSyntaxError(
                    "Unterminated quoted string", line, text[start - 1 : start + 20]
                )
            raw = text[start:pos]
            pos += 1  # skip closing quote
            try:
                value = _decode_quoted_content(raw)
            except ValueError as e:
                raise _SxpbSyntaxError(str(e), line, raw[:20]) from e
            yield _Token(QUOTED_STRING, value, line)
            continue

        # Boolean: +true or +false. Require an atom boundary so malformed
        # values such as +trueish are not tokenized as a boolean plus a word.
        if ch == "+":
            if text.startswith("+true", pos) and (
                pos + 5 == n or text[pos + 5] in _ATOM_END
            ):
                yield _Token(BOOLEAN, "+true", line)
                pos += 5
                continue
            if text.startswith("+false", pos) and (
                pos + 6 == n or text[pos + 6] in _ATOM_END
            ):
                yield _Token(BOOLEAN, "+false", line)
                pos += 6
                continue

        # Number or signed atom: [+-]?digits...
        if (
            ch in "+-"
            or ch.isdigit()
            or (ch == "." and pos + 1 < n and text[pos + 1].isdigit())
        ):
            end = pos
            # Greedy match of number-like characters
            while end < n and text[end] not in _ATOM_END:
                end += 1
            token = text[pos:end]
            if _RE_NUMBER.match(token):
                yield _Token(NUMBER, token, line)
            elif _RE_BARE.match(token):
                yield _Token(BARE, token, line)
            else:
                yield _Token(PLAIN, token, line)
            pos = end
            continue

        # Bare word
        end = pos
        while end < n and text[end] not in _ATOM_END:
            end += 1
        token = text[pos:end]
        kind = BARE if _RE_BARE.match(token) else PLAIN
        yield _Token(kind, token, line)
        pos = end

    yield _Token(END, None, line)


# ── parser ───────────────────────────────────────────────────────────────────
#
# Each function mirrors a rule from test/reference_parser/grammar.lark.
# Tokens are consumed from a shared _ParserState.


class _ParserState:
    """Mutable parse state: token stream + position."""

    __slots__ = ("tokens", "pos")

    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> _Token:
        return self.tokens[self.pos]

    def next(self) -> _Token:
        t = self.tokens[self.pos]
        self.pos += 1
        return t

    def peek_ahead(self, offset: int = 1) -> _Token:
        """Peek at token at pos+offset without advancing."""
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]  # END token
        return self.tokens[idx]

    def expect(self, kind: str) -> _Token:
        t = self.next()
        if t.kind != kind:
            if t.kind == END and kind == RPAREN:
                msg = (
                    "Unexpected end of input.\n\n"
                    "Expected one of the following:\n"
                    "  - a closing parenthesis `)`\n"
                )
            else:
                msg = f"Expected {_TOKEN_NAMES.get(kind, kind)}, found {_describe(t)}."
            raise _SxpbSyntaxError(msg, t.line)
        return t

    def at_end(self) -> bool:
        return self.peek().kind == END


# ── toplevel dispatch ────────────────────────────────────────────────────────


def _parse_start(st: _ParserState) -> Any:
    t = st.peek()
    if t.kind == LIST_DISCRIM:
        return _parse_discriminated_list(st)
    elif t.kind == DICT_DISCRIM:
        return _parse_discriminated_dict(st)
    elif t.kind == NEST_DISCRIM:
        return _parse_discriminated_nest(st)
    return _parse_message_body(st)


# ── discriminators ───────────────────────────────────────────────────────────


def _starts_named_item(st: _ParserState) -> bool:
    return st.peek().kind == LPAREN and st.peek_ahead().kind not in (
        DICT_DISCRIM,
        STRING_DISCRIM,
    )


def _parse_discriminated_list(st: _ParserState) -> SxpbList | SxpbMany:
    st.expect(LIST_DISCRIM)
    return _parse_list_items(st, SxpbList())


def _parse_list_items(
    st: _ParserState, target: SxpbList | SxpbMany, *, infer_kind: bool = True
) -> SxpbList | SxpbMany:
    """Only anonymous items establish the element kind, including on append."""
    seed = None
    while st.peek().kind not in (RPAREN, END):
        if _try_parse_edit(st, target):
            seed = None
            infer_kind = True
            continue
        if _starts_named_item(st):
            if not isinstance(target, SxpbMany):
                if target or not infer_kind:
                    raise _SxpbSyntaxError(
                        "An array cannot hold named fields.", st.peek().line
                    )
                target = SxpbMany()
            st.next()
            name, value = _parse_any_field_content(st)
            st.expect(RPAREN)
            target.append(SxpbLone({name: value}))
        else:
            manyof = isinstance(target, SxpbMany)
            if seed is None and target:
                seed = (
                    next((item[""] for item in reversed(target) if "" in item), None)
                    if manyof
                    else target[0]
                )
            item = _parse_anonymous_item(st, seed)
            if seed is None:
                seed = item
            target.append(SxpbLone({"": item}) if manyof else item)
    return target


def _parse_anonymous_item(st: _ParserState, seed: Any) -> Any:
    """Parse one array item using the existing element kind, if any."""
    t = st.next()
    if t.kind == DICT_DISCRIM:
        item = SxpbMesg()
    elif t.kind == LPAREN:
        if st.peek_ahead().kind == RPAREN:
            raise _SxpbSyntaxError("Expected an anonymous item body.", t.line)
        if st.peek().kind == STRING_DISCRIM:
            item = _parse_discriminated_string(st)
        else:
            st.expect(DICT_DISCRIM)
            item = _parse_message_body(st)
        st.expect(RPAREN)
    elif t.kind == STRING_DISCRIM:
        item = ""
    elif t.kind in (QUOTED_STRING, MULTILINE_STRING, BARE):
        item = t.value
    elif isinstance(seed, str) and t.kind in (PLAIN, NUMBER, BOOLEAN):
        return t.value
    elif t.kind == NUMBER:
        item = _number(t)
    elif t.kind == BOOLEAN:
        item = _boolean_from_spelling(t.value)
    elif t.kind == PLAIN:
        raise _SxpbSyntaxError(
            f"A bare word cannot begin with a reserved prefix (got {t.value!r}).",
            t.line,
        )
    else:
        raise _SxpbSyntaxError("Expected a list element.", t.line)

    if seed is None or type(item) is type(seed):
        return item
    if type(seed) in (int, float) and type(item) in (int, float):
        return item
    if isinstance(seed, bool) and type(item) is int:
        if not t.value.startswith("-") and item in (0, 1):
            return bool(item)
        raise _SxpbSyntaxError("Expected a bool, not an int.", t.line)
    raise _SxpbSyntaxError("Incompatible list element.", t.line)


# ── discriminated_dict ───────────────────────────────────────────────────────

# discriminated_dict: DICT_DISCRIM message_body


def _parse_discriminated_dict(st: _ParserState) -> SxpbDict:
    st.expect(DICT_DISCRIM)
    return SxpbDict(_parse_message_body(st))


# ── discriminated_nest ───────────────────────────────────────────────────────

# discriminated_nest: NEST_DISCRIM nest_body


def _parse_discriminated_nest(st: _ParserState) -> SxpbNest:
    st.expect(NEST_DISCRIM)
    return _parse_nest_body(st)


# ── discriminated_string ─────────────────────────────────────────────────────

# discriminated_string: STRING_DISCRIM (ESCAPED_STRING | MULTILINE_STRING | PLAIN)*


def _parse_discriminated_string(st: _ParserState) -> str:
    st.expect(STRING_DISCRIM)
    return _parse_string_body(st, discriminated=True)


def _parse_string_body(st: _ParserState, discriminated: bool = False) -> str:
    """string_body: ( ESCAPED_STRING | MULTILINE_STRING | BARE )*
                 ( ESCAPED_STRING | MULTILINE_STRING | PLAIN )*

    In discriminated mode (after STRING_DISCRIM has been consumed),
    all tokens act like PLAIN and get spaces between them.
    """
    parts: list[str] = []
    prev_was_unquoted = False

    while not st.at_end():
        t = st.peek()
        if t.kind in (QUOTED_STRING, MULTILINE_STRING):
            parts.append(t.value)
            st.next()
            prev_was_unquoted = False
        elif t.kind in (BARE, PLAIN):
            if t.kind == PLAIN and not parts and not discriminated:
                break
            if prev_was_unquoted:
                parts.append(" ")
            parts.append(t.value)
            st.next()
            prev_was_unquoted = True
        elif t.kind == STRING_DISCRIM:
            st.next()
            prev_was_unquoted = False
        elif t.kind in (NUMBER, BOOLEAN):
            if prev_was_unquoted:
                parts.append(" ")
            parts.append(t.value)
            st.next()
            prev_was_unquoted = True
        else:
            break

    return "".join(parts)


# ── message_body ─────────────────────────────────────────────────────────────


def _parse_message_body(st: _ParserState) -> SxpbMesg:
    msg = SxpbMesg()
    _parse_message_fields(st, msg)
    return msg


def _parse_message_fields(st: _ParserState, msg: SxpbDict | SxpbMesg) -> None:
    while st.peek().kind not in (RPAREN, END):
        if st.peek().kind == DICT_DISCRIM:
            raise _SxpbSyntaxError(
                "Unexpected empty message '()' where a field was expected.",
                st.peek().line,
            )
        if _try_parse_edit(st, msg):
            continue
        opening = st.expect(LPAREN)
        key, value = _parse_any_field_content(st)
        if key in msg:
            raise _SxpbSyntaxError(f"Duplicate field name {key!r}.", opening.line)
        msg[key] = value
        st.expect(RPAREN)


def _try_parse_edit(
    st: _ParserState, root: SxpbDict | SxpbMesg | SxpbList | SxpbMany
) -> bool:
    if st.peek().kind != LPAREN or st.peek_ahead().kind != LPAREN:
        return False
    op = st.peek_ahead(2)
    if op.kind != PLAIN or op.value not in ("+.", "-.", "+-"):
        return False
    st.next()
    _parse_edit_field(st, root)
    st.expect(RPAREN)
    return True


def _parse_keypath_step(st: _ParserState) -> str | int:
    token = st.peek()
    if token.kind == NUMBER and re.fullmatch(r"\+[0-9]+", token.value):
        st.next()
        try:
            return int(token.value)
        except ValueError:
            raise _SxpbSyntaxError("Index out of range.", token.line) from None
    if token.kind == RPAREN:
        raise _SxpbSyntaxError(
            "An edit needs a keypath. Declare new fields directly in the current body.",
            token.line,
        )
    if token.kind in (DICT_DISCRIM, LIST_DISCRIM, NEST_DISCRIM):
        raise _SxpbSyntaxError(
            "Use only names and +N indices in a keypath. Put the marker after it.",
            token.line,
        )
    return _parse_field_name(st)


def _resolve_edit_key(parent: Any, step: str | int, line: int) -> str | int:
    if isinstance(step, int):
        if not isinstance(parent, (SxpbList, SxpbMany)):
            raise _SxpbSyntaxError(
                "Expected an array, manyof, or nest for an index.", line
            )
        if step >= len(parent):
            raise _SxpbSyntaxError(f"Index +{step} out of range.", line)
        return step
    if isinstance(parent, SxpbNest):
        return _nest_index(parent, step, line)
    if not isinstance(parent, (SxpbMesg, SxpbDict)):
        raise _SxpbSyntaxError("Expected a message, dict, or nest for a name.", line)
    if step not in parent:
        raise _SxpbSyntaxError(f"Unknown field {step!r} in keypath.", line)
    return step


def _edit_slot_value(parent: Any, key: str | int) -> Any:
    item = parent[key]
    if isinstance(parent, (SxpbNest, SxpbMany)) and isinstance(item, SxpbLone):
        return next(iter(item.values()))
    return item


def _parse_edit_field(st: _ParserState, parent: Any) -> None:
    st.expect(LPAREN)
    operator = st.next()
    while True:
        line = st.peek().line
        step = _parse_keypath_step(st)
        key = _resolve_edit_key(parent, step, line)
        if st.peek().kind == RPAREN:
            st.next()
            break
        parent = _edit_slot_value(parent, key)

    if operator.value == "-." and st.peek().kind == RPAREN:
        del parent[key]
        return
    if isinstance(parent, SxpbMany):
        parent = parent[key]
        key = next(iter(parent))
    target = _edit_slot_value(parent, key)
    if operator.value == "+-":
        if isinstance(parent, SxpbNest):
            if isinstance(step, int):
                parent[key] = _parse_nest_item(st)
            elif st.peek().kind == RPAREN:
                parent[key] = step
            else:
                parent[key] = SxpbLone({step: _parse_discriminated_nest(st)})
        elif (isinstance(parent, SxpbList) or key == "") and not isinstance(
            target, SxpbMesg
        ):
            parent[key] = _parse_anonymous_item(st, target)
        else:
            parent[key] = _parse_replacement(st, target)
    elif operator.value == "+." and st.peek().kind != NUMBER:
        result = _parse_append(st, target)
        if result is not target:
            parent[key] = result
    else:
        parent[key] = _parse_numeric_edit(st, target, subtract=operator.value == "-.")


def _parse_replacement(st: _ParserState, target: Any) -> Any:
    if isinstance(target, (SxpbMesg, SxpbDict, SxpbList, SxpbMany)):
        return _parse_append(st, type(target)(), replacing=True)
    if isinstance(target, SxpbLone):
        raise _SxpbSyntaxError("Cannot assign a loneof directly.", st.peek().line)
    if st.peek().kind not in (
        NUMBER,
        BOOLEAN,
        BARE,
        QUOTED_STRING,
        MULTILINE_STRING,
        STRING_DISCRIM,
    ):
        raise _SxpbSyntaxError("Expected a scalar replacement.", st.peek().line)
    return _parse_field_value(st)


def _parse_numeric_edit(
    st: _ParserState, target: Any, *, subtract: bool
) -> int | float:
    operand = st.expect(NUMBER)
    if type(target) not in (int, float):
        raise _SxpbSyntaxError("Expected a number for arithmetic.", operand.line)
    amount = _number(operand)
    try:
        result = target - amount if subtract else target + amount
        if type(result) is int:
            str(result)  # Respect the interpreter's decimal conversion limit.
    except (OverflowError, ValueError):
        raise _SxpbSyntaxError(
            "Number out of range in arithmetic.", operand.line
        ) from None
    if isinstance(result, float) and not math.isfinite(result):
        raise _SxpbSyntaxError("Arithmetic result must be finite.", operand.line)
    return result


def _nest_index(nest: SxpbNest, key: str, line: int) -> int:
    found = None
    for i, (name, _) in enumerate(nest.pairs()):
        if name == key:
            if found is not None:
                raise _SxpbSyntaxError(
                    f"Ambiguous nest entry {key!r}. Use an index.", line
                )
            found = i
    if found is None:
        raise _SxpbSyntaxError(f"Unknown nest entry {key!r}.", line)
    return found


def _parse_append(st: _ParserState, target: Any, *, replacing: bool = False) -> Any:
    if isinstance(target, (SxpbMesg, SxpbDict)):
        if isinstance(target, SxpbDict):
            st.expect(DICT_DISCRIM)
        elif st.peek().kind == LPAREN and st.peek_ahead().kind == DICT_DISCRIM:
            raise _SxpbSyntaxError(
                "Supply message fields directly, without an anonymous array-item wrapper.",
                st.peek().line,
            )
        _parse_message_fields(st, target)
    elif isinstance(target, SxpbNest):
        st.expect(NEST_DISCRIM)
        _parse_nest_body(st, target)
    elif isinstance(target, (SxpbList, SxpbMany)):
        st.expect(LIST_DISCRIM)
        return _parse_list_items(st, target, infer_kind=not replacing)
    else:
        raise _SxpbSyntaxError(
            "Expected a message, dict, array, manyof, or nest for append.",
            st.peek().line,
        )
    return target


# ── any_field ────────────────────────────────────────────────────────────────


def _parse_any_field_content(st: _ParserState) -> tuple[str, Any]:
    """Parse a field between its outer parentheses."""
    t = st.peek()

    # After outer LPAREN, seeing LPAREN again means:
    #   loneof:   ((key subkey) value)
    #   manyof:   ((key) item1 item2 ...)
    if t.kind == LPAREN:
        st.next()  # consume inner LPAREN
        key = _parse_field_name(st)
        if st.peek().kind == RPAREN:
            # manyof short form: ((key) item*)
            st.next()  # consume RPAREN closing (key)
            return key, _parse_list_items(st, SxpbMany())
        else:
            # loneof: ((key subkey) value)
            subkey = _parse_field_name(st)
            st.expect(RPAREN)  # close (key subkey)
            return key, SxpbLone({subkey: _parse_field_value(st)})

    # regular_field or manyof_field option 1: (field_name ...)
    key = _parse_field_name(st)

    return key, _parse_field_value(st)


# ── field parsing helpers ────────────────────────────────────────────────────


def _parse_field_name(st: _ParserState) -> str:
    """field_name: BARE | NONEMPTY_ESCAPED_STRING."""
    t = st.next()
    if t.kind in (BARE, QUOTED_STRING) and t.value:
        return str(t.value)
    if t.kind == STRING_DISCRIM:
        raise _SxpbSyntaxError("Found an unexpected character '\"'.", t.line)
    raise _SxpbSyntaxError(
        f"Expected field name, found {_describe(t)}.",
        t.line,
    )


def _parse_field_value(st: _ParserState) -> Any:
    """Parse the value, leaving the field's closing parenthesis unconsumed."""
    t = st.peek()

    if t.kind == RPAREN:
        # message_body is allowed to be empty, including as a loneof value.
        return SxpbMesg()

    if t.kind == LPAREN:
        return _parse_message_body(st)

    if t.kind == NUMBER:
        return _number(st.next())

    if t.kind == BOOLEAN:
        st.next()
        return _boolean_from_spelling(t.value)

    if t.kind in (QUOTED_STRING, MULTILINE_STRING):
        return _parse_string_body(st)

    if t.kind == BARE:
        return _parse_string_body(st)

    if t.kind == STRING_DISCRIM:
        return _parse_discriminated_string(st)

    if t.kind == LIST_DISCRIM:
        return _parse_discriminated_list(st)

    if t.kind == DICT_DISCRIM:
        return _parse_discriminated_dict(st)

    if t.kind == NEST_DISCRIM:
        return _parse_discriminated_nest(st)

    raise _SxpbSyntaxError(
        f"Unexpected token in field value: {t.kind} ({t.value!r})",
        t.line,
    )


# ── nest ─────────────────────────────────────────────────────────────────────


def _parse_nest_body(st: _ParserState, nest: SxpbNest | None = None) -> SxpbNest:
    if nest is None:
        nest = SxpbNest()
    while st.peek().kind not in (RPAREN, END):
        if not _try_parse_edit(st, nest):
            nest.append(_parse_nest_item(st))
    return nest


def _parse_subnest_name(st: _ParserState) -> str:
    """Parse a subnest name without scalar conversion."""
    t = st.next()
    if t.kind in (QUOTED_STRING, MULTILINE_STRING) and t.value:
        return t.value
    if t.kind not in (BARE, PLAIN, NUMBER, BOOLEAN):
        raise _SxpbSyntaxError(
            f"Expected subnest name, found {t.kind} ({t.value!r})", t.line
        )

    if _has_sxpb_special_prefix(t.value):
        raise _SxpbSyntaxError(
            "Unexpected special prefix of plain subnest name.", t.line
        )
    return t.value


def _parse_nest_item(st: _ParserState) -> str | SxpbLone:
    """Parse a single nest item."""
    t = st.peek()

    if t.kind in (
        BARE,
        PLAIN,
        NUMBER,
        BOOLEAN,
        QUOTED_STRING,
        MULTILINE_STRING,
    ):
        # Every leaf token remains a string in nest context.
        st.next()
        return t.value

    if t.kind == LPAREN:
        st.next()
        inner = st.peek()

        if inner.kind == RPAREN:
            raise _SxpbSyntaxError("Unexpected empty parens in nest", inner.line)

        if inner.kind == STRING_DISCRIM:
            st.next()
            if st.peek().kind == NEST_DISCRIM:
                body = _parse_discriminated_nest(st)
                st.expect(RPAREN)
                return SxpbLone({"": body})
            if st.peek().kind == RPAREN:
                raise _SxpbSyntaxError("Expected a string segment.", inner.line)
            val = _parse_string_body(st, discriminated=True)
            st.expect(RPAREN)
            return val

        if inner.kind == NEST_DISCRIM:
            # anonymous_discriminated_nest: ( ("") nest_body )
            st.next()  # consume NEST_DISCRIM
            if st.peek().kind == RPAREN:
                raise _SxpbSyntaxError(
                    'Empty anonymous subnests must use the ("" ("") ...) form.',
                    t.line,
                )
            body = _parse_nest_body(st)
            st.expect(RPAREN)
            return SxpbLone({"": body})

        # Regular nest_subfield: ( subnest_name nest_body )
        # or: ( subnest_name NEST_DISCRIM nest_body )
        # or: ( subnest_name "" string_body )
        key = _parse_subnest_name(st)

        if st.peek().kind == STRING_DISCRIM:
            body = SxpbNest([_parse_discriminated_string(st)])
        else:
            if st.peek().kind == NEST_DISCRIM:
                st.next()
            body = _parse_nest_body(st)
        st.expect(RPAREN)
        return SxpbLone({key: body})

    if t.kind == STRING_DISCRIM:
        # Bare ``""`` is one empty nest item. Parentheses retain the
        # multiword discriminated-string form: ``("" words...)``.
        st.next()
        return ""

    raise _SxpbSyntaxError("Nest can only hold nests and strings.", t.line)


# ── public API ───────────────────────────────────────────────────────────────


def loads(text: str, precise: bool = False, *, max_depth: int | None = None) -> Json:
    """Parse one document. max_depth bounds source nesting, excluding markers."""
    tokens = list(_tokenize(text))
    if max_depth is not None:
        depth = 0
        for token in tokens:
            if token.kind == LPAREN:
                depth += 1
                if depth > max_depth:
                    raise _SxpbSyntaxError("SxPB is too deeply nested.", token.line)
            elif token.kind == RPAREN:
                depth -= 1
    st = _ParserState(tokens)
    data = _parse_start(st)
    if not st.at_end():
        raise _SxpbSyntaxError(
            "Found an unexpected character ')'.\n\n"
            "Expected one of the following:\n"
            "  - an opening parenthesis `(`\n",
            st.peek().line,
        )
    if not precise:
        return to_plain_types(data)
    return data


def load(path: str, precise: bool = False) -> Json:
    """Parse an SxPB file."""
    with open(path, "r", encoding="utf-8") as f:
        return loads(f.read(), precise=precise)
