from collections import UserDict, UserList
from pathlib import Path

import pytest
from reference_parser import lark_parser

from sxpb import SxpbParseError
from sxpb import parse as hand_parse

CONTENT_DIR = Path(__file__).parent / "content"

VALID_SOURCES = [
    '(\u00a0) (n ("") \u2028) (a (\v(\f))\v1)',
    "",
    "(a 1) (b +true)",
    "(a 1e6)",
    "(a 1e+6)",
    "(a +1e6)",
    "(a 1E3)",
    "(a (()) one 02 +03 4.0 +true)",
    "(a (()) 1 2.5 3)",
    "(a (()) +true 00 +01 +false)",
    '(a (()) "" one 02 +true)',
    "(()) one 02 +true",
    '(()) ("" one) 2 +true',
    "() (a 1)",
    "( ) (a 1)",
    "(( )) 1 2",
    "( ( ) ) 1 2",
    '("") a (b c)',
    '( "" ) a (b c)',
    '(a "x\\n\\u263a")',
    '(a"adjacent quoted value")',
    '(a "" one two)',
    "(a (()) 1 2)",
    "(a (()) word 1. +true)",
    "(a ( ( ) ) 1 2)",
    "((kind option) (x 1))",
    "((choice option) (()) (field 1) 2)",
    "((event words_chosen))",
    "((history) ((event words_chosen)))",
    "(table ((phase_as flip) (player p2)) (status PLAYING))",
    "((choice) (() (a 1)) ())",
    "(()) (a 1) 2 3",
    '(()) (a one) "2" "3"',
    "; comment\n(a 1)",
    '(value """first\nsecond""")',
    '("")\n(lens "" 50mm macro)',
    # Every has_sxpb_bare_prefix() branch: lone/doubled punctuation,
    # punctuation-prefixed words, and ordinary bare starters.
    "(dash -) (dot .)",
    "(- dash) (. dot)",
    "(double_dash --+) (double_dot ..-)",
    "(-word dash) (.word dot) (/ slash)",
    *[path.read_text() for path in sorted(CONTENT_DIR.glob("*.sxpb"))],
]

INVALID_SOURCES = [
    "(x (\u00a0()) 1)",
    '("\\\n" 1)',
    '(n ("") ("" ("") hi))((-. n "\\\n"))',
    '(n ("") ("\r" hi))',
    r'(x "\ud800")',
    "(a (()))((+. a) (()) (();comment\n))",
    '(n ("") ("";comment\n))',
    "(()) (k 1) ((-. k))",
    "(()) (k 1) ((-. +1))",
    '(()) (k 1) 2 ((+- +1) "two")',
    "(()) 1 2 ((-. +0)) (k 2)",
    '("") (tag a) (tag b) ((-. tag))',
    '("") (tag a) ((+- tag) ("") b) ((-. +1))',
    '("") (tag a) ((+- tag) ("") ((-. +0)))',
    '(n ("") (tag a) ((-. missing)))',
    "(a (()) 1) ((+- a) (()) ((-. +0)))",
    "((a) (x 1) ((-. x)))",
    "(missing right parenthesis",
    "(extra right parenthesis))",
    '("" value)',
    '(my_nest ("") (my_string "" (illegal)))',
    '(n ("") (""))',
    '(n ("") (("")))',
    '(n ("") (("") ))',
    "(a 1) () (b 2)",
    "(outer (a 1) () (b 2))",
    "(a ((()) 1)",
    "(a ((()) 1))",
    '(a ((""))',
    '("") (x (()) y)',
    '("") (glasses (()) (() (material (()) brass)))',
    '(value "unterminated)',
    '(value """unterminated)',
    r'(value "unknown \q escape")',
    "(value +trueish)",
    "(value +almost)",
    "(value 1e999)",
    "((kind) 1 two +false)",
    # Non-bare special prefixes and numeric-looking field names.
    "(value +)",
    "(value -.)",
    "(value -+)",
    "(value .-)",
    "(value .+)",
    "(-1 value)",
    "(.1 value)",
    "(-1word value)",
]


def _type_snapshot(value):
    """Preserve precise SxPB containers and scalar types during comparison."""
    if isinstance(value, UserDict):
        return (
            type(value).__name__,
            tuple((key, _type_snapshot(item)) for key, item in value.items()),
        )
    if isinstance(value, UserList):
        return (type(value).__name__, tuple(_type_snapshot(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple((key, _type_snapshot(item)) for key, item in value.items()),
        )
    if isinstance(value, list):
        return ("list", tuple(_type_snapshot(item) for item in value))
    return (type(value).__name__, value)


@pytest.mark.parametrize("source", VALID_SOURCES)
@pytest.mark.parametrize("precise", [False, True])
def test_parsers_agree_on_valid_sources(source, precise):
    grammar_result = lark_parser.loads(source, precise=precise)
    hand_result = hand_parse.loads(source, precise=precise)

    assert _type_snapshot(hand_result) == _type_snapshot(grammar_result)


@pytest.mark.parametrize(
    "name",
    [
        "name",
        "-",
        ".",
        "--",
        "..",
        "---",
        "...",
        "--+",
        "..-",
        "-name",
        ".name",
        "1",
        "01",
        "1.2",
        ".5",
        "-1",
        "-0.5",
        "-1e6",
        "01.2300",
        "1e9999",
        "9007199254740993",
        "-0.000000000000000000000000001",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_plain_subnest_names_match_fildesh_special_prefix_rule(parse_module, name):
    source = f'(nest ("") ({name} leaf))'
    assert parse_module.loads(source) == {"nest": [{name: ["leaf"]}]}


@pytest.mark.parametrize(
    ("spelling", "name"),
    [
        ('"+name"', "+name"),
        ('"-.name"', "-.name"),
        ('""".+name"""', ".+name"),
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_quoted_subnest_names_bypass_special_prefix_rule(parse_module, spelling, name):
    source = f'(nest ("") ({spelling} leaf))'
    assert parse_module.loads(source) == {"nest": [{name: ["leaf"]}]}


@pytest.mark.parametrize(
    "spelling",
    [
        "+",
        "+name",
        "+1",
        "+true",
        "-+",
        "-+name",
        "-.",
        "-.5",
        ".+",
        ".+name",
        ".-",
        ".-name",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_plain_subnest_names_reject_fildesh_special_prefixes(parse_module, spelling):
    with pytest.raises(SxpbParseError):
        parse_module.loads(f'(nest ("") ({spelling} leaf))')


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_special_prefixes_remain_valid_nest_leaf_strings(parse_module):
    source = '(nest ("") +true +false +1 -.5 +name (child +value -.value))'
    assert parse_module.loads(source) == {
        "nest": [
            "+true",
            "+false",
            "+1",
            "-.5",
            "+name",
            {"child": ["+value", "-.value"]},
        ]
    }


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "(a (()) one 02 +03 4.0 +true)",
            {"a": ["one", "02", "+03", "4.0", "+true"]},
        ),
        ('(a (()) "one" 2 +true)', {"a": ["one", "2", "+true"]}),
        ('(a (()) ("" one) 2 +true)', {"a": ["one", "2", "+true"]}),
        ('(a (()) "" one 02 +true)', {"a": ["", "one", "02", "+true"]}),
        ("(()) one 02 +true", ["one", "02", "+true"]),
        ('(()) ("" one) 2 +true', ["one", "2", "+true"]),
        ("(a (()) 1 2.5 3)", {"a": [1, 2.5, 3]}),
        (
            "(a (()) +true 00 +01 +false)",
            {"a": [True, False, True, False]},
        ),
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_first_scalar_controls_array_string_conversion(parse_module, source, expected):
    assert _type_snapshot(parse_module.loads(source)) == _type_snapshot(expected)


@pytest.mark.parametrize(
    "source",
    [
        "(a (()) +truex)",
        "(a (()) -.x)",
        "(a (()) 1x)",
        "(a (()) 1 +truex)",
        "(a (()) 1 1x)",
        "(a (()) 1 one +truex)",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_reserved_prefix_array_strings_require_string_first_context(
    parse_module, source
):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_string_first_array_allows_reserved_prefix_continuations(parse_module):
    source = "(a (()) one +truex -.x)"
    assert parse_module.loads(source) == {"a": ["one", "+truex", "-.x"]}


@pytest.mark.parametrize(
    "source",
    [
        '(a (()) 1 "word")',
        "(a (()) 1 word)",
        '(a (()) 1 ("" word))',
        '(a (()) 1 "")',
        "(a (()) 1 +true)",
        "(a (()) +true word)",
        "(a (()) +true 2)",
        "(a (()) +true -0)",
        "(a (()) +true 0.0)",
        "(a (()) 1 ())",
        "(a (()) () 1)",
        "(a (()) 1 (() (x 2)))",
        "(a (()) (() (x 2)) 1)",
        "(a (()) (()))",
        "(()) (())",
        "(()) (()) (a 1)",
        "(()) 1 (())",
        '(a (()) ("" word) ())',
        '(a (()) (() (x 2)) ("" word))',
        "(a (()) 1 (x 2))",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_arrays_reject_incompatible_element_kinds(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("((choice) 1 (value 2))", {"choice": [{"": 1}, {"value": 2}]}),
        ("((choice) (() (a 1)) ())", {"choice": [{"": {"a": 1}}, {"": {}}]}),
        ("(()) (a 1) 2 3", [{"a": 1}, {"": 2}, {"": 3}]),
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_manyof_element_names_are_preserved(parse_module, source, expected):
    assert parse_module.loads(source, precise=True) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "((choice) (named 9) one (middle +false) 02 +true)",
            {
                "choice": [
                    {"named": 9},
                    {"": "one"},
                    {"middle": False},
                    {"": "02"},
                    {"": "+true"},
                ]
            },
        ),
        (
            "((choice) (named one) 1 (middle +true) 2.5)",
            {
                "choice": [
                    {"named": "one"},
                    {"": 1},
                    {"middle": True},
                    {"": 2.5},
                ]
            },
        ),
        (
            "(()) (named one) +true (middle 9) 00 +01 +false",
            [
                {"named": "one"},
                {"": True},
                {"middle": 9},
                {"": False},
                {"": True},
                {"": False},
            ],
        ),
        (
            "((choice) () (named 1) (() (x 2)))",
            {
                "choice": [
                    {"": {}},
                    {"named": 1},
                    {"": {"x": 2}},
                ]
            },
        ),
        (
            "((choice) 1 (named (x 2)) 3)",
            {
                "choice": [
                    {"": 1},
                    {"named": {"x": 2}},
                    {"": 3},
                ]
            },
        ),
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_first_anonymous_controls_manyof_elements(parse_module, source, expected):
    assert parse_module.loads(source, precise=True) == expected


@pytest.mark.parametrize(
    "source",
    [
        "((choice) 1 (named word) +true)",
        "((choice) +true (named word) 2)",
        "((choice) one (named 1) ())",
        "((choice) () (named 1) one)",
        "((choice) 1 (named word) (() (x 2)))",
        "((choice) (() (x 1)) (named word) 2)",
        '((choice) 1 "")',
        '((choice) "" ())',
        '((choice) (""))',
        "((choice) (()))",
        "(()) (named word) one (middle +true) (())",
        "(()) (named word) 1 (middle +true) +false",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_manyofs_reject_incompatible_anonymous_kinds(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('("") "" tail', ["", "tail"]),
        ('(nest ("") "" tail)', {"nest": ["", "tail"]}),
        ('(my_nest ("") (my_subnest))', {"my_nest": [{"my_subnest": []}]}),
        (
            '(my_nest ("") (my_subnest ("") "" three leaves))',
            {"my_nest": [{"my_subnest": ["", "three", "leaves"]}]},
        ),
        (
            '(my_nest ("") (my_subnest "" this is one discriminated string))',
            {"my_nest": [{"my_subnest": ["this is one discriminated string"]}]},
        ),
        (
            '(my_nest ("") (my_subnest ""))',
            {"my_nest": [{"my_subnest": [""]}]},
        ),
        (
            '((choice) "" 02 +true)',
            {"choice": [{"": ""}, {"": "02"}, {"": "+true"}]},
        ),
        (
            '(()) (named 1) "" tail',
            [{"named": 1}, {"": ""}, {"": "tail"}],
        ),
        (
            '((choice) ("" two words) "" tail)',
            {"choice": [{"": "two words"}, {"": ""}, {"": "tail"}]},
        ),
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_empty_string_item_boundaries(parse_module, source, expected):
    assert parse_module.loads(source, precise=True) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "(m (a (()) 1 2 3))((+. m a) (()) 4 5 6)",
            {"m": {"a": [1, 2, 3, 4, 5, 6]}},
        ),
        (
            "(outer (m (a (()) 1)) ((+. m a) (()) 2))",
            {"outer": {"m": {"a": [1, 2]}}},
        ),
        (
            "(outer (d () (entry (a (()) 1))) ((+. d entry a) (()) 2))",
            {"outer": {"d": {"entry": {"a": [1, 2]}}}},
        ),
        (
            "(a (()) one)((+. a) (()) 02 +true 1e999)",
            {"a": ["one", "02", "+true", "1e999"]},
        ),
        (
            "(a (()) (() (x 1)))((+. a) (()) () (() (x 2)))",
            {"a": [{"x": 1}, {}, {"x": 2}]},
        ),
        (
            "(messages (()) (() (a (()) 1) ((+. a) (()) 2)))",
            {"messages": [{"a": [1, 2]}]},
        ),
        (
            "(a (()) 1)((-. a +0))((+. a) (()) blue)",
            {"a": ["blue"]},
        ),
        (
            "(a (()))((+. a) (()) 1 2)((+. a) (()) 3)",
            {"a": [1, 2, 3]},
        ),
        (
            "(a (()) 1 2)((+. a) (()))",
            {"a": [1, 2]},
        ),
        (
            '("m m" ("a a" (()) 1))((+. "m m" "a a") (()) 2)',
            {"m m": {"a a": [1, 2]}},
        ),
        (
            "((m) (a 1) (b 2))((+. m) (()) (c 3) 4 5)",
            {"m": [{"a": 1}, {"b": 2}, {"c": 3}, {"": 4}, {"": 5}]},
        ),
        (
            "((m))((+. m) (()) (named 1) one 02 +true)",
            {
                "m": [
                    {"named": 1},
                    {"": "one"},
                    {"": "02"},
                    {"": "+true"},
                ]
            },
        ),
        (
            "((m) (named 1))((+. m) (()) () (other 2) (() (x 3)))",
            {
                "m": [
                    {"named": 1},
                    {"": {}},
                    {"other": 2},
                    {"": {"x": 3}},
                ]
            },
        ),
        (
            "(outer ((m) (named 1)) ((+. m) (()) 2 3))",
            {"outer": {"m": [{"named": 1}, {"": 2}, {"": 3}]}},
        ),
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_explicit_append_operations(parse_module, source, expected):
    assert parse_module.loads(source, precise=True) == expected


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_nest_append_uses_the_named_target_and_can_add_a_duplicate(parse_module):
    source = """(goblin (posts ("") (guard "" east gate)))
((+. goblin posts guard) ("") "bring a lantern")
((+. goblin posts) ("") (guard "" north gate))"""
    assert parse_module.loads(source, precise=True) == {
        "goblin": {
            "posts": [
                {"guard": ["east gate", "bring a lantern"]},
                {"guard": ["north gate"]},
            ]
        }
    }


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_indexed_array_assignment_and_arithmetic_edit_the_same_slot(parse_module):
    source = """(items (()) 10 20 60)
((+- items +1) 40)
((+. items +1) 10)
((-. items +1) .5)"""
    assert parse_module.loads(source, precise=True) == {"items": [10, 49.5, 60]}


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_indexed_array_assignment_uses_existing_array_kind(parse_module):
    source = '(items (()) "blue key" trinket)((+- items +0) 02)((+. items) (()) 1e999)'
    assert parse_module.loads(source, precise=True) == {
        "items": ["02", "trinket", "1e999"]
    }


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_indexed_nest_assignment_replaces_one_of_two_matching_entries(parse_module):
    source = """(posts ("") (guard "" east gate) (guard "" west gate))
((+- posts +0) (scout "" north gate))
((+- posts guard +0) 007)"""
    assert parse_module.loads(source, precise=True) == {
        "posts": [{"scout": ["north gate"]}, {"guard": ["007"]}]
    }


@pytest.mark.parametrize(
    "source",
    [
        '(posts ("") (guard east) (guard west))((+. posts guard) ("") late)',
        '(items (()) 10)((+. items) ("") 20)',
        '(posts ("") (guard east))((+. posts) (()) late)',
        "(items (()) 10)((+. items +0 +#) (()) 20)",
        '(posts ("") (guard east))((+. posts +0 +#) ("") (guard west))',
        "(items (()) 10)((+. items +0) (()) 20)",
        "(items (()) 10)((+- items +1) 20)",
        '(items (()) 10)((+- items +0) "twenty")',
        "(items (()) 10)((+- items +0) 20 30)",
        "(items (()) 1 2)((+- items +0) 1e999)",
        '(posts ("") 10)((+. posts +0) 20)',
    ],
    ids=[
        "ambiguous-nest",
        "nest-marker-for-array",
        "list-marker-for-nest",
        "array-insertion-unsupported",
        "nest-insertion-unsupported",
        "cannot-append-to-number",
        "index-out-of-range",
        "assignment-wrong-array-kind",
        "assignment-more-than-one-item",
        "assignment-overflow",
        "nest-arithmetic-unsupported",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_invalid_collection_edits_fail_parse(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "source",
    [
        "(a (()) 1)(a (()) 2)",
        "((m) (a 1))((m) (b 2))",
        "(x 1)(x 2)",
        "(m (a (()) 1))((+. m missing) (()) 2)",
        "((+. missing) (()) 1)",
        "((+. later) (()) 1)(later (()))",
        "(m (x 1))((+. m x) (()) 2)",
        "(m (x 1))((+. m) (()) 2)",
        "(d () (x 1))((+. d) (()) 2)",
        "((choice option) 1)((+. choice) (()) 2)",
        "(m (x 1))((+. m x y) (()) 2)",
        "(m ((x choice) 1))((+. m x y) (()) 2)",
        '(n ("") leaf)((+. n) (()) other)',
        "(m (a (()) 1))((+. m a) 2)",
        "(m (a (()) 1))((+.) (()) 2)",
        "(a (()) 1)((+. a) (()) word)",
        "(a (()) 1)((+. a) (()) +true)",
        "(a (()) ())((+. a) (()) 1)",
        "(a (()) 1)((+. a) (()) ())",
        "(a (()) 1)((+. a) (()) (named 1))",
        "((m) 1)((+. m) (()) +true)",
        "((m) ())((+. m) (()) 1)",
        "((m))((+. m) (()) (()))",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_append_and_duplicate_field_failures(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_delete_nested_dict_field(parse_module):
    source = "(goblin (stats () (health 70) (mana 10)))\n((-. goblin stats mana))"
    result = parse_module.loads(source, precise=True)
    assert result == {"goblin": {"stats": {"health": 70}}}
    assert type(result["goblin"]["stats"]) is type(
        parse_module.loads("()", precise=True)
    )


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_delete_frees_name_for_later_declaration(parse_module):
    source = '(stats () ("42" 10) ((-. "42")) ("42" 20))'
    assert parse_module.loads(source, precise=True) == {"stats": {"42": 20}}


@pytest.mark.parametrize(
    "source",
    [
        "(stats (mana 10))((-. stats mana))((-. stats mana))",
        "(stats (mana 10))((-. stats mana field))",
        "(stats (mana 10))((-. stats mana) 5 6)",
        "(mana 10)((-.mana))",
        "((-.))",
    ],
    ids=["double-delete", "scalar-parent", "payload", "unseparated", "no-keypath"],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_invalid_delete_fails_parse(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_index_deletion_uses_current_zero_based_positions(parse_module):
    source = """(goblin (items (()) "blue key" trinket "blue key" torch))
((-. goblin items +0))
((-. goblin items +1))"""
    assert parse_module.loads(source, precise=True) == {
        "goblin": {"items": ["trinket", "torch"]}
    }


@pytest.mark.parametrize(
    "source",
    [
        "(items (()) trinket)((-. items +0))((-. items +0))",
        "(items (()) trinket)((-. items +0.0))",
        "(items (key trinket))((-. items +0))",
    ],
    ids=["out-of-range", "not-an-index", "not-indexable"],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_invalid_indexed_delete_fails_parse(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_indexed_nest_delete_selects_one_of_two_same_named_entries(parse_module):
    source = (
        '(posts ("") (guard "" east gate) (guard "" west gate) bell)((-. posts +1))'
    )
    assert parse_module.loads(source, precise=True) == {
        "posts": [{"guard": ["east gate"]}, "bell"]
    }


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_edits_descend_into_array_messages(parse_module):
    source = """(party (())
 (() (stats () (mana 10)) (pack (()) rope) (badge tin))
 (() (stats () (mana 7)) ("+0" 2)))
((+. party +0 stats mana) 5)
((+. party +0 pack) (()) torch)
((-. party +0 badge))
((+- party +1 stats) () (mana 20))
((+. party +1 "+0") 1)"""
    assert parse_module.loads(source, precise=True) == {
        "party": [
            {"stats": {"mana": 15}, "pack": ["rope", "torch"]},
            {"stats": {"mana": 20}, "+0": 3},
        ]
    }


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "() ((events) (hit (hp 3)) (hit (hp 5))) ((+. events +1 hp) 2)",
            "() ((events) (hit (hp 3)) (hit (hp 7)))",
        ),
        (
            "(()) (() (hp 3)) ((+. +0 hp) 2) (() (hp 7)) ((-. +1))",
            "(()) (() (hp 5))",
        ),
        (
            "(()) word ((-. +0)) 001 2 ((+. +0) 3)",
            "(()) 4 2",
        ),
        (
            "(a (())) ((+. a) (()) (hit 1) (hit 2) word 007) ((+. a +1) 3)",
            '(a (()) (hit 1) (hit 5) word "007")',
        ),
        (
            "(()) 1 ((-. +0)) (k 2) ((+. +0) 3)",
            "(()) (k 5)",
        ),
        (
            "(a (()) 1 2 ((-. +0)) 3) (b (()) (x 1) ((+. +0) 2)) "
            "((c) (x 1) 2 ((-. +0)) ((+. +0) 3))",
            "(a (()) 2 3) ((b) (x 3)) ((c) 5)",
        ),
        (
            '(n ("") (tag a b ((-. +0))) (old x) ((-. old)) (("") a ((-. +0))))',
            '(n ("") (tag b) ("" ("")))',
        ),
        (
            '(n ("") (tag a)) ((+. n) ("") ((-. tag)) (new x)) '
            "(a (()) 1) ((+. a) (()) ((-. +0)) (x 2) ((+. +0) 3))",
            '(n ("") (new x)) ((a) (x 5))',
        ),
        (
            "(a (()) 1) ((+- a) (()) 2 3 ((-. +0))) "
            '(n ("") old) ((+- n) ("") new ((+- +0) done))',
            '(a (()) 3) (n ("") done)',
        ),
        (
            "(()) (hit 1) 10 (hit 2) ((-. +1)) ((+. +1) 3) "
            "((+- +0) 9) word 007 ((+- +2) +true)",
            '(()) (hit 9) (hit 5) "+true" "007"',
        ),
        (
            "(()) (k (()) 1) ((+. +0) (()) 2) ((+- +0 +1) 3)",
            "(()) (k (()) 1 3)",
        ),
        (
            '("") "" (gate north) (gate south) ((-. +1)) ((+- gate) ("") west) '
            '(road dusty) ((+. gate) ("") "late shift") ((+- +2 +0) 007)',
            '("") "" (gate west "late shift") (road 007)',
        ),
    ],
    ids=[
        "dict-manyof",
        "array-message",
        "retype-empty",
        "empty-array-to-manyof",
        "emptied-root-to-manyof",
        "nested-lists",
        "nested-nests",
        "relative-append",
        "relative-replacement",
        "manyof-slots",
        "manyof-list",
        "nest",
    ],
)
def test_collection_edits(parse_module, source, expected):
    result = parse_module.loads(source, precise=True)
    assert _type_snapshot(result) == _type_snapshot(
        hand_parse.loads(expected, precise=True)
    )


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_edits_descend_into_nest_bodies_by_index(parse_module):
    source = """(posts ("") (guard (password east)) (guard (password west)))
((-. posts +0 password))
((+. posts +0) ("") bell)
((+- posts +1 +0) (signal "" ring twice))"""
    assert parse_module.loads(source, precise=True) == {
        "posts": [{"guard": ["bell"]}, {"guard": [{"signal": ["ring twice"]}]}]
    }


@pytest.mark.parametrize(
    "source",
    [
        "(party (()) (() (mana 10)))((+. party +1 mana) 5)",
        '(party () ("+0" (mana 10)))((+. party +0 mana) 5)',
        "((choice branch) (mana 10))((+. choice branch mana) 5)",
    ],
    ids=["intermediate-out-of-range", "index-is-not-a-key", "loneof-is-not-a-nest"],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_invalid_intermediate_edit_steps_fail_parse(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_index_disambiguates_a_leaf_and_subnest_with_the_same_name(parse_module):
    source = """(goblin (hideout ("")
 (entrance "" behind the bakery)
 password
 (password "" the rats are on strike)
 (door (password "" open sesame) (color blue))))
((-. goblin hideout +2))
((-. goblin hideout door password))"""
    assert parse_module.loads(source, precise=True) == {
        "goblin": {
            "hideout": [
                {"entrance": ["behind the bakery"]},
                "password",
                {"door": [{"color": ["blue"]}]},
            ]
        }
    }


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_named_nest_entries_can_gain_or_lose_a_body(parse_module):
    source = """(notes ("") sunlight (sky blue) ("" in shadow) (cloud gray))
((+- notes sunlight) ("") warm)
((+. notes sunlight) ("") soft)
((-. notes "in shadow"))
((+- notes sky))
((+- notes cloud) (""))"""
    expected = '(notes ("") (sunlight warm soft) sky (cloud))'
    assert _type_snapshot(parse_module.loads(source, precise=True)) == _type_snapshot(
        parse_module.loads(expected, precise=True)
    )


@pytest.mark.parametrize(
    "source",
    [
        '(posts ("") guard guard)((-. posts guard))',
        '(posts ("") guard (guard east))((-. posts guard))',
        '(posts ("") guard (guard east))((-. posts guard +0))',
        '(posts ("") (guard east) (guard east))((-. posts guard))',
        '(hideout ("") (door (password first)) (door (color blue)))((-. hideout door password))',
    ],
    ids=[
        "duplicate-leaves",
        "mixed-final-name",
        "mixed-intermediate-name",
        "ambiguous-final-name",
        "ambiguous-intermediate-name",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_delete_requires_one_match_at_each_subnest_step(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_append_groups_relative_edits_but_assignment_replaces(parse_module):
    source = """(party (())
 (() (health 70) (mana 10))
 (() (health 80) (mana 5))
)
((+. party +0)
 (armor 3)
 ((+- mana) 20)
 ((-. health) 5)
)
((+- party +1) (mana 4))
((+- party +1 mana) 7)"""
    assert parse_module.loads(source, precise=True) == {
        "party": [{"health": 65, "mana": 20, "armor": 3}, {"mana": 7}]
    }


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_discriminated_append_and_replacement(parse_module):
    source = """(stats () (mana 2))
((+. stats) () (armor 1) ((+. mana) 4))
(pack (()) 1 2)
((+- pack) (()) rope key)
(posts ("") (guard west))
((+- posts guard) ("") 007 bell)
((history) (event a))
((+- history) (()) (event b))"""
    expected = """(stats () (mana 6) (armor 1))
(pack (()) rope key)
(posts ("") (guard 007 bell))
((history) (event b))"""
    assert _type_snapshot(parse_module.loads(source, precise=True)) == _type_snapshot(
        parse_module.loads(expected, precise=True)
    )


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_empty_assignment_clears_while_empty_append_preserves(parse_module):
    source = """(m (x 1))(d () (x 2))(a (()) (() (x 3)) (() (x 4)))
((+. m))
((+- d) ())
((+- a +0))
((+. a +1))"""
    expected = "(m (x 1))(d ())(a (()) () (() (x 4)))"
    assert _type_snapshot(parse_module.loads(source, precise=True)) == _type_snapshot(
        parse_module.loads(expected, precise=True)
    )


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_assignment_replaces_subtree_before_next_edit(parse_module):
    source = "(stats (gear (weight 5)))\n((+- stats) (gear (slots 4) (size small)) ((-. gear slots)))"
    assert parse_module.loads(source, precise=True) == {
        "stats": {"gear": {"size": "small"}}
    }


@pytest.mark.parametrize(
    "source",
    [
        "((+- stats) (mana 20))",
        "(stats 10)((+- stats) (mana 20))",
        "(stats () (health 70))((+- stats) (mana 20))",
        "(stats (health 70))((+- stats) () (mana 20))",
        "(stats (mana 1))((+. stats) (mana 2))",
        "(stats (mana 1))((+- stats) ((+. mana) 1))",
        "(stats () (mana 1))((+. stats) (x 2))",
        "(stats (mana 1))((+. stats) () (x 2))",
        "(a (()) ())((+- a +0) (() (x 2)))",
        "(a (()) ())((+- a +0) ())",
    ],
    ids=[
        "missing",
        "scalar",
        "dict-without-marker",
        "message-with-dict-marker",
        "duplicate-append",
        "replacement-does-not-inherit",
        "dict-append-without-marker",
        "message-append-with-marker",
        "wrapped-message",
        "indexed-message-with-dict-marker",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_assignment_requires_matching_container(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_arithmetic_applies_in_order_and_preserves_integer_results(parse_module):
    source = """(goblin (stats () (health 70) (mana 20)))
((+. goblin stats mana) 5)
((-. goblin stats mana) 2)
((-. goblin stats health) .5)"""
    result = parse_module.loads(source, precise=True)
    stats = result["goblin"]["stats"]
    assert stats == {"health": 69.5, "mana": 23}
    assert type(stats["mana"]) is int


@pytest.mark.parametrize(
    "source",
    [
        "(mana +true)((+. mana) 5)",
        '(mana "20")((-. mana) 2)',
        '(mana 20)((-. mana) "2")',
        "(mana 20)((+. mana) +true)",
        "(mana 20)((+. mana) ١)",
        "(mana 1e308)((+. mana) 1e308)",
    ],
    ids=[
        "bool-target",
        "string-target",
        "string-operand",
        "bool-operand",
        "non-ascii-digit",
        "infinite-result",
    ],
)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_invalid_arithmetic_fails_parse(parse_module, source):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_boolean_append_coerces_numbers(parse_module):
    result = parse_module.loads("(a (()) +true)((+. a) (()) 00 +01 +false)")
    assert _type_snapshot(result) == _type_snapshot({"a": [True, False, True, False]})


@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_plain_manyof_elements_use_value_name(parse_module):
    source = "((choice) 1 (value 2))"
    expected = {"choice": [{"value": 1}, {"value": 2}]}
    assert parse_module.loads(source) == expected


@pytest.mark.parametrize("source", INVALID_SOURCES)
@pytest.mark.parametrize(
    "parse_module", [lark_parser, hand_parse], ids=["lark", "hand"]
)
def test_parsers_reject_invalid_sources(source, parse_module):
    with pytest.raises(SxpbParseError):
        parse_module.loads(source, precise=True)
