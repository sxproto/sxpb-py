# In-file edits

Edits run in order.
Each keypath must identify one existing target.
Use field names and zero-based `+N` indices into arrays, manyofs or nests.

```sxpb
(party (())
 (() (health 70) (mana 10))
)
((+. party +0)
 (armor 3)
 ((+- mana) 20)
 ((-. health) 5)
)
```

The first member now has health 65, mana 20 and armor 3.

- `+.` adds a number or appends to a collection.
In a message or dict, append new fields.
- `+-` replaces the whole target. A replacement message keeps none of the old fields.
- `-.` subtracts a number, or deletes the target when given no operand.

Keep the collection marker when appending or replacing: `()` for dicts, `(())` for arrays and manyofs, and `("")` for nests.
For example, `((+. items) (()) value)` appends one `"value"` string to an `items` array.

Appending a named field first to an empty array makes it a manyof, even after deleting the last array item.
For example, `(a (())) ((+. a) (()) (hit 1))` gives `((a) (hit 1))`.
A nonempty array cannot accept named fields.

Keypaths are relative to the enclosing collection, at any depth.
For example, `(a (()) 1 2 ((-. +0)))` and `(a (()) 1 2) ((-. a +0))` both give `(a (()) 2)`.
Inside `+.`, edits see the existing entries and any just appended.
Inside `+-`, they see only the replacement so far.

In a manyof, use indices only.
Count named and anonymous entries together.
Assignment changes the selected value without changing its name.
Deletion removes the entire entry.

```sxpb
(()) (hit 2) (hit 5) (move (steps 1))
((-. +0))
((+. +0) 3)
((+- +1 steps) 4)
```

The result is `(()) (hit 8) (move (steps 4))`.

For a lossless round trip, keep a named entry first in a top-level manyof.
If the first entry becomes anonymous, the printer names it `value`.
An empty manyof prints as an empty array.

In a nest, a name matches both string leaves and named subnests.
For example, `((-. "late shift"))` removes the unique leaf or subnest named `late shift`.
If more than one entry matches, use an index.
Indices count every entry, including empty strings.

A named assignment keeps the name and replaces its body.
`((+- mood) ("") calm)` turns the leaf `mood` into `(mood calm)`.
`((+- mood) (""))` leaves an empty subnest `(mood)`, while `((+- mood))` leaves just the string `mood`.

```sxpb
("")
(mood cheerful)
(stance perched)
((+- mood) ("") curious)
((+. stance) ("") alert)
```
