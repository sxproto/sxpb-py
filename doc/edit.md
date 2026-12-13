# In-file edits

Edits run in order.
Each keypath must identify one existing target.
Use field names and zero-based `+N` indices into arrays or nests.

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

- `+.` adds a number or appends to a collection. In a message or dict, append new fields and relative edits.
- `+-` replaces the whole target. A replacement message keeps none of the old fields.
- `-.` subtracts a number, or deletes the target when given no operand.

Keep the collection marker when appending or replacing: `()` for dicts, `(())` for arrays and manyofs, and `("")` for nests.
For example, `((+. items) (()) value)` appends one `"value"` string to an `items` array.
