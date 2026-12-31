"""Parse condensed substituent labels such as PEt2, P(i-Pr)2, CH2OMe or Et2N.

A label is read from its attachment atom outward: each element bonds to the most recent
atom that still has free valence, H and numerals follow the atom they belong to, and
abbreviations or parenthesized units with a count are attached as substituents. Labels
written toward the left (Et2P, H2N, MeO, (iPr)2P) are read in reverse. The result is a
SMILES string whose first atom is the attachment atom.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Abbreviations beyond the functional-group table; Bz follows the ACS meaning (benzoyl).
EXTRA_ABBREVIATIONS = {
    "Pr": "CCC", "n-Pr": "CCC", "i-Pr": "C(C)C", "Bu": "CCCC", "n-Bu": "CCCC",
    "i-Bu": "CC(C)C", "s-Bu": "C(C)CC", "sec-Bu": "C(C)CC", "t-Bu": "C(C)(C)C",
    "tert-Bu": "C(C)(C)C", "Cy": "C1CCCCC1", "Bz": "C(=O)c1ccccc1", "Piv": "C(=O)C(C)(C)C",
    "Mes": "c1c(C)cc(C)cc1C", "Tol": "c1ccc(C)cc1", "Dipp": "c1c(C(C)C)cccc1C(C)C",
    "Ad": "C12CC3CC(CC(C3)C1)C2", "Tf": "S(=O)(=O)C(F)(F)F", "OTf": "OS(=O)(=O)C(F)(F)F",
    "TES": "[Si](CC)(CC)CC", "TBS": "[Si](C)(C)C(C)(C)C", "TBDMS": "[Si](C)(C)C(C)(C)C",
    "TIPS": "[Si](C(C)C)(C(C)C)C(C)C", "TBDPS": "[Si](c1ccccc1)(c1ccccc1)C(C)(C)C",
    "PMB": "Cc1ccc(OC)cc1", "Tr": "C(c1ccccc1)(c1ccccc1)c1ccccc1",
    "Trt": "C(c1ccccc1)(c1ccccc1)c1ccccc1", "Bpin": "B1OC(C)(C)C(C)(C)O1",
}

_VALENCES = {
    "H": (1,), "Li": (1,), "Na": (1,), "K": (1,), "B": (3,), "C": (4,), "N": (3,),
    "O": (2,), "F": (1,), "Mg": (2,), "Al": (3,), "Si": (4,), "P": (3, 5), "S": (2, 4, 6),
    "Cl": (1,), "Zn": (2,), "Ge": (4,), "As": (3, 5), "Se": (2, 4, 6), "Br": (1,),
    "Sn": (4,), "Sb": (3, 5), "Te": (2, 4, 6), "I": (1,), "Hg": (2,), "Pb": (4,),
}
_ORGANIC = {"B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
# Two-letter elements that are never split to admit an abbreviation such as iPr or tBu.
_FIRM_ELEMENTS = {"Si", "Se", "Sn", "Ge", "Cl", "Br", "Li", "Na", "Mg", "Zn", "Al", "Te",
                  "As", "Sb", "Hg", "Pb"}
_ALKYL = re.compile(r"C(\d+)H(\d+)")
_FORMULA_GROUPS = {"C6H5": "c1ccccc1", "C6H11": "C1CCCCC1", "C6F5": "c1c(F)c(F)c(F)c(F)c1F"}


@dataclass(frozen=True)
class CondensedGroup:
    smiles: str
    extra_bonds: int  # bonds the attachment atom may form beyond its first attachment


@dataclass
class _Node:
    symbol: str | None = None
    smiles: str | None = None
    hydrogens: int = 0
    used: int = 0
    children: list[tuple["_Node", int]] = field(default_factory=list)

    def capacity(self) -> int:
        return max(_VALENCES.get(self.symbol, (6,)))

    def standard_room(self) -> int:
        fitting = [v for v in _VALENCES.get(self.symbol, (6,)) if v >= self.used]
        return min(fitting) - self.used if fitting else 0


class _Fail(Exception):
    pass


def _tokenize(label: str, abbreviations: dict[str, str], elements) -> list:
    keys = sorted(abbreviations, key=len, reverse=True)

    def abbreviation_at(position: int) -> str | None:
        return next((key for key in keys if label.startswith(key, position)), None)

    tokens, position = [], 0
    while position < len(label):
        char = label[position]
        if char in "()=":
            tokens.append(char)
            position += 1
            continue
        if char.isdigit():
            digits = re.match(r"\d+", label[position:]).group()
            tokens.append(int(digits))
            position += len(digits)
            continue
        match = _ALKYL.match(label, position)
        if match:
            text = match.group()
            carbons, hydrogens = int(match.group(1)), int(match.group(2))
            smiles = _FORMULA_GROUPS.get(text)
            if smiles is None and hydrogens == 2 * carbons + 1:
                smiles = "C" * carbons
            if smiles is not None:
                tokens.append(("abbr", smiles))
                position += len(text)
                continue
        if label.startswith("C6F5", position):
            tokens.append(("abbr", _FORMULA_GROUPS["C6F5"]))
            position += 4
            continue
        key = abbreviation_at(position)
        if key is not None and key[0] == "O" and tokens and tokens[-1] in (
                ("atom", "C"), ("atom", "S"), ("atom", "Se")):
            key = None  # CO / SO followed by more text is an oxo group (COPh, SO2Ph).
        if key is not None:
            tokens.append(("abbr", abbreviations[key]))
            position += len(key)
            continue
        pair = label[position:position + 2]
        if (len(pair) == 2 and pair in elements and (
                pair in _FIRM_ELEMENTS or not (abbreviation_at(position + 1) or "")[:1].islower())):
            tokens.append(("atom", pair))
            position += 2
        elif char in elements:
            tokens.append(("H",) if char == "H" else ("atom", char))
            position += 1
        else:
            raise _Fail
    return tokens


def _units(tokens: list) -> list:
    """Group tokens into (kind, value, count) units with nested parentheses."""
    stack: list[list] = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise _Fail
            inner = stack.pop()
            if not inner:
                raise _Fail
            stack[-1].append(["group", inner, 1])
        elif token == "=":
            stack[-1].append(["=", None, 1])
        elif isinstance(token, int):
            if not stack[-1] or stack[-1][-1][0] == "=" or token < 1:
                raise _Fail
            stack[-1][-1][2] = token
        else:
            stack[-1].append([token[0], token[1] if len(token) > 1 else None, 1])
    if len(stack) != 1:
        raise _Fail
    return stack[0]


def _attach(parent: _Node, child: _Node, order: int = 1) -> None:
    if parent.used + order > parent.capacity():
        raise _Fail
    parent.children.append((child, order))
    parent.used += order
    child.used += order


def _build(units: list) -> tuple[_Node, _Node | None]:
    """Return the root and the open tail atom of a unit sequence (root already attached)."""
    root: _Node | None = None
    stack: list[_Node] = []
    last_atom: _Node | None = None
    order = 1

    def current() -> _Node:
        while stack and stack[-1].used >= stack[-1].capacity():
            stack.pop()
        if not stack:
            raise _Fail
        return stack[-1]

    for kind, value, count in units:
        if kind == "=":
            order = 2
            continue
        if kind == "H":
            if last_atom is None:
                raise _Fail
            last_atom.hydrogens += count
            last_atom.used += count
            if last_atom.used > last_atom.capacity():
                raise _Fail
            continue
        if root is None:
            if kind != "atom" or count != 1:
                raise _Fail
            root = last_atom = _Node(value, used=1)
            stack.append(root)
            continue
        parent = current()
        if kind == "oxo":
            target = last_atom if last_atom is not None else parent
            for _ in range(count):
                if target.capacity() - target.used >= 2:
                    _attach(target, _Node("O"), 2)
                else:
                    _attach(target, _Node("O"))
            continue
        if kind == "atom":
            for _ in range(count):
                child = _Node(value)
                _attach(parent, child, order)
                if count == 1 and child.used < child.capacity():
                    stack.append(child)
                    last_atom = child
        elif kind == "abbr":
            for _ in range(count):
                _attach(parent, _Node(smiles=value))
        else:
            inner = value
            if all(unit[0] == "abbr" for unit in inner):
                for _ in range(count):
                    for unit in inner:
                        for _ in range(unit[2]):
                            _attach(parent, _Node(smiles=unit[1]))
            elif len(inner) == 1 and inner[0][0] == "atom" and inner[0][1] in ("O", "S") \
                    and inner[0][2] == 1:
                for _ in range(count):
                    _attach(parent, _Node(inner[0][1]), 2)
            else:
                copies = [_build(inner) for _ in range(count)]
                if copies[0][1] is not None and copies[0][1].standard_room() > 0:
                    # Repeating chain unit such as (CH2)3: link copies head to tail.
                    tail = parent
                    for sub_root, sub_tail in copies:
                        sub_root.used -= 1
                        _attach(tail, sub_root)
                        tail = sub_tail
                    stack.append(tail)
                    last_atom = tail
                else:
                    for sub_root, _ in copies:
                        sub_root.used -= 1
                        _attach(parent, sub_root)
        order = 1
    if root is None:
        raise _Fail
    tail = next((node for node in reversed(stack) if node.standard_room() > 0), None)
    return root, tail


def _mark_oxo(units: list) -> list:
    """Read CO, CHO, CO2R, SO2R and SO3R as oxo groups on the preceding atom."""
    marked, previous, hydrogens = [], None, 0
    for kind, value, count in units:
        if kind == "group":
            value = _mark_oxo(value)
        if kind == "atom" and value == "O" and previous == "C" and hydrogens <= 1 \
                and count in (1, 2):
            marked.append(["oxo", None, 1])
            if count == 2:
                marked.append(["atom", "O", 1])
            previous, hydrogens = ("O" if count == 2 else "C"), 0
            continue
        if kind == "atom" and value == "O" and previous in ("S", "Se") and count in (1, 2, 3):
            marked.append(["oxo", None, min(count, 2)])
            if count == 3:
                marked.append(["atom", "O", 1])
            previous = "O" if count == 3 else None
            continue
        marked.append([kind, value, count])
        if kind == "H":
            hydrogens += count
        else:
            previous = value if kind == "atom" and count == 1 else None
            hydrogens = 0
    return marked


def _smiles(node: _Node) -> str:
    if node.smiles is not None:
        return node.smiles
    if node.symbol in _ORGANIC and node.used == min(_VALENCES[node.symbol]) or (
            not node.hydrogens and node.symbol in _ORGANIC
            and node.used in _VALENCES[node.symbol]):
        text = node.symbol
    elif node.hydrogens:
        text = f"[{node.symbol}H{node.hydrogens if node.hydrogens > 1 else ''}]"
    else:
        text = f"[{node.symbol}]"
    parts = [("=" if order == 2 else "#" if order == 3 else "") + _smiles(child)
             for child, order in node.children]
    return text + "".join(f"({part})" for part in parts[:-1]) + (parts[-1] if parts else "")


def parse_condensed_label(
    label: str, groups: dict[str, str], elements,
) -> CondensedGroup | None:
    """Return the structure of a condensed label, or None if it cannot be read."""
    if not label or len(label) > 40:
        return None
    abbreviations = {**groups, **EXTRA_ABBREVIATIONS}
    try:
        tokens = _tokenize(label, abbreviations, elements)
        units = _units(tokens)
    except _Fail:
        return None
    if len(tokens) == 1 and tokens[0][0] == "abbr":
        return CondensedGroup(tokens[0][1], 0)
    forward = units
    if units and units[0][0] == "group":
        forward = units[0][1] * units[0][2] + units[1:]
    attempts = [forward, list(reversed(units))]
    for candidate in attempts:
        try:
            root, _ = _build(_mark_oxo(candidate))
        except _Fail:
            continue
        root_room = root.standard_room()
        return CondensedGroup(_smiles(root), root_room)
    return None
