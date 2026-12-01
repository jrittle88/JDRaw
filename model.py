from __future__ import annotations

import re
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, isfinite, pi, radians, sin, tan


def snap_bond_angle(angle: float) -> float:
    increment = pi / 12
    return round(angle / increment) * increment


COLORS = {
    "black": "#111111",
    "red": "#d43d45",
    "green": "#198754",
    "blue": "#2673c9",
    "orange": "#e67e22",
    "magenta": "#c02db5",
    "gray-60": "#404040",
    "gray-120": "#808080",
    "gray-180": "#bfbfbf",
}


def is_valid_color(color: str) -> bool:
    return isinstance(color, str) and (
        color in COLORS or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is not None
    )


def color_hex(color: str) -> str:
    if color in COLORS:
        return COLORS[color]
    if is_valid_color(color):
        return color
    raise ValueError(f"Unknown color: {color}")


def cmyk_to_rgb_hex(cyan: float, magenta: float, yellow: float, black: float) -> str:
    if any(not isfinite(value) or not 0 <= value <= 100
           for value in (cyan, magenta, yellow, black)):
        raise ValueError("CMYK values must be between 0 and 100 percent")
    channels = (
        round(255 * (1 - ink / 100) * (1 - black / 100))
        for ink in (cyan, magenta, yellow)
    )
    return "#" + "".join(f"{channel:02x}" for channel in channels)

ELEMENT_SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al",
    "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
    "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

# Each SMILES starts at the atom through which the group attaches.
FUNCTIONAL_GROUPS = {
    "Me": ("methyl", "C"),
    "Et": ("ethyl", "CC"),
    "nPr": ("n-propyl", "CCC"),
    "iPr": ("isopropyl", "C(C)C"),
    "nBu": ("n-butyl", "CCCC"),
    "iBu": ("isobutyl", "CC(C)C"),
    "sBu": ("sec-butyl", "C(C)CC"),
    "tBu": ("tert-butyl", "C(C)(C)C"),
    "Ph": ("phenyl", "c1ccccc1"),
    "Bn": ("benzyl", "Cc1ccccc1"),
    "OH": ("hydroxyl", "O"),
    "OMe": ("methoxy", "OC"),
    "OEt": ("ethoxy", "OCC"),
    "OPh": ("phenoxy", "Oc1ccccc1"),
    "OtBu": ("tert-butoxy", "OC(C)(C)C"),
    "OBn": ("benzyloxy", "OCc1ccccc1"),
    "NH2": ("amino", "N"),
    "NHMe": ("methylamino", "NC"),
    "NMe2": ("dimethylamino", "N(C)C"),
    "NHBoc": ("tert-butoxycarbonylamino", "NC(=O)OC(C)(C)C"),
    "NHTs": ("tosylamino", "NS(=O)(=O)c1ccc(C)cc1"),
    "SH": ("thiol", "S"),
    "SMe": ("methylthio", "SC"),
    "Ac": ("acetyl", "C(C)=O"),
    "COMe": ("acetyl", "C(C)=O"),
    "CHO": ("formyl", "C=O"),
    "CH2OH": ("hydroxymethyl", "CO"),
    "CONH2": ("carbamoyl", "C(=O)N"),
    "COOH": ("carboxyl", "C(=O)O"),
    "CO2H": ("carboxyl", "C(=O)O"),
    "CO2Me": ("methoxycarbonyl", "C(=O)OC"),
    "CO2Et": ("ethoxycarbonyl", "C(=O)OCC"),
    "CO2tBu": ("tert-butoxycarbonyl", "C(=O)OC(C)(C)C"),
    "CO2Bn": ("benzyloxycarbonyl", "C(=O)OCc1ccccc1"),
    "OAc": ("acetoxy", "OC(C)=O"),
    "Boc": ("tert-butoxycarbonyl", "C(=O)OC(C)(C)C"),
    "Cbz": ("benzyloxycarbonyl", "C(=O)OCc1ccccc1"),
    "Ts": ("tosyl", "S(=O)(=O)c1ccc(C)cc1"),
    "Ms": ("mesyl", "S(=O)(=O)C"),
    "OTs": ("tosyloxy", "OS(=O)(=O)c1ccc(C)cc1"),
    "OMs": ("mesyloxy", "OS(=O)(=O)C"),
    "TMS": ("trimethylsilyl", "[Si](C)(C)C"),
    "CF3": ("trifluoromethyl", "C(F)(F)F"),
    "CN": ("cyano", "C#N"),
    "NO2": ("nitro", "[N+](=O)[O-]"),
}


@dataclass
class Atom:
    symbol: str
    x: float
    y: float
    color: str = "black"
    formal_charge: int = 0
    lone_pairs: int = 0
    radical_electrons: int = 0
    explicit_hydrogens: int = 0
    chirality: str | None = None
    charge_offset: tuple[float, float] | None = None
    lone_pair_offset: tuple[float, float] | None = None
    radical_offset: tuple[float, float] | None = None
    z: float = 0.0
    label_kind: str = "element"
    charge_rotation: float = 0.0
    lone_pair_rotation: float = 0.0
    radical_rotation: float = 0.0
    show_label: bool = False
    label_scale: float = 1.0
    charge_scale: float = 1.0
    lone_pair_scale: float = 1.0
    radical_scale: float = 1.0
    layer: int = 0
    charge_layer: int = 0
    lone_pair_layer: int = 0
    radical_layer: int = 0
    font_family: str = "Sans"
    font_size: float = 0.0  # 0 selects the default label size
    font_bold: bool = True
    font_italic: bool = False
    font_underline: bool = False
    show_vertex: bool = False
    hydrogen_reduction: int = 0


@dataclass
class Bond:
    first: int
    second: int
    order: int = 1
    color: str = "black"
    stereo: str = "plain"
    width: float = 0.0
    layer: int = 0
    # A dashed partial bond drawn in addition to the ``order`` solid lines, so
    # order 1 gives a 1.5 bond and order 2 gives a 2.5 bond.
    partial: bool = False


@dataclass
class BracketAnnotation:
    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "black"
    rotation: float = 0.0
    kind: str = "square-pair"
    size_scale: float = 1.0
    layer: int = 0


BRACKET_KINDS = (
    "square-pair", "square-left", "square-right",
    "curly-pair", "curly-left", "curly-right",
    "parentheses", "dagger", "double-dagger",
)


def bracket_paths(bracket: BracketAnnotation) -> list[list[tuple[float, float]]]:
    """Return local-coordinate polylines for drawing and hit-testing a bracket."""
    left, right = sorted((bracket.x1, bracket.x2))
    top, bottom = sorted((bracket.y1, bracket.y2))
    width, height = right - left, bottom - top
    arm = min(width * 0.2, 18 * bracket.size_scale)
    kind = bracket.kind
    if kind in ("dagger", "double-dagger"):
        x = (left + right) / 2
        half = min(width / 2, height * 0.28)
        paths = [[(x, top), (x, bottom)],
                 [(x - half, top + height * 0.3), (x + half, top + height * 0.3)]]
        if kind == "double-dagger":
            paths.append([(x - half, top + height * 0.7),
                          (x + half, top + height * 0.7)])
        return paths

    def side(x: float, direction: int) -> list[tuple[float, float]]:
        if kind.startswith("square"):
            return [(x + direction * arm, top), (x, top),
                    (x, bottom), (x + direction * arm, bottom)]
        if kind.startswith("curly"):
            middle = (top + bottom) / 2
            inner = x + direction * arm
            curves = (
                ((inner, top), (x, top), (inner, middle), (x, middle)),
                ((x, middle), (inner, middle), (x, bottom), (inner, bottom)),
            )
            points = []
            for p0, p1, p2, p3 in curves:
                for step in range(21):
                    t = step / 20
                    points.append(tuple(
                        (1 - t) ** 3 * p0[i] + 3 * (1 - t) ** 2 * t * p1[i]
                        + 3 * (1 - t) * t ** 2 * p2[i] + t ** 3 * p3[i]
                        for i in range(2)
                    ))
            return points
        return [
            (x + direction * arm * ((2 * step / 40 - 1) ** 2),
             top + height * step / 40)
            for step in range(41)
        ]

    paths = []
    if kind in ("square-pair", "square-left", "curly-pair", "curly-left", "parentheses"):
        paths.append(side(left, 1))
    if kind in ("square-pair", "square-right", "curly-pair", "curly-right", "parentheses"):
        paths.append(side(right, -1))
    return paths


@dataclass
class FreeformStroke:
    points: list[tuple[float, float]]
    color: str = "black"
    width: float = 2.4
    layer: int = 0


@dataclass
class AromaticCycle:
    atom_indices: tuple[int, ...]
    style: str = "circle"


@dataclass(frozen=True)
class RingTemplate:
    label: str
    atom_symbols: tuple[str, ...]
    bond_orders: tuple[int, ...]
    formal_charges: tuple[int, ...] = ()
    lone_pairs: tuple[int, ...] = ()
    explicit_hydrogens: tuple[int, ...] = ()
    layout: tuple[tuple[float, float], ...] = ()
    extra_bonds: tuple[tuple[int, int, int], ...] = ()
    cycles: tuple[tuple[int, ...], ...] = ()
    substituent_only: bool = False

    def rotated(self, start: int) -> RingTemplate:
        count = len(self.atom_symbols)
        indices = tuple((start + offset) % count for offset in range(count))
        new_indices = {old: new for new, old in enumerate(indices)}
        return RingTemplate(
            self.label,
            tuple(self.atom_symbols[index] for index in indices),
            tuple(self.bond_orders[index] for index in indices),
            tuple(self.formal_charges[index] for index in indices)
            if self.formal_charges
            else (),
            tuple(self.lone_pairs[index] for index in indices)
            if self.lone_pairs
            else (),
            tuple(self.explicit_hydrogens[index] for index in indices)
            if self.explicit_hydrogens
            else (),
            tuple(self.layout[index] for index in indices) if self.layout else (),
            tuple(
                (new_indices[first], new_indices[second], order)
                for first, second, order in self.extra_bonds
            ),
            tuple(
                tuple(new_indices[index] for index in cycle)
                for cycle in self.cycles
            ),
            self.substituent_only,
        )


def _normalized_ring_layout(
    points: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    center_x = sum(x for x, _ in points) / len(points)
    center_y = sum(y for _, y in points) / len(points)
    centered = [(x - center_x, y - center_y) for x, y in points]
    first_bond_length = hypot(
        centered[0][0] - centered[1][0], centered[0][1] - centered[1][1]
    )
    return tuple((x / first_bond_length, y / first_bond_length) for x, y in centered)


_ADAMANTYL_LAYOUT = (
    (-0.325, 0.704),
    (-1.268, 0.977),
    (0.646, 0.957),
    (-0.325, -0.308),
    (-0.769, 0.103),
    (1.145, 0.103),
    (0.188, -1.141),
    (0.338, 0.41),
    (-0.789, -0.902),
    (1.159, -0.902),
)
# Atom 0 is the tertiary bridgehead (C1); every cage bond is an extra bond.
_ADAMANTYL_BONDS = (
    (0, 1, 1), (1, 4, 1), (0, 2, 1), (2, 5, 1), (0, 3, 1), (3, 6, 1),
    (4, 7, 1), (7, 5, 1), (4, 8, 1), (8, 6, 1), (5, 9, 1), (9, 6, 1),
)
_CHAIR_LAYOUT = _normalized_ring_layout(
    (
        (0.0, 1.0),
        (0.55, 0.0),
        (1.55, 0.3),
        (2.6, 0.0),
        (2.05, 1.0),
        (1.0, 0.65),
    )
)
_BOAT_LAYOUT = _normalized_ring_layout(
    (
        (-1.0, 0.0),
        (-0.5, 0.6),
        (0.5, 0.6),
        (1.0, 0.0),
        (0.5, 1.0),
        (-0.5, 1.0),
    )
)
_INDOLE_LAYOUT = _normalized_ring_layout(
    (
        (0.0, 0.0),
        (-0.8660254037844386, -0.5),
        (-1.7320508075688772, 0.0),
        (-1.7320508075688772, 1.0),
        (-0.8660254037844386, 1.5),
        (0.0, 1.0),
        (0.9510565162951535, 1.3090169943749475),
        (1.5388417685876268, 0.5),
        (0.9510565162951535, -0.30901699437494745),
    )
)

RING_TEMPLATES = {
    "cyclopropane": RingTemplate("Cyclopropane", ("C",) * 3, (1, 1, 1)),
    "cyclobutane": RingTemplate("Cyclobutane", ("C",) * 4, (1, 1, 1, 1)),
    "cyclopentane": RingTemplate("Cyclopentane", ("C",) * 5, (1, 1, 1, 1, 1)),
    "cyclohexane": RingTemplate("Cyclohexane", ("C",) * 6, (1, 1, 1, 1, 1, 1)),
    "cyclohexane-chair-a": RingTemplate(
        "Cyclohexane chair (A)", ("C",) * 6, (1, 1, 1, 1, 1, 1), layout=_CHAIR_LAYOUT
    ),
    "cyclohexane-chair-b": RingTemplate(
        "Cyclohexane chair (B, mirror)", ("C",) * 6, (1, 1, 1, 1, 1, 1),
        layout=tuple((-x, y) for x, y in _CHAIR_LAYOUT),
    ),
    "cyclohexane-boat": RingTemplate(
        "Cyclohexane boat", ("C",) * 6, (1, 1, 1, 1, 1, 1), layout=_BOAT_LAYOUT
    ),
    "adamantyl": RingTemplate(
        "Adamantyl (1-adamantyl)",
        ("C",) * 10,
        (0,) * 10,
        layout=_ADAMANTYL_LAYOUT,
        extra_bonds=_ADAMANTYL_BONDS,
        substituent_only=True,
    ),
    "cycloheptane": RingTemplate("Cycloheptane", ("C",) * 7, (1, 1, 1, 1, 1, 1, 1)),
    "cyclooctane": RingTemplate("Cyclooctane", ("C",) * 8, (1, 1, 1, 1, 1, 1, 1, 1)),
    "cyclohexene": RingTemplate("Cyclohexene", ("C",) * 6, (2, 1, 1, 1, 1, 1)),
    "cyclohexadiene": RingTemplate("Cyclohexadiene (1,3)", ("C",) * 6, (2, 1, 1, 2, 1, 1)),
    "cyclopentadiene": RingTemplate("Cyclopentadiene", ("C",) * 5, (2, 1, 2, 1, 1)),
    "cyclopentadienyl-anion": RingTemplate(
        "Cyclopentadienyl anion",
        ("C",) * 5,
        (1, 2, 1, 2, 1),
        (-1, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),
    ),
    "benzene": RingTemplate(
        "Benzene",
        ("C",) * 6,
        (2, 1, 2, 1, 2, 1),
        cycles=(tuple(range(6)),),
    ),
    "pyridine": RingTemplate(
        "Pyridine",
        ("N", "C", "C", "C", "C", "C"),
        (1, 2, 1, 2, 1, 2),
        cycles=(tuple(range(6)),),
    ),
    "pyrrole": RingTemplate(
        "Pyrrole",
        ("N", "C", "C", "C", "C"),
        (1, 2, 1, 2, 1),
        explicit_hydrogens=(1, 0, 0, 0, 0),
        cycles=(tuple(range(5)),),
    ),
    "indole": RingTemplate(
        "Indole",
        ("C", "C", "C", "C", "C", "C", "N", "C", "C"),
        (1, 2, 1, 2, 1, 1, 1, 2, 1),
        explicit_hydrogens=(0, 0, 0, 0, 0, 0, 1, 0, 0),
        layout=_INDOLE_LAYOUT,
        extra_bonds=((0, 5, 2),),
        cycles=((0, 1, 2, 3, 4, 5), (0, 8, 7, 6, 5)),
    ),
}


ATOM_ANNOTATION_DEFAULT_OFFSETS = {
    "charge": (19.0, -16.0),
    "lone_pairs": (-18.0, -16.0),
    "radical_electrons": (0.0, 19.0),
}


DEFAULT_BOND_WIDTH = 2.4
TEXT_ALIGNMENTS = ("left", "center", "right", "justify")
TEXT_LINE_SPACING = 1.25


@dataclass
class TextNote:
    text: str
    x: float
    y: float
    font_size: float = 16.0
    bold: bool = False
    italic: bool = False
    underline: bool = False
    rotation: float = 0.0
    script_spans: tuple[tuple[int, int, str], ...] = ()
    font_family: str = "Sans"
    align: str = "left"
    mirrored: bool = False
    layer: int = 0
    box_width: float = 0.0  # > 0 wraps the text inside a user-drawn text box


@dataclass
class ArrowAnnotation:
    x1: float
    y1: float
    x2: float
    y2: float
    kind: str
    curvature: float = 0.4
    color: str = "black"
    size_scale: float = 1.0
    mirrored: bool = False
    layer: int = 0


@dataclass
class OrbitalAnnotation:
    kind: str
    x: float
    y: float
    width: float = 72.0
    height: float = 54.0
    appearance: str = "black-white"
    rotation: float = 0.0
    phase_style: str = "shaded"
    layer: int = 0


State = tuple[
    list[Atom],
    list[Bond],
    list[TextNote],
    list[ArrowAnnotation],
    list[OrbitalAnnotation],
    list[BracketAnnotation],
    list[FreeformStroke],
    list[AromaticCycle],
    int | None,
    set[int],
]


class Molecule:
    def __init__(self) -> None:
        self.atoms: list[Atom] = []
        self.bonds: list[Bond] = []
        self.texts: list[TextNote] = []
        self.bond_width = DEFAULT_BOND_WIDTH
        self.default_vertex_dots = False
        self.arrows: list[ArrowAnnotation] = []
        self.orbitals: list[OrbitalAnnotation] = []
        self.brackets: list[BracketAnnotation] = []
        self.strokes: list[FreeformStroke] = []
        self.aromatic_cycles: list[AromaticCycle] = []
        self.selected: int | None = None
        self.selected_atoms: set[int] = set()
        self._history: list[State] = []
        self._history_index = -1
        self._save_history()

    def stacking_entries(self):
        """Yield drawable identities and their mutable layer fields."""
        for kind, collection in (
            ("orbital", self.orbitals), ("bond", self.bonds),
            ("arrow", self.arrows), ("bracket", self.brackets),
            ("stroke", self.strokes), ("atom", self.atoms),
            ("text", self.texts),
        ):
            for index, item in enumerate(collection):
                yield (kind, index), item, "layer"
        for index, atom in enumerate(self.atoms):
            for kind, field in (
                ("charge", "charge_layer"), ("lone_pairs", "lone_pair_layer"),
                ("radical_electrons", "radical_layer"),
            ):
                yield (kind, index), atom, field

    def stacking_layers(self) -> list[int]:
        return sorted({getattr(item, field) for _, item, field in self.stacking_entries()} | {0})

    def atom_components(self) -> list[int]:
        adjacency: list[list[int]] = [[] for _ in self.atoms]
        for bond in self.bonds:
            adjacency[bond.first].append(bond.second)
            adjacency[bond.second].append(bond.first)
        components = [-1] * len(self.atoms)
        for root in range(len(self.atoms)):
            if components[root] != -1:
                continue
            components[root] = root
            pending = [root]
            while pending:
                for neighbor in adjacency[pending.pop()]:
                    if components[neighbor] == -1:
                        components[neighbor] = root
                        pending.append(neighbor)
        return components

    def reorder_selection(
        self, atoms: set[int], bonds: set[int], objects: set[tuple[str, int]],
        *, front: bool,
    ) -> bool:
        selected = set(objects)
        selected.update(("atom", index) for index in atoms)
        selected.update((kind, index) for index in atoms
                        for kind in ("charge", "lone_pairs", "radical_electrons"))
        selected.update(("bond", index) for index, bond in enumerate(self.bonds)
                        if index in bonds or bond.first in atoms and bond.second in atoms)
        entries = list(self.stacking_entries())
        chosen = [(item, field) for key, item, field in entries if key in selected]
        others = [(item, field) for key, item, field in entries if key not in selected]
        if not chosen or not others:
            return False
        chosen_layers = sorted({getattr(item, field) for item, field in chosen})
        other_layers = [getattr(item, field) for item, field in others]
        if (front and min(chosen_layers) > max(other_layers)
            or not front and max(chosen_layers) < min(other_layers)):
            return False
        before = self.snapshot()
        # Compress existing layers around zero so repeated operations stay bounded.
        layers = self.stacking_layers()
        zero = layers.index(0)
        normalized = {layer: index - zero for index, layer in enumerate(layers)}
        for _, item, field in entries:
            setattr(item, field, normalized[getattr(item, field)])
        chosen_layers = sorted({getattr(item, field) for item, field in chosen})
        other_layers = [getattr(item, field) for item, field in others]
        base = max(0, *other_layers) + 1 if front else min(0, *other_layers) - len(chosen_layers)
        moved = {layer: base + index for index, layer in enumerate(chosen_layers)}
        for item, field in chosen:
            setattr(item, field, moved[getattr(item, field)])
        self.commit(before)
        return True

    def append_structure(self, structure: Molecule, x: float, y: float) -> None:
        if not structure.atoms:
            raise ValueError("Cannot add an empty structure")
        before = self.snapshot()
        start = len(self.atoms)
        center_x = (min(a.x for a in structure.atoms) + max(a.x for a in structure.atoms)) / 2
        center_y = (min(a.y for a in structure.atoms) + max(a.y for a in structure.atoms)) / 2
        self.atoms.extend(
            replace(atom, x=atom.x - center_x + x, y=atom.y - center_y + y)
            for atom in structure.atoms
        )
        self.bonds.extend(
            replace(bond, first=bond.first + start, second=bond.second + start)
            for bond in structure.bonds
        )
        self.aromatic_cycles.extend(
            replace(cycle, atom_indices=tuple(i + start for i in cycle.atom_indices))
            for cycle in structure.aromatic_cycles
        )
        self.clear_selection()
        self.commit(before)

    def snapshot(self) -> State:
        return (
            [
                Atom(
                    atom.symbol,
                    atom.x,
                    atom.y,
                    atom.color,
                    atom.formal_charge,
                    atom.lone_pairs,
                    atom.radical_electrons,
                    atom.explicit_hydrogens,
                    atom.chirality,
                    atom.charge_offset,
                    atom.lone_pair_offset,
                    atom.radical_offset,
                    atom.z,
                    atom.label_kind,
                    atom.charge_rotation,
                    atom.lone_pair_rotation,
                    atom.radical_rotation,
                    atom.show_label,
                    atom.label_scale,
                    atom.charge_scale,
                    atom.lone_pair_scale,
                    atom.radical_scale,
                    atom.layer,
                    atom.charge_layer,
                    atom.lone_pair_layer,
                    atom.radical_layer,
                    atom.font_family,
                    atom.font_size,
                    atom.font_bold,
                    atom.font_italic,
                    atom.font_underline,
                    atom.show_vertex,
                    atom.hydrogen_reduction,
                )
                for atom in self.atoms
            ],
            [
                replace(bond)
                for bond in self.bonds
            ],
            [
                replace(note)
                for note in self.texts
            ],
            [
                replace(arrow)
                for arrow in self.arrows
            ],
            [
                replace(orbital)
                for orbital in self.orbitals
            ],
            [
                replace(bracket)
                for bracket in self.brackets
            ],
            [
                replace(stroke, points=stroke.points.copy())
                for stroke in self.strokes
            ],
            [
                AromaticCycle(cycle.atom_indices, cycle.style)
                for cycle in self.aromatic_cycles
            ],
            self.selected,
            self.selected_atoms.copy(),
        )

    @staticmethod
    def _copy_state(state: State) -> State:
        (
            atoms,
            bonds,
            texts,
            arrows,
            orbitals,
            brackets,
            strokes,
            aromatic_cycles,
            selected,
            selected_atoms,
        ) = state
        return (
            [
                Atom(
                    atom.symbol,
                    atom.x,
                    atom.y,
                    atom.color,
                    atom.formal_charge,
                    atom.lone_pairs,
                    atom.radical_electrons,
                    atom.explicit_hydrogens,
                    atom.chirality,
                    atom.charge_offset,
                    atom.lone_pair_offset,
                    atom.radical_offset,
                    atom.z,
                    atom.label_kind,
                    atom.charge_rotation,
                    atom.lone_pair_rotation,
                    atom.radical_rotation,
                    atom.show_label,
                    atom.label_scale,
                    atom.charge_scale,
                    atom.lone_pair_scale,
                    atom.radical_scale,
                    atom.layer,
                    atom.charge_layer,
                    atom.lone_pair_layer,
                    atom.radical_layer,
                    atom.font_family,
                    atom.font_size,
                    atom.font_bold,
                    atom.font_italic,
                    atom.font_underline,
                    atom.show_vertex,
                    atom.hydrogen_reduction,
                )
                for atom in atoms
            ],
            [
                replace(bond)
                for bond in bonds
            ],
            [
                replace(note)
                for note in texts
            ],
            [
                replace(arrow)
                for arrow in arrows
            ],
            [
                replace(orbital)
                for orbital in orbitals
            ],
            [
                replace(bracket)
                for bracket in brackets
            ],
            [
                replace(stroke, points=stroke.points.copy())
                for stroke in strokes
            ],
            [
                AromaticCycle(cycle.atom_indices, cycle.style)
                for cycle in aromatic_cycles
            ],
            selected,
            selected_atoms.copy(),
        )

    def _restore(self, state: State) -> None:
        (
            atoms,
            bonds,
            texts,
            arrows,
            orbitals,
            brackets,
            strokes,
            aromatic_cycles,
            self.selected,
            self.selected_atoms,
        ) = state
        self.atoms = [
            Atom(
                atom.symbol,
                atom.x,
                atom.y,
                atom.color,
                atom.formal_charge,
                atom.lone_pairs,
                atom.radical_electrons,
                atom.explicit_hydrogens,
                atom.chirality,
                atom.charge_offset,
                atom.lone_pair_offset,
                atom.radical_offset,
                atom.z,
                atom.label_kind,
                atom.charge_rotation,
                atom.lone_pair_rotation,
                atom.radical_rotation,
                atom.show_label,
                atom.label_scale,
                atom.charge_scale,
                atom.lone_pair_scale,
                atom.radical_scale,
                atom.layer,
                atom.charge_layer,
                atom.lone_pair_layer,
                atom.radical_layer,
                atom.font_family,
                atom.font_size,
                atom.font_bold,
                atom.font_italic,
                atom.font_underline,
                atom.show_vertex,
                atom.hydrogen_reduction,
            )
            for atom in atoms
        ]
        self.bonds = [
            replace(bond)
            for bond in bonds
        ]
        self.texts = [
            replace(note)
            for note in texts
        ]
        self.arrows = [
            replace(arrow)
            for arrow in arrows
        ]
        self.orbitals = [
            replace(orbital)
            for orbital in orbitals
        ]
        self.brackets = [
            replace(bracket)
            for bracket in brackets
        ]
        self.strokes = [
            replace(stroke, points=stroke.points.copy())
            for stroke in strokes
        ]
        self.aromatic_cycles = [
            AromaticCycle(cycle.atom_indices, cycle.style)
            for cycle in aromatic_cycles
        ]
        self.selected_atoms = self.selected_atoms.copy()

    def _save_history(self) -> None:
        state = self.snapshot()
        if self._history_index >= 0 and state == self._history[self._history_index]:
            return
        self._history = self._history[: self._history_index + 1]
        self._history.append(state)
        self._history_index += 1

    def commit(self, before: State) -> None:
        current = self.snapshot()
        if current == before:
            return
        self._history = self._history[: self._history_index + 1]
        if self._history[self._history_index] != before:
            self._history.append(self._copy_state(before))
            self._history_index += 1
        self._history.append(current)
        self._history_index += 1

    def add_atom(self, symbol: str, x: float, y: float, color: str = "black") -> int:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        before = self.snapshot()
        self.atoms.append(Atom(symbol, x, y, color, show_vertex=self.default_vertex_dots))
        self.selected = len(self.atoms) - 1
        self.selected_atoms = {self.selected}
        self.commit(before)
        return self.selected

    def add_bond(
        self,
        first: int,
        second: int,
        order: int = 1,
        color: str | None = None,
        stereo: str = "plain",
        partial: bool = False,
    ) -> None:
        if first == second or not (0 <= first < len(self.atoms)) or not (
            0 <= second < len(self.atoms)
        ):
            return
        self._check_bond_style(order, stereo, partial)
        if color is not None and not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")

        before = self.snapshot()
        existing = next(
            (
                bond
                for bond in self.bonds
                if {bond.first, bond.second} == {first, second}
            ),
            None,
        )
        if existing is None:
            self.bonds.append(Bond(
                first, second, order, color or "black", stereo, partial=partial
            ))
        else:
            existing.order = order
            existing.stereo = stereo
            existing.partial = partial
            if color is not None:
                existing.color = color
        self.selected = second
        self.selected_atoms = {second}
        self.commit(before)

    def add_atom_and_bond(
        self,
        first: int,
        symbol: str,
        x: float,
        y: float,
        order: int = 1,
        color: str = "black",
        stereo: str = "plain",
        partial: bool = False,
    ) -> int:
        if not 0 <= first < len(self.atoms):
            raise IndexError("Starting atom does not exist")
        self._check_bond_style(order, stereo, partial)
        before = self.snapshot()
        second = len(self.atoms)
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        self.atoms.append(Atom(symbol, x, y, color, show_vertex=self.default_vertex_dots))
        self.bonds.append(Bond(first, second, order, color, stereo, partial=partial))
        self.selected = second
        self.selected_atoms = {second}
        self.commit(before)
        return second

    def average_bond_length(self, default: float = 42.0) -> float:
        lengths = [
            hypot(
                self.atoms[bond.first].x - self.atoms[bond.second].x,
                self.atoms[bond.first].y - self.atoms[bond.second].y,
            )
            for bond in self.bonds
        ]
        return sum(lengths) / len(lengths) if lengths else default

    def standardized_bond_endpoint(
        self,
        origin: tuple[float, float],
        target: tuple[float, float],
        start_atom: int | None = None,
    ) -> tuple[float, float]:
        if start_atom is not None:
            if not 0 <= start_atom < len(self.atoms):
                raise IndexError("Starting atom does not exist")
            origin = (self.atoms[start_atom].x, self.atoms[start_atom].y)

        length = self.average_bond_length()
        dx, dy = target[0] - origin[0], target[1] - origin[1]
        desired_angle = snap_bond_angle(
            atan2(dy, dx) if hypot(dx, dy) > 1e-9 else 0.0
        )

        return (
            origin[0] + length * cos(desired_angle),
            origin[1] + length * sin(desired_angle),
        )

    def add_ring(
        self,
        x: float,
        y: float,
        radius: float = 42.0,
        color: str = "black",
        template: str = "cyclohexane",
    ) -> None:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        if template not in RING_TEMPLATES:
            raise ValueError(f"Unknown ring template: {template}")
        before = self.snapshot()
        start = len(self.atoms)
        ring = RING_TEMPLATES[template]
        count = len(ring.atom_symbols)
        if ring.layout:
            positions = [(x + radius * px, y + radius * py) for px, py in ring.layout]
        else:
            circumradius = radius / (2 * sin(pi / count))
            positions = [
                (
                    x + circumradius * cos(-pi / 2 + index * 2 * pi / count),
                    y + circumradius * sin(-pi / 2 + index * 2 * pi / count),
                )
                for index in range(count)
            ]
        for index in range(count):
            self.atoms.append(
                self._ring_atom(ring, index, *positions[index], color)
            )
        self.bonds.extend(
            Bond(
                start + index,
                start + (index + 1) % count,
                ring.bond_orders[index],
                color,
            )
            for index in range(count)
            if ring.bond_orders[index]
        )
        self._add_ring_template_bonds(ring, range(start, start + count), color)
        self.selected = start
        self.selected_atoms = {start}
        self.commit(before)

    def _add_ring_template_bonds(
        self, ring: RingTemplate, vertices: range | list[int], color: str
    ) -> None:
        self.bonds.extend(
            Bond(vertices[first], vertices[second], order, color)
            for first, second, order in ring.extra_bonds
        )
        self.aromatic_cycles.extend(
            AromaticCycle(tuple(vertices[index] for index in cycle), "kekule")
            for cycle in ring.cycles
        )

    def add_benzene_at_atom(self, atom_index: int, color: str = "black") -> None:
        if not 0 <= atom_index < len(self.atoms):
            raise IndexError("Ring atom does not exist")
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        anchor = self.atoms[atom_index]
        if anchor.symbol != "C" or anchor.label_kind != "element":
            raise ValueError("A benzene ring must use a carbon atom.")
        if anchor.formal_charge or anchor.radical_electrons or anchor.lone_pairs:
            raise ValueError("Benzene requires an uncharged carbon without electron annotations.")
        adjacent = [
            bond for bond in self.bonds
            if atom_index in (bond.first, bond.second)
        ]
        used_valence = sum(
            bond.order + 0.5 * bond.partial for bond in adjacent
        ) + anchor.explicit_hydrogens
        if used_valence > 1:
            raise ValueError("This carbon cannot accept the bonds of a benzene ring.")

        self.add_ring_attached_to_atom(atom_index, "benzene", color)

    def add_cp_metal_fragment(
        self,
        x: float,
        y: float,
        metal: str = "Fe",
        radius: float = 42.0,
        color: str = "black",
    ) -> None:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        if not metal or not metal[0].isalpha():
            raise ValueError("Metal symbol must start with a letter")
        ring = RING_TEMPLATES["cyclopentadienyl-anion"]
        count = len(ring.atom_symbols)
        circumradius = radius / (2 * sin(pi / count))
        positions = [
            (
                x + circumradius * cos(-pi / 2 + index * 2 * pi / count),
                y + circumradius * sin(-pi / 2 + index * 2 * pi / count),
            )
            for index in range(count)
        ]
        before = self.snapshot()
        start = len(self.atoms)
        for index, (atom_x, atom_y) in enumerate(positions):
            self.atoms.append(
                Atom(
                    "C",
                    atom_x,
                    atom_y,
                    color,
                    formal_charge=-1 if index == 0 else 0,
                    lone_pairs=1 if index == 0 else 0,
                    show_vertex=self.default_vertex_dots,
                )
            )
        self.bonds.extend(
            Bond(
                start + index,
                start + (index + 1) % count,
                ring.bond_orders[index],
                color,
            )
            for index in range(count)
            if ring.bond_orders[index]
        )
        metal_index = len(self.atoms)
        self.atoms.append(Atom(
            metal, positions[0][0], positions[0][1] - radius, color,
            show_vertex=self.default_vertex_dots,
        ))
        self.bonds.append(Bond(start, metal_index, color=color))
        self.aromatic_cycles.append(
            AromaticCycle(tuple(range(start, start + count)))
        )
        self.selected = metal_index
        self.selected_atoms = {metal_index}
        self.commit(before)

    def add_ring_attached_to_atom(
        self, atom_index: int, template: str, color: str = "black"
    ) -> None:
        if not 0 <= atom_index < len(self.atoms):
            raise IndexError("Attachment atom does not exist")
        if template not in RING_TEMPLATES:
            raise ValueError(f"Unknown ring template: {template}")
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")

        ring = RING_TEMPLATES[template]
        anchor = self.atoms[atom_index]
        adjacent = [
            bond for bond in self.bonds if atom_index in (bond.first, bond.second)
        ]
        explicit_hydrogens = max(
            0, anchor.explicit_hydrogens - anchor.hydrogen_reduction
        )
        used_valence = (
            sum(bond.order + 0.5 * bond.partial for bond in adjacent)
            + explicit_hydrogens + anchor.radical_electrons
        )
        valence_limits = {
            ("C", 0): 4, ("C", 1): 3, ("C", -1): 3,
            ("N", 0): 3, ("N", 1): 4, ("N", -1): 2,
            ("O", 0): 2, ("O", 1): 3, ("O", -1): 1,
            ("H", 0): 1, ("F", 0): 1,
        }
        valence_limit = valence_limits.get((anchor.symbol, anchor.formal_charge))
        shared_root = None
        if not ring.substituent_only and anchor.label_kind == "element":
            for index, symbol in enumerate(ring.atom_symbols):
                ring_valence = (
                    ring.bond_orders[index - 1] + ring.bond_orders[index]
                    + sum(order for first, second, order in ring.extra_bonds
                          if index in (first, second))
                )
                template_hydrogens = (
                    ring.explicit_hydrogens[index] if ring.explicit_hydrogens else 0
                )
                if (
                    symbol == anchor.symbol
                    and anchor.formal_charge == (
                        ring.formal_charges[index] if ring.formal_charges else 0
                    )
                    and anchor.lone_pairs == (
                        ring.lone_pairs[index] if ring.lone_pairs else 0
                    )
                    and not anchor.radical_electrons
                    and (not template_hydrogens
                         or explicit_hydrogens == template_hydrogens)
                    and valence_limit is not None
                    and used_valence + ring_valence <= valence_limit
                ):
                    shared_root = index
                    break
        if shared_root is not None:
            self._add_ring_at_shared_atom(
                atom_index, ring.rotated(shared_root), adjacent, color
            )
            return
        if valence_limit is not None and used_valence + 1 > valence_limit:
            raise ValueError("This atom cannot accept another bond for the ring.")

        root = next(
            (
                index
                for index in range(len(ring.atom_symbols))
                if ring.atom_symbols[index] == "C"
                and (not ring.formal_charges or ring.formal_charges[index] == 0)
                and (
                    not ring.explicit_hydrogens
                    or ring.explicit_hydrogens[index] == 0
                )
            ),
            0,
        )
        ring = ring.rotated(root)
        neighbor_angles = sorted(
            atan2(
                self.atoms[bond.second if bond.first == atom_index else bond.first].y
                - anchor.y,
                self.atoms[bond.second if bond.first == atom_index else bond.first].x
                - anchor.x,
            )
            % (2 * pi)
            for bond in self.bonds
            if bond.first == atom_index or bond.second == atom_index
        )
        if neighbor_angles:
            if len(neighbor_angles) == 1:
                direction = (neighbor_angles[0] + pi) % (2 * pi)
            else:
                gaps = [
                    (
                        (neighbor_angles[(index + 1) % len(neighbor_angles)] - angle)
                        % (2 * pi),
                        angle,
                    )
                    for index, angle in enumerate(neighbor_angles)
                ]
                gap, start_angle = max(gaps)
                direction = (start_angle + gap / 2) % (2 * pi)
        else:
            direction = -pi / 2

        before = self.snapshot()
        start = len(self.atoms)
        count = len(ring.atom_symbols)
        bond_length = 42.0
        if ring.layout:
            local_first, local_second = ring.layout[:2]
            local_angle = (
                0.0
                if ring.substituent_only
                else atan2(
                    local_second[1] - local_first[1],
                    local_second[0] - local_first[0],
                )
            )
            rotation = direction + pi / 2 - local_angle
            cosine, sine = cos(rotation), sin(rotation)
            root_x = anchor.x + bond_length * cos(direction)
            root_y = anchor.y + bond_length * sin(direction)
            positions = [
                (
                    root_x
                    + bond_length
                    * ((px - local_first[0]) * cosine - (py - local_first[1]) * sine),
                    root_y
                    + bond_length
                    * ((px - local_first[0]) * sine + (py - local_first[1]) * cosine),
                )
                for px, py in ring.layout
            ]
        else:
            circumradius = bond_length / (2 * sin(pi / count))
            center_x = anchor.x + (bond_length + circumradius) * cos(direction)
            center_y = anchor.y + (bond_length + circumradius) * sin(direction)
            first_angle = direction + pi
            positions = [
                (
                    center_x + circumradius * cos(first_angle + index * 2 * pi / count),
                    center_y + circumradius * sin(first_angle + index * 2 * pi / count),
                )
                for index in range(count)
            ]
        for index in range(count):
            self.atoms.append(
                self._ring_atom(ring, index, *positions[index], color)
            )
        self.bonds.extend(
            Bond(
                start + index,
                start + (index + 1) % count,
                ring.bond_orders[index],
                color,
            )
            for index in range(count)
            if ring.bond_orders[index]
        )
        self.bonds.append(Bond(atom_index, start, color=color))
        self._add_ring_template_bonds(ring, range(start, start + count), color)
        self.selected = start
        self.selected_atoms = {start}
        self.commit(before)

    def _add_ring_at_shared_atom(
        self, atom_index: int, ring: RingTemplate, adjacent: list[Bond], color: str
    ) -> None:
        anchor = self.atoms[atom_index]
        length = 42.0
        direction = pi / 2
        if adjacent:
            neighbor_angles = []
            for bond in adjacent:
                neighbor = self.atoms[
                    bond.second if bond.first == atom_index else bond.first
                ]
                dx, dy = neighbor.x - anchor.x, neighbor.y - anchor.y
                if hypot(dx, dy) < 1e-9:
                    raise ValueError("A ring cannot use a zero-length attachment bond.")
                neighbor_angles.append(atan2(dy, dx) % (2 * pi))
            first = adjacent[0]
            neighbor = self.atoms[
                first.second if first.first == atom_index else first.first
            ]
            length = hypot(neighbor.x - anchor.x, neighbor.y - anchor.y)
            neighbor_angles.sort()
            if len(neighbor_angles) == 1:
                direction = neighbor_angles[0] + pi
            else:
                gaps = [
                    ((neighbor_angles[(i + 1) % len(neighbor_angles)] - angle)
                     % (2 * pi), angle)
                    for i, angle in enumerate(neighbor_angles)
                ]
                gap, start_angle = max(gaps)
                direction = start_angle + gap / 2

        count = len(ring.atom_symbols)
        if ring.layout:
            root_x, root_y = ring.layout[0]
            next_x, next_y = ring.layout[1]
            local_length = hypot(next_x - root_x, next_y - root_y)
            center_x = sum(x for x, _ in ring.layout) / count
            center_y = sum(y for _, y in ring.layout) / count
            rotation = direction - atan2(center_y - root_y, center_x - root_x)
            cosine, sine = cos(rotation), sin(rotation)
            scale = length / local_length
            positions = [
                (anchor.x + scale * ((x - root_x) * cosine - (y - root_y) * sine),
                 anchor.y + scale * ((x - root_x) * sine + (y - root_y) * cosine))
                for x, y in ring.layout
            ]
        else:
            radius = length / (2 * sin(pi / count))
            center_x = anchor.x + radius * cos(direction)
            center_y = anchor.y + radius * sin(direction)
            positions = [
                (center_x + radius * cos(direction + pi + i * 2 * pi / count),
                 center_y + radius * sin(direction + pi + i * 2 * pi / count))
                for i in range(count)
            ]

        before = self.snapshot()
        start = len(self.atoms)
        for index in range(1, count):
            self.atoms.append(self._ring_atom(ring, index, *positions[index], color))
        vertices = [atom_index, *range(start, start + count - 1)]
        self.bonds.extend(
            Bond(vertices[index], vertices[(index + 1) % count], order, color)
            for index, order in enumerate(ring.bond_orders) if order
        )
        self._add_ring_template_bonds(ring, vertices, color)
        self.select_atoms(set())
        self.commit(before)

    def add_ring_fused_to_bond(
        self,
        bond_index: int,
        template: str,
        color: str = "black",
        side_point: tuple[float, float] | None = None,
    ) -> None:
        if not 0 <= bond_index < len(self.bonds):
            raise IndexError("Attachment bond does not exist")
        if template not in RING_TEMPLATES:
            raise ValueError(f"Unknown ring template: {template}")
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")

        if RING_TEMPLATES[template].substituent_only:
            raise ValueError(
                f"{RING_TEMPLATES[template].label} can only be placed on empty canvas or attached to an atom"
            )
        bond = self.bonds[bond_index]
        if bond.order == 3:
            raise ValueError("A ring cannot be fused to a triple bond")
        first_index, second_index = bond.first, bond.second
        first, second = self.atoms[first_index], self.atoms[second_index]
        dx, dy = second.x - first.x, second.y - first.y
        length = hypot(dx, dy)
        if length == 0:
            raise ValueError("A ring cannot be fused to a zero-length bond")
        ring = RING_TEMPLATES[template]
        direct_edges = [
            index
            for index in range(len(ring.atom_symbols))
            if (
                ring.atom_symbols[index] == first.symbol
                and ring.atom_symbols[(index + 1) % len(ring.atom_symbols)]
                == second.symbol
            )
        ]
        reverse_edges = [
            index
            for index in range(len(ring.atom_symbols))
            if (
                ring.atom_symbols[index] == second.symbol
                and ring.atom_symbols[(index + 1) % len(ring.atom_symbols)]
                == first.symbol
            )
        ]
        direct_compatible = [
            index
            for index in direct_edges
            if ring.bond_orders[index] == bond.order
        ]
        reverse_compatible = [
            index
            for index in reverse_edges
            if ring.bond_orders[index] == bond.order
        ]
        reverse = False
        if direct_compatible:
            root = direct_compatible[0]
        elif reverse_compatible:
            root = reverse_compatible[0]
            reverse = True
        elif direct_edges:
            root = direct_edges[0]
        elif reverse_edges:
            root = reverse_edges[0]
            reverse = True
        else:
            raise ValueError(
                "The ring template does not match the elements at this bond."
            )
        if reverse:
            first_index, second_index = second_index, first_index
            first, second = second, first
            dx, dy = second.x - first.x, second.y - first.y
        ring = ring.rotated(root)
        if ring.bond_orders[0] != bond.order:
            ring = RingTemplate(
                ring.label,
                ring.atom_symbols,
                (bond.order, *ring.bond_orders[1:]),
                ring.formal_charges,
                ring.lone_pairs,
                ring.explicit_hydrogens,
                ring.layout,
                ring.extra_bonds,
                ring.cycles,
            )

        count = len(ring.atom_symbols)
        midpoint = ((first.x + second.x) / 2, (first.y + second.y) / 2)
        side = 0.0
        if side_point is not None:
            side = dx * (side_point[1] - midpoint[1]) - dy * (
                side_point[0] - midpoint[0]
            )
        if abs(side) < 1e-6:
            others = [
                atom
                for index, atom in enumerate(self.atoms)
                if index not in (first_index, second_index)
            ]
            if others:
                center_x = sum(atom.x for atom in others) / len(others)
                center_y = sum(atom.y for atom in others) / len(others)
                side = dx * (center_y - midpoint[1]) - dy * (
                    center_x - midpoint[0]
                )
        preferred_side = -1 if side > 0 else 1

        def overlap_score(candidate: list[tuple[float, float]]) -> float:
            clearance = length * 0.72
            score = 0.0
            for x, y in candidate[2:]:
                for index, atom in enumerate(self.atoms):
                    if index in (first_index, second_index):
                        continue
                    distance = hypot(x - atom.x, y - atom.y)
                    if distance < clearance:
                        score += (clearance - distance) ** 2
            return score

        def reflect_across_bond(
            candidate: list[tuple[float, float]],
        ) -> list[tuple[float, float]]:
            unit_x, unit_y = dx / length, dy / length
            reflected = candidate[:2]
            for x, y in candidate[2:]:
                relative_x, relative_y = x - first.x, y - first.y
                projection = relative_x * unit_x + relative_y * unit_y
                reflected.append(
                    (
                        first.x + 2 * projection * unit_x - relative_x,
                        first.y + 2 * projection * unit_y - relative_y,
                    )
                )
            return reflected

        if ring.layout:
            local_first, local_second = ring.layout[:2]
            local_dx = local_second[0] - local_first[0]
            local_dy = local_second[1] - local_first[1]
            local_length = hypot(local_dx, local_dy)
            scale = length / local_length
            rotation = atan2(dy, dx) - atan2(local_dy, local_dx)
            cosine, sine = cos(rotation), sin(rotation)
            positions = [
                (
                    first.x
                    + scale
                    * ((px - local_first[0]) * cosine - (py - local_first[1]) * sine),
                    first.y
                    + scale
                    * ((px - local_first[0]) * sine + (py - local_first[1]) * cosine),
                )
                for px, py in ring.layout
            ]
            added_center_x = sum(x for x, _ in positions[2:]) / (count - 2)
            added_center_y = sum(y for _, y in positions[2:]) / (count - 2)
            candidate_side = dx * (added_center_y - midpoint[1]) - dy * (
                added_center_x - midpoint[0]
            )
            if candidate_side * preferred_side < 0:
                positions = reflect_across_bond(positions)
            opposite_positions = reflect_across_bond(positions)
        else:
            circumradius = length / (2 * sin(pi / count))
            apothem = length / (2 * tan(pi / count))

            def fusion_positions(side_direction: int) -> list[tuple[float, float]]:
                center = (
                    midpoint[0] - side_direction * dy / length * apothem,
                    midpoint[1] + side_direction * dx / length * apothem,
                )
                first_angle = atan2(first.y - center[1], first.x - center[0])
                second_angle = atan2(second.y - center[1], second.x - center[0])
                step = 2 * pi / count
                if (second_angle - first_angle) % (2 * pi) > pi:
                    step = -step
                return [(first.x, first.y), (second.x, second.y)] + [
                    (
                        center[0] + circumradius * cos(first_angle + index * step),
                        center[1] + circumradius * sin(first_angle + index * step),
                    )
                    for index in range(2, count)
                ]

            positions = fusion_positions(preferred_side)
            opposite_positions = fusion_positions(-preferred_side)
        if overlap_score(opposite_positions) + 1e-6 < overlap_score(positions):
            positions = opposite_positions

        before = self.snapshot()
        start = len(self.atoms)
        for index in range(2, count):
            self.atoms.append(
                self._ring_atom(
                    ring, index, positions[index][0], positions[index][1], color
                )
            )
        bond.stereo = "plain"
        vertices = [first_index, second_index] + list(
            range(start, start + count - 2)
        )
        for index in range(1, count):
            self.bonds.append(
                Bond(
                    vertices[index],
                    vertices[(index + 1) % count],
                    ring.bond_orders[index],
                    color,
                )
            )
        self._add_ring_template_bonds(ring, vertices, color)
        self.selected = vertices[2] if count > 2 else first_index
        self.selected_atoms = {self.selected}
        self.commit(before)

    def _ring_atom(
        self, ring: RingTemplate, index: int, x: float, y: float, color: str
    ) -> Atom:
        return Atom(
            ring.atom_symbols[index],
            x,
            y,
            color,
            formal_charge=ring.formal_charges[index] if ring.formal_charges else 0,
            lone_pairs=ring.lone_pairs[index] if ring.lone_pairs else 0,
            explicit_hydrogens=(
                ring.explicit_hydrogens[index] if ring.explicit_hydrogens else 0
            ),
            show_vertex=self.default_vertex_dots,
        )

    def add_text(
        self,
        text: str,
        x: float,
        y: float,
        font_size: float = 16.0,
        bold: bool = False,
        italic: bool = False,
        underline: bool = False,
        script_spans: tuple[tuple[int, int, str], ...] = (),
        font_family: str = "Sans",
        align: str = "left",
        box_width: float = 0.0,
    ) -> None:
        text, script_spans = self._normalize_text_scripts(text, script_spans)
        if not text:
            return
        if not 0 <= box_width <= 100000:
            raise ValueError("Text box width must be between 0 and 100000")
        if not 1 <= font_size <= 1000:
            raise ValueError("Font size must be between 1 and 1000")
        if align not in TEXT_ALIGNMENTS:
            raise ValueError("Unknown text alignment")
        before = self.snapshot()
        self.texts.append(TextNote(
            text, x, y, font_size, bold, italic, underline,
            script_spans=script_spans, font_family=font_family, align=align,
            box_width=box_width,
        ))
        self.commit(before)

    def update_text(
        self,
        index: int,
        text: str,
        font_size: float,
        bold: bool,
        italic: bool,
        underline: bool,
        script_spans: tuple[tuple[int, int, str], ...] = (),
        font_family: str | None = None,
        align: str | None = None,
    ) -> None:
        if not 0 <= index < len(self.texts):
            return
        if align is not None and align not in TEXT_ALIGNMENTS:
            raise ValueError("Unknown text alignment")
        text, script_spans = self._normalize_text_scripts(text, script_spans)
        if not text:
            raise ValueError("Text label cannot be empty")
        if not 1 <= font_size <= 1000:
            raise ValueError("Font size must be between 1 and 1000")
        before = self.snapshot()
        note = self.texts[index]
        note.text = text
        note.font_size = font_size
        note.bold = bold
        note.italic = italic
        note.underline = underline
        note.script_spans = script_spans
        if font_family is not None:
            note.font_family = font_family
        if align is not None:
            note.align = align
        self.commit(before)

    def set_text_format(self, indices: set[int], **changes) -> bool:
        """Apply font_family, font_size, bold, italic, underline or align."""
        allowed = {"font_family", "font_size", "bold", "italic", "underline", "align"}
        if not changes or not set(changes) <= allowed:
            raise ValueError("Unknown text format")
        if "align" in changes and changes["align"] not in TEXT_ALIGNMENTS:
            raise ValueError("Unknown text alignment")
        if "font_size" in changes and not 6 <= changes["font_size"] <= 72:
            raise ValueError("Font size must be between 6 and 72")
        targets = [i for i in sorted(indices) if 0 <= i < len(self.texts)]
        if not targets:
            return False
        before = self.snapshot()
        for index in targets:
            for name, value in changes.items():
                setattr(self.texts[index], name, value)
        self.commit(before)
        return True

    def set_atom_format(self, indices: set[int], **changes) -> bool:
        """Apply font_family, font_size, bold, italic or underline to atom labels."""
        fields = {
            "font_family": "font_family", "font_size": "font_size",
            "bold": "font_bold", "italic": "font_italic", "underline": "font_underline",
        }
        ignored = {"align"}
        changes = {name: value for name, value in changes.items() if name not in ignored}
        if not changes or not set(changes) <= set(fields):
            raise ValueError("Unknown atom format")
        if "font_size" in changes and not 6 <= changes["font_size"] <= 72:
            raise ValueError("Font size must be between 6 and 72")
        if "font_family" in changes and not (
            changes["font_family"] and len(changes["font_family"]) <= 200
        ):
            raise ValueError("Font family must be a nonempty name")
        targets = [i for i in sorted(indices) if 0 <= i < len(self.atoms)]
        if not targets:
            return False
        before = self.snapshot()
        for index in targets:
            for name, value in changes.items():
                setattr(self.atoms[index], fields[name], value)
        self.commit(before)
        return self.snapshot() != before

    def set_vertex_dots(self, indices: set[int], enabled: bool) -> bool:
        if type(enabled) is not bool:
            raise ValueError("Vertex style must be a boolean")
        targets = [
            index for index in indices
            if 0 <= index < len(self.atoms) and self.atoms[index].show_vertex != enabled
        ]
        if not targets:
            return False
        before = self.snapshot()
        for index in targets:
            self.atoms[index].show_vertex = enabled
        self.commit(before)
        return True

    def set_bond_width(self, indices: set[int], width: float) -> bool:
        if not 0.5 <= width <= 12:
            raise ValueError("Bond line width must be between 0.5 and 12")
        targets = [i for i in sorted(indices) if 0 <= i < len(self.bonds)]
        if not targets:
            return False
        before = self.snapshot()
        for index in targets:
            self.bonds[index].width = width
        self.commit(before)
        return True

    def bond_line_width(self, index: int) -> float:
        return self.bonds[index].width or self.bond_width

    @staticmethod
    def text_box(note: TextNote) -> tuple[float, float, float]:
        """Approximate (width, top, bottom) of a text block around its first baseline."""
        lines = note.text.split("\n")
        width = max(len(line) for line in lines) * note.font_size * 0.65
        if note.box_width > 0:
            # Estimate the wrapped line count with a typical average glyph width.
            columns = max(1, int(note.box_width / (note.font_size * 0.55)))
            wrapped = 0
            for line in lines:
                count, current = 1, 0
                for word in line.split(" "):
                    needed = len(word) + (1 if current else 0)
                    if current and current + needed > columns:
                        count += 1
                        current = len(word)
                    else:
                        current += needed
                wrapped += count
            lines = [""] * wrapped
            width = note.box_width
        top = note.font_size * (1.15 if note.script_spans else 1)
        bottom = (max(4, note.font_size * 0.4) if note.script_spans else 4) + (
            (len(lines) - 1) * note.font_size * TEXT_LINE_SPACING
        )
        return width, top, bottom

    @staticmethod
    def _normalize_text_scripts(
        text: str, spans: tuple[tuple[int, int, str], ...]
    ) -> tuple[str, tuple[tuple[int, int, str], ...]]:
        previous_end = 0
        for start, end, style in spans:
            if (
                not 0 <= start < end <= len(text) or start < previous_end
                or style not in ("superscript", "subscript")
            ):
                raise ValueError("Text script ranges must be valid and non-overlapping.")
            previous_end = end
        left = len(text) - len(text.lstrip())
        right = len(text.rstrip())
        normalized = tuple(
            (max(start, left) - left, min(end, right) - left, style)
            for start, end, style in spans
            if max(start, left) < min(end, right)
        )
        return text.strip(), normalized

    def select_atoms(self, indices: set[int], primary: int | None = None) -> None:
        self.selected_atoms = {
            index for index in indices if 0 <= index < len(self.atoms)
        }
        self.selected = (
            primary if primary in self.selected_atoms else
            min(self.selected_atoms) if self.selected_atoms else None
        )

    def clear_selection(self) -> None:
        self.select_atoms(set())
        if self._history_index >= 0:
            self._history[self._history_index] = self.snapshot()

    def set_atom_color(self, indices: set[int], color: str) -> None:
        self.set_molecular_color(indices, set(), color)

    def set_bond_color(self, index: int, color: str) -> None:
        self.set_molecular_color(set(), {index}, color)

    def set_molecular_color(
        self, atoms: set[int], bonds: set[int], color: str
    ) -> None:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        valid_atoms = {index for index in atoms if 0 <= index < len(self.atoms)}
        valid_bonds = {index for index in bonds if 0 <= index < len(self.bonds)}
        if not valid_atoms and not valid_bonds:
            return
        before = self.snapshot()
        for index in valid_atoms:
            self.atoms[index].color = color
        for index in valid_bonds:
            self.bonds[index].color = color
        self.commit(before)

    def set_arrow_color(self, index: int, color: str) -> None:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        if not 0 <= index < len(self.arrows):
            return
        before = self.snapshot()
        self.arrows[index].color = color
        self.commit(before)

    @staticmethod
    def _check_bond_style(order: int, stereo: str, partial: bool) -> None:
        if order not in (1, 2, 3):
            raise ValueError("Bond order must be 1, 2, or 3")
        if stereo not in ("plain", "wedge", "hashed", "wavy"):
            raise ValueError("Bond stereo must be plain, wedge, hashed, or wavy")
        if stereo != "plain" and order != 1:
            raise ValueError("Stereo bonds must be single bonds")
        if partial and (order == 3 or stereo != "plain"):
            raise ValueError("A dashed partial bond requires a plain single or double bond")

    def set_bond_properties(
        self, index: int, order: int, stereo: str, partial: bool = False
    ) -> None:
        if not 0 <= index < len(self.bonds):
            raise IndexError("Bond does not exist")
        self._check_bond_style(order, stereo, partial)
        before = self.snapshot()
        self.bonds[index].order = order
        self.bonds[index].stereo = stereo
        self.bonds[index].partial = partial
        self.commit(before)

    def rotate_atoms(self, indices: set[int], axis: str, degrees: float) -> bool:
        selected = {index for index in indices if 0 <= index < len(self.atoms)}
        if not selected:
            return False
        if axis not in {"x", "y", "z"}:
            raise ValueError("Rotation axis must be x, y, or z")
        if not -360 <= degrees <= 360:
            raise ValueError("Rotation angle must be between -360 and 360 degrees")
        before = self.snapshot()
        angles = tuple(radians(degrees) if axis == name else 0.0 for name in "xyz")
        self.transform_atoms_3d(before[0], selected, *angles)
        self.commit(before)
        return self.snapshot() != before

    def transform_atoms_3d(
        self, source: list[Atom], indices: set[int],
        angle_x: float, angle_y: float, angle_z: float = 0.0,
    ) -> None:
        if not indices:
            return
        if angle_x == angle_y == angle_z == 0:
            for index in indices:
                atom, original = self.atoms[index], source[index]
                atom.x, atom.y, atom.z = original.x, original.y, original.z
            return
        center = tuple(
            sum(getattr(source[index], coordinate) for index in indices)
            / len(indices)
            for coordinate in ("x", "y", "z")
        )
        cx, sx = cos(angle_x), sin(angle_x)
        cy, sy = cos(angle_y), sin(angle_y)
        cz, sz = cos(angle_z), sin(angle_z)
        for index in indices:
            atom = self.atoms[index]
            original = source[index]
            x, y, z = original.x - center[0], original.y - center[1], original.z - center[2]
            y, z = y * cx - z * sx, y * sx + z * cx
            x, z = x * cy + z * sy, -x * sy + z * cy
            x, y = x * cz - y * sz, x * sz + y * cz
            atom.x, atom.y, atom.z = center[0] + x, center[1] + y, center[2] + z

    def add_orbital(
        self,
        kind: str,
        x: float,
        y: float,
        appearance: str = "black-white",
        phase_style: str | None = None,
    ) -> int:
        if kind not in {"s", "p", "d", "dz2"}:
            raise ValueError(f"Unknown orbital type: {kind}")
        if appearance not in {"black-white", "white-black"}:
            raise ValueError(f"Unknown orbital appearance: {appearance}")
        if phase_style is None:
            phase_style = "solid" if kind == "s" else "shaded"
        if phase_style not in {"solid", "shaded"}:
            raise ValueError(f"Unknown orbital phase style: {phase_style}")
        before = self.snapshot()
        size = 64.0 if kind == "s" else 72.0
        height = size if kind == "s" else 54.0
        self.orbitals.append(
            OrbitalAnnotation(
                kind, x, y, size, height, appearance, phase_style=phase_style
            )
        )
        self.commit(before)
        return len(self.orbitals) - 1

    def remove_orbital(self, index: int) -> None:
        if not 0 <= index < len(self.orbitals):
            return
        before = self.snapshot()
        self.orbitals.pop(index)
        self.commit(before)

    def set_orbital_geometry(
        self,
        index: int,
        x: float,
        y: float,
        width: float,
        height: float,
        commit: bool = True,
        rotation: float | None = None,
    ) -> None:
        if not 0 <= index < len(self.orbitals):
            raise IndexError("Orbital does not exist")
        if width < 16 or height < 16:
            raise ValueError("Orbital dimensions must be at least 16 canvas units")
        before = self.snapshot() if commit else None
        orbital = self.orbitals[index]
        if orbital.kind == "s":
            width = height = max(16.0, min(width, height))
        orbital.x, orbital.y = x, y
        orbital.width, orbital.height = width, height
        if rotation is not None:
            orbital.rotation = rotation
        if before is not None:
            self.commit(before)

    @staticmethod
    def _orbital_local_point(
        orbital: OrbitalAnnotation, x: float, y: float
    ) -> tuple[float, float]:
        angle = radians(orbital.rotation)
        dx, dy = x - orbital.x, y - orbital.y
        return (
            dx * cos(angle) + dy * sin(angle),
            -dx * sin(angle) + dy * cos(angle),
        )

    def nearest_orbital(self, x: float, y: float, padding: float = 8.0,
                        layer: int | None = None) -> int | None:
        for index in range(len(self.orbitals) - 1, -1, -1):
            orbital = self.orbitals[index]
            if layer is not None and orbital.layer != layer:
                continue
            local_x, local_y = self._orbital_local_point(orbital, x, y)
            if (
                abs(local_x) <= orbital.width / 2 + padding
                and abs(local_y) <= orbital.height / 2 + padding
            ):
                return index
        return None

    def orbital_resize_handle(
        self, index: int, x: float, y: float, radius: float = 12.0
    ) -> bool:
        if not 0 <= index < len(self.orbitals):
            return False
        orbital = self.orbitals[index]
        local_x, local_y = self._orbital_local_point(orbital, x, y)
        return hypot(
            local_x - orbital.width / 2,
            local_y - orbital.height / 2,
        ) <= radius

    def orbital_rotation_handle(
        self, index: int, x: float, y: float, radius: float = 12.0
    ) -> bool:
        if not 0 <= index < len(self.orbitals):
            return False
        orbital = self.orbitals[index]
        local_x, local_y = self._orbital_local_point(orbital, x, y)
        return hypot(
            local_x,
            local_y + orbital.height / 2 + 18,
        ) <= radius

    def nearest_orbital_rotation_handle(self, x: float, y: float) -> int | None:
        for index in range(len(self.orbitals) - 1, -1, -1):
            if self.orbital_rotation_handle(index, x, y):
                return index
        return None

    def nearest_bond(
        self, x: float, y: float, radius: float = 12.0, layer: int | None = None,
        components: list[int] | None = None,
    ) -> int | None:
        nearest = None
        nearest_distance = radius
        indices: range | list[int] = (
            range(len(self.bonds) - 1, -1, -1) if layer is not None else range(len(self.bonds))
        )
        if components is not None and layer is not None:
            indices = sorted(indices, key=lambda i: (components[self.bonds[i].first], i), reverse=True)
        for index in indices:
            bond = self.bonds[index]
            if layer is not None and bond.layer != layer:
                continue
            first, second = self.atoms[bond.first], self.atoms[bond.second]
            dx, dy = second.x - first.x, second.y - first.y
            length_squared = dx * dx + dy * dy
            if length_squared == 0:
                distance = hypot(first.x - x, first.y - y)
            else:
                projection = max(
                    0.0,
                    min(1.0, ((x - first.x) * dx + (y - first.y) * dy) / length_squared),
                )
                distance = hypot(first.x + projection * dx - x, first.y + projection * dy - y)
            if distance < nearest_distance:
                if layer is not None:
                    return index
                nearest = index
                nearest_distance = distance
        return nearest

    def nearest_arrow(self, x: float, y: float, radius: float = 12.0,
                      layer: int | None = None) -> int | None:
        nearest = None
        nearest_distance = radius
        for index in range(len(self.arrows) - 1, -1, -1):
            arrow = self.arrows[index]
            if layer is not None and arrow.layer != layer:
                continue
            points = [(arrow.x1, arrow.y1)]
            if arrow.kind == "curved":
                dx, dy = arrow.x2 - arrow.x1, arrow.y2 - arrow.y1
                length = hypot(dx, dy)
                if length:
                    nx, ny = -dy / length, dx / length
                    height = arrow.curvature * min(60 * arrow.size_scale, length * 0.45)
                    first_control = (
                        arrow.x1 + dx * 0.28 + nx * height,
                        arrow.y1 + dy * 0.28 + ny * height,
                    )
                    second_control = (
                        arrow.x2 - dx * 0.28 + nx * height,
                        arrow.y2 - dy * 0.28 + ny * height,
                    )
                    for step in range(1, 25):
                        t = step / 24
                        inverse = 1 - t
                        points.append((
                            inverse**3 * arrow.x1
                            + 3 * inverse**2 * t * first_control[0]
                            + 3 * inverse * t**2 * second_control[0]
                            + t**3 * arrow.x2,
                            inverse**3 * arrow.y1
                            + 3 * inverse**2 * t * first_control[1]
                            + 3 * inverse * t**2 * second_control[1]
                            + t**3 * arrow.y2,
                        ))
            else:
                points.append((arrow.x2, arrow.y2))
            distance = min(
                (
                    self._segment_distance(x, y, first, second)
                    for first, second in zip(points, points[1:])
                ),
                default=float("inf"),
            )
            if distance < nearest_distance:
                if layer is not None:
                    return index
                nearest = index
                nearest_distance = distance
        return nearest

    def nearest_text(self, x: float, y: float, radius: float = 18.0,
                     layer: int | None = None) -> int | None:
        nearest = None
        nearest_distance = radius
        indices = range(len(self.texts) - 1, -1, -1) if layer is not None else range(len(self.texts))
        for index in indices:
            note = self.texts[index]
            if layer is not None and note.layer != layer:
                continue
            distance = self._text_distance(note, x, y)
            if distance < nearest_distance:
                if layer is not None:
                    return index
                nearest = index
                nearest_distance = distance
        return nearest

    @staticmethod
    def _text_distance(note: TextNote, x: float, y: float) -> float:
        angle = radians(-note.rotation)
        dx, dy = x - note.x, y - note.y
        x = note.x + dx * cos(angle) - dy * sin(angle)
        y = note.y + dx * sin(angle) + dy * cos(angle)
        if note.mirrored:
            x = 2 * note.x - x
        width, top, bottom = Molecule.text_box(note)
        dx = max(note.x - x, 0, x - (note.x + width))
        dy = max(note.y - top - y, 0, y - (note.y + bottom))
        return hypot(dx, dy)

    def nearest_bracket(self, x: float, y: float, radius: float = 12.0,
                        layer: int | None = None) -> int | None:
        nearest = None
        indices = range(len(self.brackets) - 1, -1, -1) if layer is not None else range(len(self.brackets))
        for index in indices:
            bracket = self.brackets[index]
            if layer is not None and bracket.layer != layer:
                continue
            distance = self._bracket_distance(bracket, x, y)
            if distance < radius:
                if layer is not None:
                    return index
                nearest, radius = index, distance
        return nearest

    def _bracket_distance(self, bracket: BracketAnnotation, x: float, y: float) -> float:
        cx, cy = (bracket.x1 + bracket.x2) / 2, (bracket.y1 + bracket.y2) / 2
        angle = radians(-bracket.rotation)
        dx, dy = x - cx, y - cy
        local_x = cx + dx * cos(angle) - dy * sin(angle)
        local_y = cy + dx * sin(angle) + dy * cos(angle)
        return min(
            (self._segment_distance(local_x, local_y, first, second)
             for path in bracket_paths(bracket) for first, second in zip(path, path[1:])),
            default=float("inf"),
        )

    def nearest_stroke(self, x: float, y: float, radius: float = 12.0,
                       layer: int | None = None) -> int | None:
        nearest = None
        indices = range(len(self.strokes) - 1, -1, -1) if layer is not None else range(len(self.strokes))
        for index in indices:
            stroke = self.strokes[index]
            if layer is not None and stroke.layer != layer:
                continue
            distance = min(
                (self._segment_distance(x, y, a, b)
                 for a, b in zip(stroke.points, stroke.points[1:])),
                default=float("inf"),
            )
            if distance < radius:
                if layer is not None:
                    return index
                nearest, radius = index, distance
        return nearest

    def object_points(self, kind: str, index: int) -> list[tuple[float, float]]:
        def rotated(points, center, degrees):
            angle = radians(degrees)
            return [
                (center[0] + (x - center[0]) * cos(angle) - (y - center[1]) * sin(angle),
                 center[1] + (x - center[0]) * sin(angle) + (y - center[1]) * cos(angle))
                for x, y in points
            ]

        if kind == "text":
            note = self.texts[index]
            width, top, bottom = self.text_box(note)
            end_x = note.x + (-width if note.mirrored else width)
            return rotated(
                [(note.x, note.y - top), (end_x, note.y - top),
                 (end_x, note.y + bottom), (note.x, note.y + bottom)],
                (note.x, note.y), note.rotation,
            )
        if kind == "arrow":
            arrow = self.arrows[index]
            points = [(arrow.x1, arrow.y1), (arrow.x2, arrow.y2)]
            if arrow.kind == "curved":
                dx, dy = arrow.x2 - arrow.x1, arrow.y2 - arrow.y1
                length = hypot(dx, dy)
                if length:
                    height = arrow.curvature * min(60 * arrow.size_scale, length * 0.45) * 0.75
                    points.append(((arrow.x1 + arrow.x2) / 2 - dy / length * height,
                                   (arrow.y1 + arrow.y2) / 2 + dx / length * height))
            return points
        if kind == "bracket":
            bracket = self.brackets[index]
            center = ((bracket.x1 + bracket.x2) / 2, (bracket.y1 + bracket.y2) / 2)
            points = [point for path in bracket_paths(bracket) for point in path]
            return rotated(points, center, bracket.rotation)
        if kind == "stroke":
            return self.strokes[index].points.copy()
        if kind == "orbital":
            orbital = self.orbitals[index]
            return rotated(
                [(orbital.x + x * orbital.width / 2, orbital.y + y * orbital.height / 2)
                 for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1))],
                (orbital.x, orbital.y), orbital.rotation,
            )
        if kind in ATOM_ANNOTATION_DEFAULT_OFFSETS:
            x, y = self.atom_annotation_position(index, kind)
            atom = self.atoms[index]
            radius = {
                "charge": 13,
                "lone_pairs": max(5, atom.lone_pairs * 3),
                "radical_electrons": max(5, atom.radical_electrons * 3),
            }[kind]
            radius *= {
                "charge": atom.charge_scale, "lone_pairs": atom.lone_pair_scale,
                "radical_electrons": atom.radical_scale,
            }[kind]
            return [(x - radius, y - radius), (x + radius, y + radius)]
        raise ValueError(f"Unknown selectable object: {kind}")

    def transform_selection(
        self, source: Molecule, atoms: set[int], objects: set[tuple[str, int]],
        pivot: tuple[float, float], angle: float, offset: tuple[float, float],
    ) -> None:
        cosine, sine = cos(angle), sin(angle)
        degrees = angle * 180 / pi

        def transform(x, y):
            dx, dy = x - pivot[0], y - pivot[1]
            return (pivot[0] + dx * cosine - dy * sine + offset[0],
                    pivot[1] + dx * sine + dy * cosine + offset[1])

        annotation_fields = {
            "charge": ("charge_offset", "charge_rotation", "formal_charge"),
            "lone_pairs": ("lone_pair_offset", "lone_pair_rotation", "lone_pairs"),
            "radical_electrons": ("radical_offset", "radical_rotation", "radical_electrons"),
        }
        for index in atoms:
            original, atom = source.atoms[index], self.atoms[index]
            atom.x, atom.y = transform(original.x, original.y)
            for kind, (offset_field, rotation_field, value_field) in annotation_fields.items():
                if abs(angle) < 1e-12:
                    setattr(atom, offset_field, getattr(original, offset_field))
                    setattr(atom, rotation_field, getattr(original, rotation_field))
                    continue
                if getattr(original, value_field):
                    x, y = transform(*source.atom_annotation_position(index, kind))
                    setattr(atom, offset_field, (x - atom.x, y - atom.y))
                    setattr(atom, rotation_field, getattr(original, rotation_field) + degrees)
                elif getattr(original, offset_field) is not None:
                    dx, dy = getattr(original, offset_field)
                    setattr(atom, offset_field,
                            (dx * cosine - dy * sine, dx * sine + dy * cosine))

        for kind, index in objects:
            if kind in annotation_fields:
                if index in atoms:
                    continue
                original, atom = source.atoms[index], self.atoms[index]
                offset_field, rotation_field, _ = annotation_fields[kind]
                x, y = transform(*source.atom_annotation_position(index, kind))
                setattr(atom, offset_field, (x - atom.x, y - atom.y))
                setattr(atom, rotation_field, getattr(original, rotation_field) + degrees)
            elif kind == "text":
                original, note = source.texts[index], self.texts[index]
                note.x, note.y = transform(original.x, original.y)
                note.rotation = original.rotation + degrees
            elif kind == "arrow":
                original, arrow = source.arrows[index], self.arrows[index]
                arrow.x1, arrow.y1 = transform(original.x1, original.y1)
                arrow.x2, arrow.y2 = transform(original.x2, original.y2)
            elif kind == "bracket":
                original, bracket = source.brackets[index], self.brackets[index]
                cx, cy = (original.x1 + original.x2) / 2, (original.y1 + original.y2) / 2
                x, y = transform(cx, cy)
                bracket.x1, bracket.y1 = original.x1 + x - cx, original.y1 + y - cy
                bracket.x2, bracket.y2 = original.x2 + x - cx, original.y2 + y - cy
                bracket.rotation = original.rotation + degrees
            elif kind == "stroke":
                self.strokes[index].points = [
                    transform(x, y) for x, y in source.strokes[index].points
                ]
            elif kind == "orbital":
                original, orbital = source.orbitals[index], self.orbitals[index]
                orbital.x, orbital.y = transform(original.x, original.y)
                orbital.rotation = original.rotation + degrees
            else:
                raise ValueError(f"Unknown selectable object: {kind}")

    def invert_selection(
        self, atoms: set[int], objects: set[tuple[str, int]],
        pivot: tuple[float, float],
    ) -> bool:
        """Invert the selected drawing through its center in three dimensions."""
        if not atoms and not objects:
            return False
        before = self.snapshot()
        source = Molecule()
        source._restore(before)
        self.transform_selection(source, atoms, objects, pivot, pi, (0, 0))
        if atoms:
            center_z = sum(source.atoms[index].z for index in atoms) / len(atoms)
            for index in atoms:
                original, atom = source.atoms[index], self.atoms[index]
                atom.z = 2 * center_z - original.z
                if original.chirality and all(
                    (bond.second if bond.first == index else bond.first) in atoms
                    for bond in source.bonds if index in (bond.first, bond.second)
                ):
                    atom.chirality = "S" if original.chirality == "R" else "R"
            for index, bond in enumerate(source.bonds):
                if bond.first in atoms and bond.second in atoms:
                    self.bonds[index].stereo = {
                        "wedge": "hashed", "hashed": "wedge"
                    }.get(bond.stereo, bond.stereo)
        self.commit(before)
        return self.snapshot() != before

    def resize_or_flip_selection(
        self, atoms: set[int], objects: set[tuple[str, int]],
        pivot: tuple[float, float], scale: float = 1.0, flip: str | None = None,
        scale_formatting: bool = False,
    ) -> bool:
        """Scale uniformly or reflect a selection in the sketch plane."""
        if not isfinite(scale) or not 0.01 <= scale <= 100:
            raise ValueError("Scale must be between 1% and 10000%.")
        if flip not in (None, "horizontal", "vertical"):
            raise ValueError("Unknown flip direction.")
        if not atoms and not objects:
            return False
        for kind, index in objects:
            if kind == "text" and not 1 <= self.texts[index].font_size * scale <= 1000:
                raise ValueError("Scaling would make a text size smaller than 1 or larger than 1000.")
            if kind == "arrow" and not 0.01 <= self.arrows[index].size_scale * scale <= 100:
                raise ValueError("Scaling would make an arrow too small or too large.")
            if kind == "bracket" and not 0.01 <= self.brackets[index].size_scale * scale <= 100:
                raise ValueError("Scaling would make a bracket too small or too large.")
        annotation_scales = {
            "charge": "charge_scale", "lone_pairs": "lone_pair_scale",
            "radical_electrons": "radical_scale",
        }
        selected_bonds = [
            i for i, bond in enumerate(self.bonds)
            if bond.first in atoms and bond.second in atoms
        ]
        if scale_formatting:
            for index in atoms:
                atom = self.atoms[index]
                if any(not 0.01 <= getattr(atom, name) * scale <= 100 for name in (
                    "label_scale", *annotation_scales.values()
                )):
                    raise ValueError("Scaling would make an atom label or mark too small or too large.")
            for kind, index in objects:
                if kind in annotation_scales and index not in atoms:
                    size = getattr(self.atoms[index], annotation_scales[kind])
                    if not 0.01 <= size * scale <= 100:
                        raise ValueError("Scaling would make an atom mark too small or too large.")
            if any(not 0.005 <= self.bond_line_width(i) * scale <= 1200
                   for i in selected_bonds):
                raise ValueError("Scaling would make a bond line too thin or too thick.")

        before = self.snapshot()
        source = Molecule()
        source._restore(before)
        sx = -scale if flip == "horizontal" else scale
        sy = -scale if flip == "vertical" else scale

        def point(x: float, y: float) -> tuple[float, float]:
            return pivot[0] + (x - pivot[0]) * sx, pivot[1] + (y - pivot[1]) * sy

        def orientation(angle: float) -> float:
            if flip == "horizontal":
                return -angle
            if flip == "vertical":
                return 180 - angle
            return angle

        annotations = {
            "charge": ("charge_offset", "charge_rotation", "formal_charge"),
            "lone_pairs": ("lone_pair_offset", "lone_pair_rotation", "lone_pairs"),
            "radical_electrons": ("radical_offset", "radical_rotation", "radical_electrons"),
        }
        for index in atoms:
            original, atom = source.atoms[index], self.atoms[index]
            atom.x, atom.y = point(original.x, original.y)
            if scale_formatting:
                for name in ("label_scale", *annotation_scales.values()):
                    setattr(atom, name, getattr(original, name) * scale)
            for kind, (offset_field, rotation_field, value_field) in annotations.items():
                if getattr(original, value_field):
                    x, y = point(*source.atom_annotation_position(index, kind))
                    setattr(atom, offset_field, (x - atom.x, y - atom.y))
                    setattr(atom, rotation_field, orientation(getattr(original, rotation_field)))
                elif getattr(original, offset_field) is not None:
                    dx, dy = getattr(original, offset_field)
                    setattr(atom, offset_field, (dx * sx, dy * sy))
            if flip and original.chirality and all(
                (bond.second if bond.first == index else bond.first) in atoms
                for bond in source.bonds if index in (bond.first, bond.second)
            ):
                atom.chirality = "S" if original.chirality == "R" else "R"

        opposite_bracket = {
            "square-left": "square-right", "square-right": "square-left",
            "curly-left": "curly-right", "curly-right": "curly-left",
        }
        for kind, index in objects:
            if kind in annotations:
                if index in atoms:
                    continue
                original, atom = source.atoms[index], self.atoms[index]
                offset_field, rotation_field, _ = annotations[kind]
                x, y = point(*source.atom_annotation_position(index, kind))
                setattr(atom, offset_field, (x - atom.x, y - atom.y))
                setattr(atom, rotation_field, orientation(getattr(original, rotation_field)))
                if scale_formatting:
                    scale_field = annotation_scales[kind]
                    setattr(atom, scale_field, getattr(original, scale_field) * scale)
            elif kind == "text":
                original, note = source.texts[index], self.texts[index]
                note.x, note.y = point(original.x, original.y)
                note.font_size = original.font_size * scale
                note.box_width = original.box_width * scale
                note.rotation = orientation(original.rotation)
                note.mirrored = original.mirrored != bool(flip)
            elif kind == "arrow":
                original, arrow = source.arrows[index], self.arrows[index]
                arrow.x1, arrow.y1 = point(original.x1, original.y1)
                arrow.x2, arrow.y2 = point(original.x2, original.y2)
                arrow.size_scale = original.size_scale * scale
                if flip:
                    arrow.curvature = -original.curvature
                    arrow.mirrored = not original.mirrored
            elif kind == "bracket":
                original, bracket = source.brackets[index], self.brackets[index]
                cx, cy = (original.x1 + original.x2) / 2, (original.y1 + original.y2) / 2
                x, y = point(cx, cy)
                bracket.x1, bracket.y1 = x + (original.x1 - cx) * scale, y + (original.y1 - cy) * scale
                bracket.x2, bracket.y2 = x + (original.x2 - cx) * scale, y + (original.y2 - cy) * scale
                bracket.rotation = orientation(original.rotation)
                bracket.size_scale = original.size_scale * scale
                if flip:
                    bracket.kind = opposite_bracket.get(original.kind, original.kind)
            elif kind == "stroke":
                self.strokes[index].points = [point(x, y) for x, y in source.strokes[index].points]
            elif kind == "orbital":
                original, orbital = source.orbitals[index], self.orbitals[index]
                orbital.x, orbital.y = point(original.x, original.y)
                orbital.width, orbital.height = original.width * scale, original.height * scale
                orbital.rotation = orientation(original.rotation)
                if flip and original.kind in ("p", "d"):
                    orbital.appearance = (
                        "white-black" if original.appearance == "black-white" else "black-white"
                    )
            else:
                raise ValueError(f"Unknown selectable object: {kind}")
        if scale_formatting:
            for index in selected_bonds:
                self.bonds[index].width = self.bond_line_width(index) * scale
        self.commit(before)
        return self.snapshot() != before

    def add_arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        kind: str,
        curvature: float = 0.4,
    ) -> None:
        if kind not in {
            "reaction",
            "equilibrium",
            "biased-equilibrium",
            "resonance",
            "hypothetical",
            "retrosynthetic",
            "curved",
        }:
            raise ValueError(f"Unknown arrow type: {kind}")
        if not -1 <= curvature <= 1:
            raise ValueError("Arrow curvature must be between -1 and 1")
        if hypot(x2 - x1, y2 - y1) < 8:
            return
        before = self.snapshot()
        self.arrows.append(ArrowAnnotation(x1, y1, x2, y2, kind, curvature))
        self.commit(before)

    def add_bracket(
        self, x1: float, y1: float, x2: float, y2: float, color: str = "black",
        kind: str = "square-pair",
    ) -> None:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        if kind not in BRACKET_KINDS:
            raise ValueError(f"Unknown bracket kind: {kind}")
        if abs(x2 - x1) < 8 or abs(y2 - y1) < 8:
            return
        before = self.snapshot()
        self.brackets.append(BracketAnnotation(x1, y1, x2, y2, color, kind=kind))
        self.commit(before)

    def add_stroke(
        self,
        points: list[tuple[float, float]],
        color: str = "black",
        width: float = 2.4,
    ) -> None:
        if not is_valid_color(color):
            raise ValueError(f"Unknown color: {color}")
        if width <= 0:
            raise ValueError("Stroke width must be positive")
        if len(points) < 2:
            return
        before = self.snapshot()
        self.strokes.append(FreeformStroke(points.copy(), color, width))
        self.commit(before)

    @staticmethod
    def _segment_distance(
        x: float,
        y: float,
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        dx, dy = second[0] - first[0], second[1] - first[1]
        length_squared = dx * dx + dy * dy
        if length_squared == 0:
            return hypot(first[0] - x, first[1] - y)
        projection = max(
            0.0,
            min(1.0, ((x - first[0]) * dx + (y - first[1]) * dy) / length_squared),
        )
        return hypot(first[0] + projection * dx - x, first[1] + projection * dy - y)

    def remove_annotation_near(
        self, x: float, y: float, radius: float = 18.0
    ) -> bool:
        nearest: tuple[str, int, float] | None = None
        for index, note in enumerate(self.texts):
            distance = self._text_distance(note, x, y)
            if distance <= radius and (nearest is None or distance < nearest[2]):
                nearest = ("text", index, distance)
        for index, arrow in enumerate(self.arrows):
            dx, dy = arrow.x2 - arrow.x1, arrow.y2 - arrow.y1
            length_squared = dx * dx + dy * dy
            if length_squared == 0:
                distance = hypot(arrow.x1 - x, arrow.y1 - y)
            else:
                projection = max(
                    0.0,
                    min(1.0, ((x - arrow.x1) * dx + (y - arrow.y1) * dy) / length_squared),
                )
                distance = hypot(arrow.x1 + projection * dx - x, arrow.y1 + projection * dy - y)
            if distance <= radius and (nearest is None or distance < nearest[2]):
                nearest = ("arrow", index, distance)
        for index, bracket in enumerate(self.brackets):
            distance = self._bracket_distance(bracket, x, y)
            if distance <= radius and (nearest is None or distance < nearest[2]):
                nearest = ("bracket", index, distance)
        for index, stroke in enumerate(self.strokes):
            distance = min(
                (
                    self._segment_distance(x, y, first, second)
                    for first, second in zip(stroke.points, stroke.points[1:])
                ),
                default=float("inf"),
            )
            if distance <= radius and (nearest is None or distance < nearest[2]):
                nearest = ("stroke", index, distance)
        for index, orbital in enumerate(self.orbitals):
            dx = max(abs(orbital.x - x) - orbital.width / 2, 0)
            dy = max(abs(orbital.y - y) - orbital.height / 2, 0)
            distance = hypot(dx, dy)
            if distance <= radius and (nearest is None or distance < nearest[2]):
                nearest = ("orbital", index, distance)
        if nearest is None:
            return False

        before = self.snapshot()
        collection = {
            "text": self.texts,
            "arrow": self.arrows,
            "bracket": self.brackets,
            "stroke": self.strokes,
            "orbital": self.orbitals,
        }[nearest[0]]
        collection.pop(nearest[1])
        self.commit(before)
        return True

    def standardize_geometry(
        self, bond_length: float = 42.0, atoms: set[int] | None = None
    ) -> bool:
        """Re-lay out bonded atoms (all, or only ``atoms``) with ideal 2D geometry.

        Each connected group is depicted by RDKit, which handles fused, bridged and
        spiro rings, scaled to ``bond_length`` and rigidly placed (rotation,
        translation, and a reflection only when it fits clearly better) onto the
        group's original position. Atoms outside ``atoms`` never move.
        """
        from rdkit import Chem
        from rdkit.Chem import rdDepictor

        allowed = set(range(len(self.atoms))) if atoms is None else set(atoms)
        edges = [
            (bond.first, bond.second, bond.order)
            for bond in self.bonds
            if bond.first in allowed and bond.second in allowed
            and bond.first != bond.second
        ]
        if not edges:
            return False

        adjacency: dict[int, set[int]] = {}
        for first, second, _ in edges:
            adjacency.setdefault(first, set()).add(second)
            adjacency.setdefault(second, set()).add(first)
        before = self.snapshot()
        bond_types = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                      3: Chem.BondType.TRIPLE}
        seen: set[int] = set()
        for root in sorted(adjacency):
            if root in seen:
                continue
            group = [root]
            seen.add(root)
            for current in group:
                for other in sorted(adjacency[current]):
                    if other not in seen:
                        seen.add(other)
                        group.append(other)
            group.sort()
            local = {index: position for position, index in enumerate(group)}
            mol = Chem.RWMol()
            for _ in group:
                mol.AddAtom(Chem.Atom(0))
            for first, second, order in edges:
                if first in local:
                    mol.AddBond(local[first], local[second],
                                bond_types.get(order, Chem.BondType.SINGLE))
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
            rdDepictor.SetPreferCoordGen(False)
            rdDepictor.Compute2DCoords(mol, canonOrient=False)
            conformer = mol.GetConformer()
            scale = bond_length / 1.5
            fresh = [
                (conformer.GetAtomPosition(i).x * scale,
                 -conformer.GetAtomPosition(i).y * scale)
                for i in range(len(group))
            ]
            old = [(self.atoms[i].x, self.atoms[i].y) for i in group]
            for index, (x, y) in zip(group, self._fit_layout(fresh, old)):
                self.atoms[index].x, self.atoms[index].y = x, y
        self.commit(before)
        return self.snapshot() != before

    @staticmethod
    def _fit_layout(
        fresh: list[tuple[float, float]], old: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        count = len(fresh)
        fresh_cx = sum(x for x, _ in fresh) / count
        fresh_cy = sum(y for _, y in fresh) / count
        old_cx = sum(x for x, _ in old) / count
        old_cy = sum(y for _, y in old) / count

        def fit(points):
            # Best proper rotation about the centroids, in closed form.
            sin_sum = cos_sum = 0.0
            for (px, py), (ox, oy) in zip(points, old):
                ox, oy = ox - old_cx, oy - old_cy
                cos_sum += px * ox + py * oy
                sin_sum += px * oy - py * ox
            angle = atan2(sin_sum, cos_sum)
            c, s = cos(angle), sin(angle)
            placed = [
                (old_cx + px * c - py * s, old_cy + px * s + py * c)
                for px, py in points
            ]
            error = sum((x - ox) ** 2 + (y - oy) ** 2
                        for (x, y), (ox, oy) in zip(placed, old))
            return error, placed

        centered = [(x - fresh_cx, y - fresh_cy) for x, y in fresh]
        error, placed = fit(centered)
        mirrored_error, mirrored = fit([(x, -y) for x, y in centered])
        return mirrored if mirrored_error < 0.8 * error else placed

    def remove_atom(self, index: int) -> None:
        self.remove_atoms({index})

    def remove_atoms(self, indices: set[int], commit: bool = True) -> None:
        removed = {index for index in indices if 0 <= index < len(self.atoms)}
        if not removed:
            return
        before = self.snapshot()
        old_selected = self.selected
        old_selection = self.selected_atoms.copy()
        self.atoms = [
            atom for index, atom in enumerate(self.atoms) if index not in removed
        ]
        reindexed = {}
        next_index = 0
        for index in range(len(before[0])):
            if index not in removed:
                reindexed[index] = next_index
                next_index += 1
        self.bonds = [
            Bond(
                reindexed[bond.first],
                reindexed[bond.second],
                bond.order,
                bond.color,
                bond.stereo,
                bond.width,
                bond.layer,
                bond.partial,
            )
            for bond in self.bonds
            if bond.first not in removed and bond.second not in removed
        ]
        self.aromatic_cycles = [
            AromaticCycle(
                tuple(reindexed[index] for index in cycle.atom_indices),
                cycle.style,
            )
            for cycle in self.aromatic_cycles
            if all(index in reindexed for index in cycle.atom_indices)
        ]
        selected_atoms = {
            reindexed[index] for index in old_selection if index in reindexed
        }
        primary = reindexed.get(old_selected)
        if primary is None and not selected_atoms and self.atoms:
            primary = min(min(removed), len(self.atoms) - 1)
            selected_atoms.add(primary)
        self.select_atoms(selected_atoms, primary)
        if commit:
            self.commit(before)

    def remove_selection(
        self, atoms: set[int], bonds: set[int], objects: set[tuple[str, int]]
    ) -> None:
        before = self.snapshot()
        for kind, field in (
            ("charge", "formal_charge"),
            ("lone_pairs", "lone_pairs"),
            ("radical_electrons", "radical_electrons"),
        ):
            for object_kind, index in objects:
                if object_kind == kind and 0 <= index < len(self.atoms):
                    setattr(self.atoms[index], field, 0)
        for kind, collection in (
            ("text", self.texts), ("arrow", self.arrows),
            ("orbital", self.orbitals), ("bracket", self.brackets),
            ("stroke", self.strokes),
        ):
            indices = sorted((i for k, i in objects if k == kind), reverse=True)
            for index in indices:
                if 0 <= index < len(collection):
                    collection.pop(index)
        removed_edges = {
            tuple(sorted((bond.first, bond.second)))
            for index, bond in enumerate(self.bonds) if index in bonds
        }
        self.bonds = [bond for index, bond in enumerate(self.bonds) if index not in bonds]
        self.aromatic_cycles = [
            cycle for cycle in self.aromatic_cycles
            if not any(
                tuple(sorted((vertex, cycle.atom_indices[(i + 1) % len(cycle.atom_indices)])))
                in removed_edges
                for i, vertex in enumerate(cycle.atom_indices)
            )
        ]
        self.remove_atoms(atoms, commit=False)
        self.select_atoms(set())
        self.commit(before)

    def set_symbol(self, index: int, symbol: str) -> None:
        self.set_symbols({index}, symbol)

    def set_symbols(self, indices: set[int], symbol: str) -> None:
        if not symbol or not symbol[0].isalpha():
            raise ValueError("Atom symbols must start with a letter")
        valid = {index for index in indices if 0 <= index < len(self.atoms)}
        if not valid:
            return
        before = self.snapshot()
        for index in valid:
            atom = self.atoms[index]
            if atom.symbol != symbol or atom.label_kind != "element":
                atom.hydrogen_reduction = 0
            atom.symbol = symbol
            atom.label_kind = "element"
        self.commit(before)

    def set_atom_element(self, index: int, symbol: str) -> None:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        if symbol not in ELEMENT_SYMBOLS:
            raise ValueError(f"Unknown element: {symbol}")
        before = self.snapshot()
        atom = self.atoms[index]
        if atom.symbol != symbol or atom.label_kind != "element":
            atom.hydrogen_reduction = 0
        atom.symbol = symbol
        atom.label_kind = "element"
        atom.show_label = True
        self.commit(before)

    def set_atom_label(self, index: int, label: str, kind: str) -> None:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        if not label or kind not in ("element", "group", "undefined"):
            raise ValueError("An atom label and valid label type are required.")
        if kind == "element" and label not in ELEMENT_SYMBOLS:
            raise ValueError(f"Unknown element: {label}")
        if kind == "group" and label not in FUNCTIONAL_GROUPS:
            raise ValueError(f"Unknown functional group: {label}")
        before = self.snapshot()
        if self.atoms[index].symbol != label or self.atoms[index].label_kind != kind:
            self.atoms[index].hydrogen_reduction = 0
        self.atoms[index].symbol = label
        self.atoms[index].label_kind = kind
        self.commit(before)

    def set_atom_hydrogen_reduction(self, index: int, reduction: int) -> None:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        if not 0 <= reduction <= 255:
            raise ValueError("Hydrogen reduction must be between 0 and 255")
        before = self.snapshot()
        self.atoms[index].hydrogen_reduction = reduction
        self.commit(before)

    def atom_label_issue(self, index: int) -> str | None:
        atom = self.atoms[index]
        if atom.label_kind == "undefined" or (
            atom.label_kind == "element" and atom.symbol not in ELEMENT_SYMBOLS
        ):
            return f"Unknown atom label: {atom.symbol}"
        if atom.label_kind == "group":
            if atom.symbol not in FUNCTIONAL_GROUPS:
                return f"Unknown functional group: {atom.symbol}"
            bonds = [bond for bond in self.bonds if index in (bond.first, bond.second)]
            if len(bonds) != 1 or bonds[0].order != 1:
                return f"{atom.symbol} requires exactly one single attachment bond."
            if (
                atom.formal_charge or atom.radical_electrons or atom.lone_pairs
                or atom.explicit_hydrogens or atom.hydrogen_reduction or atom.chirality
            ):
                return f"{atom.symbol} cannot carry separate atom properties."
        return None

    def set_atom_properties(
        self,
        index: int,
        formal_charge: int,
        lone_pairs: int,
        radical_electrons: int,
        chirality: str | None,
    ) -> None:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        if not -8 <= formal_charge <= 8:
            raise ValueError("Formal charge must be between -8 and +8")
        if not 0 <= lone_pairs <= 6:
            raise ValueError("Lone-pair count must be between 0 and 6")
        if not 0 <= radical_electrons <= 4:
            raise ValueError("Radical-electron count must be between 0 and 4")
        if chirality not in (None, "R", "S"):
            raise ValueError("Chirality must be unspecified, R, or S")
        before = self.snapshot()
        atom = self.atoms[index]
        atom.formal_charge = formal_charge
        atom.lone_pairs = lone_pairs
        atom.radical_electrons = radical_electrons
        atom.chirality = chirality
        self.commit(before)

    def atom_annotation_position(self, index: int, kind: str) -> tuple[float, float]:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        if kind not in ATOM_ANNOTATION_DEFAULT_OFFSETS:
            raise ValueError(f"Unknown atom annotation: {kind}")
        atom = self.atoms[index]
        offset = {
            "charge": atom.charge_offset,
            "lone_pairs": atom.lone_pair_offset,
            "radical_electrons": atom.radical_offset,
        }[kind]
        if offset is None:
            offset = ATOM_ANNOTATION_DEFAULT_OFFSETS[kind]
            if kind == "charge":
                cycles = [
                    cycle for cycle in self.aromatic_cycles
                    if index in cycle.atom_indices
                ]
                if cycles:
                    vertices = {
                        vertex for cycle in cycles for vertex in cycle.atom_indices
                    }
                    center_x = sum(self.atoms[i].x for i in vertices) / len(vertices)
                    center_y = sum(self.atoms[i].y for i in vertices) / len(vertices)
                    dx, dy = atom.x - center_x, atom.y - center_y
                    distance = hypot(dx, dy)
                    if distance > 1e-6:
                        offset = (24 * dx / distance, 24 * dy / distance)
        return atom.x + offset[0], atom.y + offset[1]

    def set_atom_annotation_position(
        self, index: int, kind: str, x: float, y: float, commit: bool = True
    ) -> None:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        attribute = {
            "charge": "charge_offset",
            "lone_pairs": "lone_pair_offset",
            "radical_electrons": "radical_offset",
        }.get(kind)
        if attribute is None:
            raise ValueError(f"Unknown atom annotation: {kind}")
        before = self.snapshot() if commit else None
        atom = self.atoms[index]
        setattr(atom, attribute, (x - atom.x, y - atom.y))
        if before is not None:
            self.commit(before)

    def nearest_atom_annotation(
        self, x: float, y: float, radius: float = 13.0, layer: int | None = None,
        kinds: tuple[str, ...] | None = None, components: list[int] | None = None,
    ) -> tuple[int, str] | None:
        nearest = None
        nearest_distance = float("inf")
        indices: range | list[int] = (
            range(len(self.atoms) - 1, -1, -1) if layer is not None else range(len(self.atoms))
        )
        if components is not None and layer is not None:
            indices = sorted(indices, key=lambda i: (components[i], i), reverse=True)
        for index in indices:
            atom = self.atoms[index]
            present_kinds = []
            if atom.formal_charge:
                present_kinds.append("charge")
            if atom.lone_pairs:
                present_kinds.append("lone_pairs")
            if atom.radical_electrons:
                present_kinds.append("radical_electrons")
            for kind in reversed(present_kinds) if layer is not None else present_kinds:
                if kinds is not None and kind not in kinds:
                    continue
                field = {"charge": "charge_layer", "lone_pairs": "lone_pair_layer",
                         "radical_electrons": "radical_layer"}[kind]
                if layer is not None and getattr(atom, field) != layer:
                    continue
                annotation_x, annotation_y = self.atom_annotation_position(index, kind)
                distance = hypot(annotation_x - x, annotation_y - y)
                scale = {
                    "charge": atom.charge_scale, "lone_pairs": atom.lone_pair_scale,
                    "radical_electrons": atom.radical_scale,
                }[kind]
                if distance < max(radius, radius * scale) and distance < nearest_distance:
                    if layer is not None:
                        return index, kind
                    nearest = (index, kind)
                    nearest_distance = distance
        return nearest

    def remove_atom_annotation(self, index: int, kind: str) -> None:
        if not 0 <= index < len(self.atoms):
            raise IndexError("Atom does not exist")
        atom = self.atoms[index]
        if kind == "charge" and atom.formal_charge:
            charge, lone_pairs, radicals = 0, atom.lone_pairs, atom.radical_electrons
        elif kind == "lone_pairs" and atom.lone_pairs:
            charge, lone_pairs, radicals = (
                atom.formal_charge, atom.lone_pairs - 1, atom.radical_electrons
            )
        elif kind == "radical_electrons" and atom.radical_electrons:
            charge, lone_pairs, radicals = (
                atom.formal_charge, atom.lone_pairs, atom.radical_electrons - 1
            )
        else:
            raise ValueError(f"Atom has no {kind} annotation")
        self.set_atom_properties(index, charge, lone_pairs, radicals, atom.chirality)

    def nearest_atom(self, x: float, y: float, radius: float = 18.0,
                     layer: int | None = None, components: list[int] | None = None) -> int | None:
        nearest = None
        nearest_distance = float("inf")
        indices: range | list[int] = (
            range(len(self.atoms) - 1, -1, -1) if layer is not None else range(len(self.atoms))
        )
        if components is not None and layer is not None:
            indices = sorted(indices, key=lambda i: (components[i], i), reverse=True)
        for index in indices:
            atom = self.atoms[index]
            if layer is not None and atom.layer != layer:
                continue
            distance = hypot(atom.x - x, atom.y - y)
            if distance < max(radius, radius * atom.label_scale) and distance < nearest_distance:
                if layer is not None:
                    return index
                nearest = index
                nearest_distance = distance
        return nearest

    def undo(self) -> bool:
        if self._history_index <= 0:
            return False
        self._history_index -= 1
        self._restore(self._history[self._history_index])
        return True

    def redo(self) -> bool:
        if self._history_index >= len(self._history) - 1:
            return False
        self._history_index += 1
        self._restore(self._history[self._history_index])
        return True

    @property
    def can_undo(self) -> bool:
        return self._history_index > 0

    @property
    def can_redo(self) -> bool:
        return self._history_index < len(self._history) - 1
