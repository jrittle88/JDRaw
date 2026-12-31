"""Versioned, validated JDRaw session files."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

from model import (
    MAX_ARROW_CURVATURE,
    ELEMENT_SYMBOLS, RING_TEMPLATES, AromaticCycle, ArrowAnnotation, Atom, Bond,
    BracketAnnotation, FreeformStroke, Molecule, OrbitalAnnotation, State, TextNote,
    is_valid_color,
)
from sketch_clipboard import ClipboardSelection, _decode, _validate


MAX_SESSION_BYTES = 100_000_000


@dataclass
class SavedState:
    atoms: list[Atom]
    bonds: list[Bond]
    texts: list[TextNote]
    arrows: list[ArrowAnnotation]
    orbitals: list[OrbitalAnnotation]
    brackets: list[BracketAnnotation]
    strokes: list[FreeformStroke]
    cycles: list[AromaticCycle]
    selected: int | None
    selected_atoms: list[int]

    @classmethod
    def from_state(cls, state: State) -> SavedState:
        return cls(*state[:9], sorted(state[9]))

    def to_state(self) -> State:
        return (
            self.atoms, self.bonds, self.texts, self.arrows, self.orbitals,
            self.brackets, self.strokes, self.cycles, self.selected,
            set(self.selected_atoms),
        )

    def validate(self) -> None:
        _validate(ClipboardSelection(
            self.atoms, self.bonds, self.cycles, self.texts, self.arrows,
            self.orbitals, self.brackets, self.strokes, [],
        ), allow_empty=True)
        if (
            len(set(self.selected_atoms)) != len(self.selected_atoms)
            or any(not 0 <= i < len(self.atoms) for i in self.selected_atoms)
            or (self.selected is None) != (not self.selected_atoms)
            or self.selected is not None and self.selected not in self.selected_atoms
        ):
            raise ValueError("Invalid atom selection in session.")


@dataclass
class SessionSettings:
    tool: str
    element: str
    atom_modifier: str
    bond_order: int
    bond_partial: bool
    bond_stereo: str
    standard_bond_placement: bool
    ring_template: str
    cp_metal: str
    arrow_type: str
    bracket_kind: str
    arrow_curvature: float
    orbital_kind: str
    orbital_appearance: str
    orbital_phase_style: str
    active_color: str
    custom_cmyk: tuple[float, float, float, float]
    custom_color: str
    selection_mode: str
    zoom: float
    font_family: str
    font_size: float
    font_bold: bool
    font_italic: bool
    font_underline: bool
    text_align: str
    selected_bond: int | None
    selected_bonds: list[int]
    selected_objects: list[tuple[str, int]]
    selected_arrow: int | None
    selected_orbital: int | None
    bond_start: int | None
    pan_x: float = 0.0
    pan_y: float = 0.0
    rotation_selection_mode: str = "rectangle"
    click_bond_placement: bool = False
    shape_kind: str = "rectangle"
    shape_dashed: bool = False
    shape_shadow: bool = False
    shape_filled: bool = False
    metallocene_kind: str = "staggered"

    def validate(self, state: SavedState) -> None:
        from model import (
            BRACKET_KINDS, METALLOCENE_KINDS, ORBITAL_KIND_IDS, SHAPE_KINDS, TEXT_ALIGNMENTS,
        )

        if (
            self.tool not in {"select", "bond", "charge", "ring", "benzene", "text",
                              "arrow", "bracket", "shape", "pen", "erase", "orbital", "metallocene",
                              "rotate-3d"}
            or self.element not in ELEMENT_SYMBOLS or self.cp_metal not in ELEMENT_SYMBOLS
            or self.atom_modifier not in {"positive", "negative", "radical", "lone-pair"}
            or self.ring_template not in RING_TEMPLATES
            or self.arrow_type not in {"reaction", "equilibrium", "biased-equilibrium",
                                       "resonance", "hypothetical", "retrosynthetic", "curved"}
            or self.bracket_kind not in BRACKET_KINDS
            or self.shape_kind not in SHAPE_KINDS
            or self.metallocene_kind not in METALLOCENE_KINDS
            or self.orbital_kind not in ORBITAL_KIND_IDS
            or self.orbital_appearance not in {"black-white", "white-black"}
            or self.orbital_phase_style not in {"solid", "shaded"}
            or self.selection_mode not in {"rectangle", "freeform", "atom", "bond"}
            or self.rotation_selection_mode not in {"rectangle", "freeform"}
            or not is_valid_color(self.active_color) or not is_valid_color(self.custom_color)
            or any(not 0 <= component <= 100 for component in self.custom_cmyk)
            or not -MAX_ARROW_CURVATURE <= self.arrow_curvature <= MAX_ARROW_CURVATURE or not 0.5 <= self.zoom <= 2
            or any(not math.isfinite(value) or abs(value) > 10_000_000
                   for value in (self.pan_x, self.pan_y))
            or not self.font_family or len(self.font_family) > 200
            or any(ord(char) < 32 for char in self.font_family)
            or not 1 <= self.font_size <= 1000 or self.text_align not in TEXT_ALIGNMENTS
        ):
            raise ValueError("Invalid drawing settings in session.")
        Molecule._check_bond_style(self.bond_order, self.bond_stereo, self.bond_partial)
        if (
            len(set(self.selected_bonds)) != len(self.selected_bonds)
            or any(not 0 <= i < len(state.bonds) for i in self.selected_bonds)
            or self.selected_bond is not None and self.selected_bond not in self.selected_bonds
            or self.selected_arrow is not None and not 0 <= self.selected_arrow < len(state.arrows)
            or self.selected_orbital is not None and not 0 <= self.selected_orbital < len(state.orbitals)
            or self.bond_start is not None and not 0 <= self.bond_start < len(state.atoms)
        ):
            raise ValueError("Invalid bond selection in session.")
        collections = {
            "text": state.texts, "arrow": state.arrows, "orbital": state.orbitals,
            "bracket": state.brackets, "stroke": state.strokes,
            "charge": state.atoms, "lone_pairs": state.atoms, "radical_electrons": state.atoms,
        }
        if (
            len(set(self.selected_objects)) != len(self.selected_objects)
            or any(kind not in collections or not 0 <= index < len(collections[kind])
                   or kind in {"charge", "lone_pairs", "radical_electrons"}
                   and not getattr(state.atoms[index],
                                   "formal_charge" if kind == "charge" else kind)
                   for kind, index in self.selected_objects)
        ):
            raise ValueError("Invalid object selection in session.")


@dataclass
class Session:
    state: SavedState
    history: list[SavedState]
    history_index: int
    bond_width: float
    default_vertex_dots: bool
    settings: SessionSettings

    @classmethod
    def capture(cls, molecule: Molecule, settings: SessionSettings) -> Session:
        return cls(
            SavedState.from_state(molecule.snapshot()),
            [SavedState.from_state(state) for state in molecule._history],
            molecule._history_index, molecule.bond_width, molecule.default_vertex_dots,
            settings,
        )

    def validate(self) -> None:
        if not self.history or not 0 <= self.history_index < len(self.history):
            raise ValueError("Invalid undo history in session.")
        if not 0.5 <= self.bond_width <= 12:
            raise ValueError("Invalid default bond width in session.")
        self.state.validate()
        for state in self.history:
            state.validate()
        self.settings.validate(self.state)

    def molecule(self) -> Molecule:
        result = Molecule()
        result._restore(self.state.to_state())
        result._history = [Molecule._copy_state(state.to_state()) for state in self.history]
        result._history_index = self.history_index
        result.bond_width = self.bond_width
        result.default_vertex_dots = self.default_vertex_dots
        return result


def encode_session(session: Session) -> bytes:
    session.validate()
    data = json.dumps(
        {"format": "JDRaw", "version": 1, "session": asdict(session)},
        ensure_ascii=False, allow_nan=False, separators=(",", ":"),
    ).encode("utf-8")
    if len(data) > MAX_SESSION_BYTES:
        raise ValueError("The session is too large to save.")
    decode_session(data)
    return data


def decode_session(data: bytes) -> Session:
    if len(data) > MAX_SESSION_BYTES:
        raise ValueError("The session file is too large.")
    try:
        payload = json.loads(data)
        if (not isinstance(payload, dict) or set(payload) != {"format", "version", "session"}
            or payload["format"] != "JDRaw" or type(payload["version"]) is not int
            or payload["version"] != 1):
            raise ValueError("Unsupported JDRaw session format.")
        if isinstance(payload["session"], dict):
            settings = payload["session"].get("settings")
            if isinstance(settings, dict) and "pan_x" not in settings and "pan_y" not in settings:
                settings.update(pan_x=0.0, pan_y=0.0)
            if isinstance(settings, dict):
                settings.setdefault("rotation_selection_mode", "rectangle")
                settings.setdefault("click_bond_placement", False)
                settings.setdefault("shape_kind", "rectangle")
                settings.setdefault("metallocene_kind", "staggered")
                for name in ("shape_dashed", "shape_shadow", "shape_filled"):
                    settings.setdefault(name, False)
        session = _decode(payload["session"], Session, max_items=1_000_000,
                          max_string=10_000_000)
        session.validate()
        return session
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise ValueError("Invalid JDRaw session file.") from error
