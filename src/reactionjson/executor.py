"""Deterministic executor for LLM-proposed atomic-op sequences.

Resolves map-number arguments to atom indices at runtime and applies each op
to the molecule state left by the previous op.
"""

from __future__ import annotations

import os
import warnings
from contextlib import nullcontext

from rdkit import Chem

from reactionjson.ops._sanitize import kekule_sequence
from reactionjson.ops._stereo import refresh_double_bond_dirs as _refresh_double_bond_dirs
from reactionjson.ops import (
    add_bond,
    add_group,
    break_bond,
    change_atom,
    change_bond_order,
    clear_stereocenter,
    invert_stereocenter,
    remove_group,
    set_bond_stereo,
    set_explicit_h,
    set_formal_charge,
    set_stereocenter,
)


def ops_vocabulary() -> str:
    """The op set in force for this process: "v2" (eight ops) or "v1" (all twelve).

    One definition, read by every caller — the codegen policy that writes ops and
    the route_ops layer that replays them. They must agree: a v2 sequence that
    walks the bond-order ladder down an aromatic ring is rejected outright by a
    v1 replay, so a split setting turns a working search route into an
    unrenderable one.

    Replaying a historical v1 plan therefore means setting
    ``SYNTHELITE_OPS_VOCABULARY=v1`` for the whole process, not per call site.
    """
    return os.environ.get("SYNTHELITE_OPS_VOCABULARY", "v2")


def ops_kekulize() -> bool:
    """Whether structures are shown and edited in Kekule form. See :func:`ops_vocabulary`."""
    return os.environ.get("SYNTHELITE_OPS_KEKULIZE", "1") != "0"


def get_mapped_smiles(smiles: str) -> str:
    """Return SMILES where every atom carries map number = atom_idx + 1."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(mol)


def _resolve_map(mol: Chem.Mol, map_num: int) -> int:
    """Return the atom index for a given map number.

    Raises ValueError if no atom carries the map number, or if more than one
    does. The ambiguity check is important: atoms that ``add_group`` introduces
    without an explicit map number all share map 0, so a reference to map 0 (or
    any duplicated map number) would otherwise silently resolve to whichever
    atom happens to come first and corrupt the molecule.
    """
    matches = [atom.GetIdx() for atom in mol.GetAtoms()
               if atom.GetAtomMapNum() == map_num]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        surviving = sorted({a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum() > 0})
        raise ValueError(
            f"No atom with map number {map_num} in current molecule "
            f"(heavy atom count: {mol.GetNumAtoms()}). "
            f"Surviving map numbers: {surviving}"
        )
    raise ValueError(
        f"Ambiguous map number {map_num}: {len(matches)} atoms carry it. "
        f"Atoms introduced by add_group without an explicit map number all "
        f"share map 0; tag any atom you need to reference later with a unique, "
        f"unused map number in the fragment SMILES."
    )


class ReactionWarning(UserWarning):
    """Diagnostic warning emitted by the ReactionJSON executor."""


# Organic main-group elements checked for unintended radicals/carbenes.
# Transition metals (Co, Pd, Fe, Ru, ...) are intentionally excluded.
_MAIN_GROUP_ORGANIC = frozenset({5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})


def _check_radical_warnings(input_mol: Chem.Mol, output_mol: Chem.Mol) -> list[str]:
    """Return a warning if any organic main-group atom gained unpaired electrons."""
    input_by_map = {
        a.GetAtomMapNum(): a.GetNumRadicalElectrons()
        for a in input_mol.GetAtoms()
        if a.GetAtomMapNum() > 0
    }
    input_unmapped_rad = sum(
        a.GetNumRadicalElectrons()
        for a in input_mol.GetAtoms()
        if a.GetAtomMapNum() == 0 and a.GetAtomicNum() in _MAIN_GROUP_ORGANIC
    )
    radicals: list[str] = []
    for atom in output_mol.GetAtoms():
        if atom.GetAtomicNum() not in _MAIN_GROUP_ORGANIC:
            continue
        out_rad = atom.GetNumRadicalElectrons()
        if out_rad <= 0:
            continue
        map_num = atom.GetAtomMapNum()
        if map_num > 0:
            if out_rad > input_by_map.get(map_num, 0):
                radicals.append(f"{atom.GetSymbol()}:{map_num} ({out_rad} rad)")
        elif input_unmapped_rad == 0:
            radicals.append(f"{atom.GetSymbol()} ({out_rad} rad)")
    if not radicals:
        return []
    return [
        "WARNING [radical]: Main-group atom(s) carry unpaired electrons: "
        + ", ".join(radicals)
        + ". If unintended, check add_group order, write explicit Hs on "
          "bracketed fragment atoms (e.g. '[CH:36]' rather than '[C:36]'), "
          "or remove unnecessary set_explicit_h calls; if a radical/carbene "
          "is intentionally desired, confirm."
    ]


def _strip_maps_copy(mol: Chem.Mol) -> Chem.Mol:
    """Return a copy of ``mol`` with atom-map numbers cleared and stereo perceived."""
    out = Chem.Mol(mol)
    for atom in out.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(out, cleanIt=True, force=True)
    return out


def _check_bond_stereo_warnings(
    input_mol: Chem.Mol,
    input_unmapped: Chem.Mol,
    output_mol: Chem.Mol,
    output_unmapped: Chem.Mol,
) -> list[str]:
    """Return warnings for stereogenic double bonds with undefined E/Z geometry."""
    input_double_bonds: set[frozenset[int]] = set()
    for bond in input_mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            m1 = bond.GetBeginAtom().GetAtomMapNum()
            m2 = bond.GetEndAtom().GetAtomMapNum()
            if m1 > 0 and m2 > 0:
                input_double_bonds.add(frozenset((m1, m2)))

    input_potential_bonds: dict[frozenset[int], Chem.StereoSpecified] = {}
    for si in Chem.FindPotentialStereo(input_unmapped):
        if si.type != Chem.StereoType.Bond_Double:
            continue
        bond = input_mol.GetBondWithIdx(si.centeredOn)
        m1 = bond.GetBeginAtom().GetAtomMapNum()
        m2 = bond.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0:
            input_potential_bonds[frozenset((m1, m2))] = si.specified

    out_warnings: list[str] = []
    for si in Chem.FindPotentialStereo(output_unmapped):
        if (
            si.type != Chem.StereoType.Bond_Double
            or si.specified != Chem.StereoSpecified.Unspecified
        ):
            continue
        bond = output_mol.GetBondWithIdx(si.centeredOn)
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        m1, m2 = a1.GetAtomMapNum(), a2.GetAtomMapNum()

        if m1 > 0 and m2 > 0:
            key = frozenset((m1, m2))
            if input_potential_bonds.get(key) == Chem.StereoSpecified.Specified:
                reason = "had E/Z geometry in product, lost during ops"
            elif key not in input_double_bonds:
                reason = "newly formed during ops"
            elif key not in input_potential_bonds:
                reason = "became stereogenic during ops"
            else:
                # Already an unspecified stereogenic double bond in the input.
                continue
            if m1 <= m2:
                lo_sym, lo_map, hi_sym, hi_map = a1.GetSymbol(), m1, a2.GetSymbol(), m2
            else:
                lo_sym, lo_map, hi_sym, hi_map = a2.GetSymbol(), m2, a1.GetSymbol(), m1
            out_warnings.append(
                f"WARNING [bond_stereo]: Stereogenic double bond "
                f"{lo_sym}:{lo_map}={hi_sym}:{hi_map} has undefined E/Z geometry "
                f'({reason}). Call set_bond_stereo(map_a={lo_map}, map_b={hi_map}, '
                f'stereo="E"|"Z", map_ref_a=..., map_ref_b=...) if a specific '
                f"alkene geometry is required."
            )
        else:
            s1 = f"{a1.GetSymbol()}:{m1}" if m1 > 0 else a1.GetSymbol()
            s2 = f"{a2.GetSymbol()}:{m2}" if m2 > 0 else a2.GetSymbol()
            out_warnings.append(
                f"WARNING [bond_stereo]: Stereogenic double bond {s1}={s2} has "
                f"undefined E/Z geometry (newly formed during ops). Assign map "
                f"numbers in fragment_smiles and call set_bond_stereo(..., "
                f'stereo="E"|"Z") if a specific alkene geometry is required.'
            )
    return out_warnings


def _check_stereocenter_warnings(
    input_mol: Chem.Mol,
    input_unmapped: Chem.Mol,
    output_mol: Chem.Mol,
    output_unmapped: Chem.Mol,
    explicitly_cleared_maps: set[int],
) -> list[str]:
    """Return warnings for tetrahedral stereocenters with undefined chirality."""
    input_potential_atoms: dict[int, Chem.StereoSpecified] = {}
    for si in Chem.FindPotentialStereo(input_unmapped):
        if si.type != Chem.StereoType.Atom_Tetrahedral:
            continue
        map_num = input_mol.GetAtomWithIdx(si.centeredOn).GetAtomMapNum()
        if map_num > 0:
            input_potential_atoms[map_num] = si.specified

    out_warnings: list[str] = []
    for si in Chem.FindPotentialStereo(output_unmapped):
        if (
            si.type != Chem.StereoType.Atom_Tetrahedral
            or si.specified != Chem.StereoSpecified.Unspecified
        ):
            continue
        atom = output_mol.GetAtomWithIdx(si.centeredOn)
        map_num = atom.GetAtomMapNum()

        if map_num > 0:
            if map_num in explicitly_cleared_maps:
                continue
            if input_potential_atoms.get(map_num) == Chem.StereoSpecified.Specified:
                reason = "was assigned in product, cleared during ops"
            elif map_num not in input_potential_atoms:
                reason = "newly created during ops without R/S assignment"
            else:
                # Already an unassigned tetrahedral stereocenter in the input.
                continue
            out_warnings.append(
                f"WARNING [stereocenter]: Tetrahedral stereocenter "
                f"{atom.GetSymbol()}:{map_num} has undefined chirality ({reason}). "
                f'Call set_stereocenter(map_idx={map_num}, stereo="R"|"S") to '
                f"assign its configuration, or confirm if racemic."
            )
        else:
            out_warnings.append(
                f"WARNING [stereocenter]: Tetrahedral stereocenter "
                f"{atom.GetSymbol()} (unmapped) has undefined chirality "
                f"(newly created during ops without R/S assignment). Write "
                f"explicit @/@@ in fragment_smiles or assign a map number and "
                f'call set_stereocenter(..., stereo="R"|"S"), or confirm if racemic.'
            )
    return out_warnings


_BOND_OP_MAP_KEYS: dict[str, tuple[str, ...]] = {
    "break_bond": ("map_a", "map_b"),
    "add_bond": ("map_a", "map_b"),
    "change_bond_order": ("map_a", "map_b"),
    "add_group": ("map_idx",),
    "remove_group": ("map_idx", "map_root_idx"),
}


def _check_op_order_warnings(ops: list[dict]) -> list[str]:
    """Return warnings when ``set_explicit_h`` precedes a bond op on the same atom."""
    out_warnings: list[str] = []
    for i, op_dict in enumerate(ops):
        if op_dict.get("op") != "set_explicit_h":
            continue
        target_map = op_dict.get("map_idx")
        for j in range(i + 1, len(ops)):
            later = ops[j]
            later_op = later.get("op")
            keys = _BOND_OP_MAP_KEYS.get(later_op)
            if not keys:
                continue
            touched = {later.get(k) for k in keys}
            if target_map in touched:
                out_warnings.append(
                    f"WARNING [op_order]: set_explicit_h on atom {target_map} "
                    f"(op [{i}]) is followed by bond operation {later_op} "
                    f"(op [{j}]) on the same atom. Bond ops adjust hydrogens "
                    f"automatically and can double-decrement or overwrite "
                    f"explicit H locks; place set_explicit_h after bond "
                    f"operations (or omit it if normal valence suffices)."
                )
                break
    return out_warnings


def execute_ops_with_warnings(
    ops: list[dict],
    mapped_smiles: str,
    *,
    vocabulary: str = "v1",
    kekulize: bool = False,
) -> tuple[str | None, str | None, list[str]]:
    """Apply ops and return ``(result_smiles, error_message, warnings)``.

    Like :func:`execute_ops`, but returns any non-fatal diagnostic warnings
    (unintended main-group radicals, undefined double-bond E/Z geometry, lost
    or newly created unassigned tetrahedral stereocenters, and
    ``set_explicit_h`` placed before bond ops on the same atom) as a list of
    strings rather than emitting them via :mod:`warnings`.
    """
    if not kekulize:
        return _execute_ops(ops, mapped_smiles, vocabulary=vocabulary, kekulize=False)
    with kekule_sequence():
        return _execute_ops(ops, mapped_smiles, vocabulary=vocabulary, kekulize=True)


def execute_ops(
    ops: list[dict],
    mapped_smiles: str,
    *,
    vocabulary: str = "v1",
    kekulize: bool = False,
) -> tuple[str | None, str | None]:
    """See :func:`_execute_ops`. This wrapper scopes the kekule marker and emits warnings.

    While the marker is set, the ops sanitize without re-perceiving aromaticity,
    so the single kekulization below survives the whole sequence. Non-fatal
    diagnostics (such as newly created main-group radicals) are emitted via
    :class:`ReactionWarning`.
    """
    result, err, diag_warnings = execute_ops_with_warnings(
        ops, mapped_smiles, vocabulary=vocabulary, kekulize=kekulize
    )
    for msg in diag_warnings:
        warnings.warn(msg, ReactionWarning, stacklevel=2)
    return result, err


def _execute_ops(
    ops: list[dict],
    mapped_smiles: str,
    *,
    vocabulary: str = "v1",
    kekulize: bool = False,
) -> tuple[str | None, str | None, list[str]]:
    """Apply a sequence of atomic ops to the molecule encoded in mapped_smiles.

    Returns (result_smiles, error_message). Exactly one will be None.
    Map numbers in each op dict are resolved to atom indices at the time that
    op executes, so they remain valid even after prior ops remove or add atoms.
    Atom map numbers are always preserved in the returned SMILES. Atoms
    introduced by add_group come out with map=0 *unless* the fragment SMILES
    gives them an explicit map number, which is preserved so that later ops can
    reference the introduced atom (e.g. to close a ring onto it).

    :param vocabulary: "v1" (default) accepts every op, including the four kept
        only so historical plans, caches and rendered routes still replay. "v2"
        accepts the eight-op set the model is actually shown, and rejects the
        rest with a message naming the replacement. The default must stay "v1":
        139 of 141 recorded key steps and 95% of working recorded attempts use a
        v1-only op.
    :param kekulize: apply Chem.Kekulize(clearAromaticFlags=True) before the
        first op, so bond orders are explicit and the aromatic ring can be
        edited one order at a time. Once only: while the sequence runs, the ops
        sanitize with aromaticity perception off (atomic_ops/_sanitize.py), so
        the structure the model was shown survives to the last op.

        Must match what the prompt showed the model — if the prompt renders
        c1ccccc1 while this operates on C1=CC=CC=C1, every bond-order decision
        is made against the wrong structure. Aromaticity is
        re-perceived by the finalize sanitize, so Kekule form never leaks into
        the returned SMILES.
    """
    if vocabulary not in ("v1", "v2"):
        return None, f"unknown vocabulary {vocabulary!r}; expected 'v1' or 'v2'", []

    mol = Chem.MolFromSmiles(mapped_smiles)
    if mol is None:
        return None, f"Could not parse mapped SMILES: {mapped_smiles!r}", []
    input_mol = Chem.Mol(mol)

    if vocabulary == "v2":
        from reactionjson.ops import VOCABULARY_V2, VOCABULARY_V1_ONLY
        _REPLACEMENT = {
            "change_bond_order": "add_bond (delta>0) or break_bond (delta<0) — "
                                 "they now step the bond order one at a time",
            "remove_group": "break_bond — in the retro direction both fragments "
                            "are precursors, so nothing needs discarding",
            "change_atom": "not available: transmuting an element is not a "
                           "reaction. Disconnect and introduce the correct "
                           "fragment instead",
            "clear_stereocenter": "set_stereocenter with stereo=null",
        }
        for i, op_dict in enumerate(ops):
            name = op_dict.get("op")
            if name in VOCABULARY_V1_ONLY:
                return None, (f"Op [{i}] {name}: not in vocabulary v2. "
                              f"Use {_REPLACEMENT[name]}."), []
            if name not in VOCABULARY_V2:
                return None, f"Op [{i}]: unknown operation {name!r}", []

    if kekulize:
        try:
            rw = Chem.RWMol(mol)
            Chem.Kekulize(rw, clearAromaticFlags=True)
            mol = rw.GetMol()
        except (Chem.KekulizeException, Chem.AtomKekulizeException, ValueError) as exc:
            return None, f"Kekulize: {type(exc).__name__}: {exc}", []

    explicitly_cleared_maps: set[int] = set()
    for i, op_dict in enumerate(ops):
        op = op_dict.get("op")
        try:
            if op == "break_bond":
                mol = break_bond(mol, _resolve_map(mol, op_dict["map_a"]),
                                      _resolve_map(mol, op_dict["map_b"]))
            elif op == "add_bond":
                mol = add_bond(mol, _resolve_map(mol, op_dict["map_a"]),
                                    _resolve_map(mol, op_dict["map_b"]),
                                    op_dict.get("order", 1))
            elif op == "change_bond_order":
                mol = change_bond_order(mol, _resolve_map(mol, op_dict["map_a"]),
                                             _resolve_map(mol, op_dict["map_b"]),
                                             op_dict["delta"])
            elif op == "change_atom":
                mol = change_atom(mol, _resolve_map(mol, op_dict["map_idx"]),
                                       op_dict["symbol"])
            elif op == "set_explicit_h":
                mol = set_explicit_h(mol, _resolve_map(mol, op_dict["map_idx"]),
                                          op_dict["n"])
            elif op == "add_group":
                mol = add_group(mol, _resolve_map(mol, op_dict["map_idx"]),
                                     op_dict["fragment_smiles"],
                                     op_dict.get("order"))
            elif op == "remove_group":
                mol = remove_group(mol, _resolve_map(mol, op_dict["map_idx"]),
                                        _resolve_map(mol, op_dict["map_root_idx"]))
            elif op == "invert_stereocenter":
                mol = invert_stereocenter(mol, _resolve_map(mol, op_dict["map_idx"]))
            elif op == "clear_stereocenter":
                mol = clear_stereocenter(mol, _resolve_map(mol, op_dict["map_idx"]))
                explicitly_cleared_maps.add(op_dict["map_idx"])
            elif op == "set_formal_charge":
                mol = set_formal_charge(mol, _resolve_map(mol, op_dict["map_idx"]),
                                             op_dict["charge"])
            elif op == "set_stereocenter":
                mol = set_stereocenter(mol, _resolve_map(mol, op_dict["map_idx"]),
                                            op_dict["stereo"])
                if op_dict["stereo"] is None:
                    explicitly_cleared_maps.add(op_dict["map_idx"])
                else:
                    explicitly_cleared_maps.discard(op_dict["map_idx"])
            elif op == "set_bond_stereo":
                ref_a = _resolve_map(mol, op_dict["map_ref_a"]) if op_dict.get("map_ref_a") else None
                ref_b = _resolve_map(mol, op_dict["map_ref_b"]) if op_dict.get("map_ref_b") else None
                mol = set_bond_stereo(mol, _resolve_map(mol, op_dict["map_a"]),
                                           _resolve_map(mol, op_dict["map_b"]),
                                           op_dict["stereo"], ref_a, ref_b)
            else:
                return None, f"Op [{i}]: unknown operation {op!r}", []
        except (ValueError, KeyError, RuntimeError, Chem.AtomKekulizeException,
                Chem.KekulizeException, Chem.AtomValenceException) as exc:
            return None, f"Op [{i}] {op}: {type(exc).__name__}: {exc}\n  op_dict: {op_dict}", []

    try:
        rw = Chem.RWMol(mol)
        clean = rw.GetMol()
        if kekulize:
            # The ops ran on a kekulized molecule with aromatic flags cleared, and
            # this block does NOT otherwise re-perceive aromaticity — it only
            # re-perceives stereo. Without this sanitize the returned SMILES comes
            # back as "[CH:1]1=[CH:2]..." instead of "[cH:1]1[cH:2]...", which is
            # the same molecule but a different string from every historical
            # artifact (tree JSONs, the reaction cache, rendered routes).
            Chem.SanitizeMol(clean)
        # Strip atom maps on a temporary copy so RDKit evaluates true molecular
        # symmetry rather than treating distinct map numbers as breaking symmetry
        # (which otherwise leaves phantom @/@@ tags on newly achiral atoms).
        unmapped = _strip_maps_copy(clean)
        for atom, u_atom in zip(clean.GetAtoms(), unmapped.GetAtoms()):
            if u_atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        cleared_db = False
        for bond, u_bond in zip(clean.GetBonds(), unmapped.GetBonds()):
            if (
                bond.GetBondType() == Chem.BondType.DOUBLE
                and u_bond.GetStereo() == Chem.BondStereo.STEREONONE
                and bond.GetStereo() != Chem.BondStereo.STEREONONE
            ):
                bond.SetStereo(Chem.BondStereo.STEREONONE)
                cleared_db = True
        if cleared_db:
            _refresh_double_bond_dirs(clean)
        Chem.AssignStereochemistry(clean, cleanIt=True, force=True)
        result = Chem.MolToSmiles(clean)
    except (ValueError, RuntimeError, Chem.AtomKekulizeException,
            Chem.KekulizeException, Chem.AtomValenceException) as exc:
        return None, f"Finalize: {type(exc).__name__}: {exc}", []
    if not result:
        return None, "Ops produced an empty molecule", []
    input_unmapped = _strip_maps_copy(input_mol)
    # Re-parse the finalized SMILES so radical counts reflect the emitted
    # closed-shell structure rather than stale NumRadicalElectrons flags
    # carried over from intermediate MolFromSmiles/set_explicit_h calls
    # (particularly on older RDKit releases).
    reparsed = Chem.MolFromSmiles(result) or clean
    diag_warnings = (
        _check_op_order_warnings(ops)
        + _check_radical_warnings(input_mol, reparsed)
        + _check_bond_stereo_warnings(input_mol, input_unmapped, clean, unmapped)
        + _check_stereocenter_warnings(
            input_mol, input_unmapped, clean, unmapped, explicitly_cleared_maps
        )
    )
    return result, None, diag_warnings
