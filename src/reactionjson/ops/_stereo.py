"""Tetrahedral stereochemistry retention helpers shared across atomic ops.

RDKit stores tetrahedral chirality on an atom as ``CHI_TETRAHEDRAL_CW`` or
``CHI_TETRAHEDRAL_CCW`` relative to the ordered list of bonds in
``atom.GetBonds()``, with a single non-graph hydrogen (or pyramidal lone pair)
having the same parity as sitting in slot 3:

    4 heavy bonds:             [b0, b1, b2, b3]
    3 heavy bonds + 1 H / LP:  [b0, b1, b2, "H" | "LP"]

When ``break_bond`` severs a single bond on a tetrahedral stereocenter:
  - Quaternary (4 heavy bonds) -> tertiary (3 heavy bonds + 1 H): the refilled
    hydrogen directly occupies the vacated bond slot, so the chiral tag is
    preserved with permutation-parity adjustment for geometric retention.
  - Tertiary (3 heavy bonds + 1 H) -> CH2 (2 heavy bonds + 2 H): the live tag
    must become ``CHI_UNSPECIFIED`` while the atom is a CH2, so we save its
    4-slot frame (with the severed neighbor marked ``__VACANCY__``) on the atom.
    If a subsequent ``add_bond`` or ``add_group`` (order=1) attaches a new
    substituent, it fills ``__VACANCY__`` and restores exact 3D geometric
    retention (independent of whether CIP R/S priorities changed).
  - Breaking a second bond at the same stereocenter clears any saved frame and
    chirality because filling two vacancies is geometrically ambiguous.
"""

from __future__ import annotations

import json

from rdkit import Chem

TETRA_TAGS = (
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
)

FLIP_TAG = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
}

_FRAME_PROP = "_rj_tetra_frame"
_BROKEN_ONCE_PROP = "_rj_tetra_broken"
_DB_FRAME_PROP = "_rj_db_frame"
_VACANCY = "__VACANCY__"
_NEW_NBR = "__NEW__"

_DB_CIS = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
_DB_TRANS = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
_DB_SPECIFIED = _DB_CIS + _DB_TRANS


def _slot_key(atom: Chem.Atom) -> str:
    """Stable identifier for a neighbor atom across ops."""
    m = atom.GetAtomMapNum()
    if m > 0:
        return f"m:{m}"
    return f"i:{atom.GetIdx()}"


def perm_parity(src: list[str], dst: list[str]) -> int:
    """Return 0 (even) or 1 (odd) for the permutation mapping ``src`` to ``dst``."""
    perm = [src.index(x) for x in dst]
    parity = 0
    for i in range(len(perm)):
        while perm[i] != i:
            j = perm[i]
            perm[i], perm[j] = perm[j], perm[i]
            parity ^= 1
    return parity


def normalize_chiral_h(atom: Chem.Atom) -> None:
    """Ensure a degree-3 chiral atom with 1 H carries ``NumExplicitHs=1``.

    RDKit's SMILES writer checks ``GetNumExplicitHs() == 1`` (not
    ``GetTotalNumHs() == 1``) when deciding whether to invert ``@``/``@@`` on a
    degree-3 chiral atom emitted as the root atom of a SMILES traversal. After
    ``break_bond`` resets ``NumExplicitHs=0`` / ``NoImplicit=False``, leaving
    the single H implicit causes ``MolToSmiles`` to emit the opposite stereo
    from the in-memory ``ChiralTag``. Locking ``NumExplicitHs=1`` matches what
    ``MolFromSmiles`` produces for ``[C@H]`` and keeps in-memory and serialized
    stereochemistry identical.
    """
    if (
        atom.GetChiralTag() in TETRA_TAGS
        and atom.GetDegree() == 3
        and atom.GetTotalNumHs() == 1
        and atom.GetNumExplicitHs() == 0
    ):
        atom.SetNumExplicitHs(1)
        atom.SetNoImplicit(True)


def clear_pending_frame(atom: Chem.Atom) -> None:
    """Remove any pending tetrahedral retention metadata from ``atom``."""
    if atom.HasProp(_FRAME_PROP):
        atom.ClearProp(_FRAME_PROP)
    if atom.HasProp(_BROKEN_ONCE_PROP):
        atom.ClearProp(_BROKEN_ONCE_PROP)


def capture_pre_break_frames(
    mol: Chem.Mol, idx_a: int, idx_b: int
) -> dict[int, dict]:
    """Snapshot tetrahedral frames on ``idx_a`` and ``idx_b`` before severing their single bond."""
    captured: dict[int, dict] = {}
    for idx, other_idx in ((idx_a, idx_b), (idx_b, idx_a)):
        atom = mol.GetAtomWithIdx(idx)
        if atom.HasProp(_FRAME_PROP) or atom.HasProp(_BROKEN_ONCE_PROP):
            # A second bond is being broken on the same stereocenter -> ambiguous.
            captured[idx] = {"ambiguous": True}
            continue
        tag = atom.GetChiralTag()
        if tag not in TETRA_TAGS:
            continue
        bonds = list(atom.GetBonds())
        nbr_slots = [
            _VACANCY if b.GetOtherAtomIdx(idx) == other_idx else _slot_key(b.GetOtherAtom(atom))
            for b in bonds
        ]
        if _VACANCY not in nbr_slots:
            continue
        total_h = atom.GetTotalNumHs()
        if len(bonds) == 4 and total_h == 0:
            captured[idx] = {"tag": int(tag), "slots": nbr_slots, "kind": "quat"}
        elif len(bonds) == 3 and total_h == 1:
            captured[idx] = {"tag": int(tag), "slots": nbr_slots + ["H"], "kind": "tert_h"}
        elif len(bonds) == 3 and total_h == 0:
            captured[idx] = {"tag": int(tag), "slots": nbr_slots + ["LP"], "kind": "tert_lp"}
    return captured


def apply_post_break_frames(mol: Chem.Mol, captured: dict[int, dict]) -> None:
    """Restore or store tetrahedral retention frames after ``break_bond`` sanitizes."""
    for idx, info in captured.items():
        atom = mol.GetAtomWithIdx(idx)
        clear_pending_frame(atom)
        if info.get("ambiguous"):
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            continue

        tag = Chem.ChiralType(info["tag"])
        slots = info["slots"]
        kind = info["kind"]
        deg = atom.GetDegree()
        total_h = atom.GetTotalNumHs()

        if kind == "quat" and deg == 3 and total_h == 1:
            desired = ["H" if s == _VACANCY else s for s in slots]
            actual = [_slot_key(b.GetOtherAtom(atom)) for b in atom.GetBonds()] + ["H"]
            if len(desired) == 4 and len(actual) == 4 and len(set(desired)) == 4 and set(desired) == set(actual):
                p = perm_parity(desired, actual)
                atom.SetChiralTag(tag if p == 0 else FLIP_TAG[tag])
                normalize_chiral_h(atom)
                atom.SetProp(_BROKEN_ONCE_PROP, "1")
        elif kind == "tert_h" and deg == 2 and total_h == 2:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            atom.SetProp(_FRAME_PROP, json.dumps({"tag": int(tag), "slots": slots, "kind": kind}))
        elif kind == "tert_lp" and deg == 2 and total_h == 1:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            atom.SetProp(_FRAME_PROP, json.dumps({"tag": int(tag), "slots": slots, "kind": kind}))


def restore_frame_on_attach(
    mol: Chem.Mol, idx: int, new_nbr_idx: int, order: int
) -> None:
    """Fill a pending tetrahedral vacancy on ``idx`` when a single bond to ``new_nbr_idx`` is added."""
    atom = mol.GetAtomWithIdx(idx)
    if order != 1:
        clear_pending_frame(atom)
        return

    if atom.HasProp(_BROKEN_ONCE_PROP):
        # Quaternary -> tertiary (H in vacancy) -> quaternary (new_nbr appended at slot 3,
        # which has the exact same parity as the H slot). Clear the marker now that the
        # vacancy has been refilled.
        atom.ClearProp(_BROKEN_ONCE_PROP)

    if not atom.HasProp(_FRAME_PROP):
        return

    raw = atom.GetProp(_FRAME_PROP)
    atom.ClearProp(_FRAME_PROP)
    try:
        info = json.loads(raw)
    except (ValueError, TypeError):
        return

    tag = Chem.ChiralType(info["tag"])
    slots = info["slots"]
    kind = info.get("kind")

    deg = atom.GetDegree()
    total_h = atom.GetTotalNumHs()
    if kind == "tert_h":
        if not (deg == 3 and total_h == 1):
            return
        tail = ["H"]
    elif kind == "tert_lp":
        if not (deg == 3 and total_h == 0):
            return
        tail = ["LP"]
    else:
        return

    desired = [_NEW_NBR if s == _VACANCY else s for s in slots]
    actual = [
        _NEW_NBR if b.GetOtherAtomIdx(idx) == new_nbr_idx else _slot_key(b.GetOtherAtom(atom))
        for b in atom.GetBonds()
    ] + tail

    if len(desired) == 4 and len(actual) == 4 and len(set(desired)) == 4 and set(desired) == set(actual):
        p = perm_parity(desired, actual)
        atom.SetChiralTag(tag if p == 0 else FLIP_TAG[tag])
        normalize_chiral_h(atom)


# ─────────────────────────────────────────────────────────────────────────────
# Double-bond (E/Z, cis/trans) 2D planar frame retention
# ─────────────────────────────────────────────────────────────────────────────


def clear_db_frame(bond: Chem.Bond) -> None:
    """Remove any pending double-bond retention metadata from ``bond``."""
    if bond.HasProp(_DB_FRAME_PROP):
        bond.ClearProp(_DB_FRAME_PROP)


def refresh_double_bond_dirs(mol: Chem.Mol) -> None:
    """Regenerate single-bond `/` and `\\` markers cleanly from all double-bond stereos.

    Clearing existing single-bond directions before calling
    ``Chem.SetDoubleBondNeighborDirections`` avoids stale or conflicting markers
    while preserving E/Z on every specified double bond (including conjugated
    polyenes).
    """
    for b in mol.GetBonds():
        if b.GetBondDir() != Chem.BondDir.NONE:
            b.SetBondDir(Chem.BondDir.NONE)
    Chem.SetDoubleBondNeighborDirections(mol)


def _find_nbr_idx_by_key(
    mol: Chem.Mol, endpoint_idx: int, partner_idx: int, key: str
) -> int | None:
    """Locate the heavy neighbor of ``endpoint_idx`` (excluding ``partner_idx``) matching ``key``."""
    if key in ("H", "LP", _VACANCY):
        return None
    atom = mol.GetAtomWithIdx(endpoint_idx)
    for nbr in atom.GetNeighbors():
        if nbr.GetIdx() == partner_idx:
            continue
        if _slot_key(nbr) == key:
            return nbr.GetIdx()
    return None


def _read_db_frame(mol: Chem.Mol, db: Chem.Bond) -> dict | None:
    """Return the 2D planar 4-slot frame for double bond ``db``, or None if unspecified.

    Frame layout:
        {
            "a": slot_key(begin_atom),
            "b": slot_key(end_atom),
            "a_slots": [a_top, a_bot],   # a_top is CIS to b_top, TRANS to b_bot
            "b_slots": [b_top, b_bot],
            "a_broken": bool,
            "b_broken": bool,
        }
    """
    if db.GetBondType() != Chem.BondType.DOUBLE:
        return None
    if db.HasProp(_DB_FRAME_PROP):
        try:
            return json.loads(db.GetProp(_DB_FRAME_PROP))
        except (ValueError, TypeError):
            return None

    st = db.GetStereo()
    if st not in _DB_SPECIFIED:
        return None
    s_atoms = list(db.GetStereoAtoms())
    if len(s_atoms) != 2:
        return None

    a_idx = db.GetBeginAtomIdx()
    b_idx = db.GetEndAtomIdx()
    ref_a_idx, ref_b_idx = s_atoms[0], s_atoms[1]
    if (
        mol.GetBondBetweenAtoms(a_idx, ref_a_idx) is None
        or mol.GetBondBetweenAtoms(b_idx, ref_b_idx) is None
    ):
        if (
            mol.GetBondBetweenAtoms(a_idx, ref_b_idx) is not None
            and mol.GetBondBetweenAtoms(b_idx, ref_a_idx) is not None
        ):
            ref_a_idx, ref_b_idx = ref_b_idx, ref_a_idx
        else:
            return None

    def _other_slot(end_idx: int, partner_idx: int, ref_idx: int) -> str | None:
        end_atom = mol.GetAtomWithIdx(end_idx)
        heavy = [n for n in end_atom.GetNeighbors() if n.GetIdx() != partner_idx]
        if len(heavy) == 2:
            other = next((n for n in heavy if n.GetIdx() != ref_idx), None)
            return _slot_key(other) if other is not None else None
        if len(heavy) == 1:
            return "H" if end_atom.GetTotalNumHs() == 1 else "LP"
        return None

    other_a = _other_slot(a_idx, b_idx, ref_a_idx)
    other_b = _other_slot(b_idx, a_idx, ref_b_idx)
    if other_a is None or other_b is None:
        return None

    ref_a_key = _slot_key(mol.GetAtomWithIdx(ref_a_idx))
    ref_b_key = _slot_key(mol.GetAtomWithIdx(ref_b_idx))
    a_slots = [ref_a_key, other_a]
    if st in _DB_CIS:
        b_slots = [ref_b_key, other_b]
    else:
        b_slots = [other_b, ref_b_key]

    return {
        "a": _slot_key(mol.GetAtomWithIdx(a_idx)),
        "b": _slot_key(mol.GetAtomWithIdx(b_idx)),
        "a_slots": a_slots,
        "b_slots": b_slots,
        "a_broken": False,
        "b_broken": False,
    }


def _apply_db_frame_if_complete(
    mol: Chem.Mol, db: Chem.Bond, frame: dict
) -> bool:
    """Apply live STEREOE/STEREOZ to ``db`` if neither end has a vacancy.

    Returns True if live stereo was set on ``db``.
    """
    a_slots = frame["a_slots"]
    b_slots = frame["b_slots"]
    if _VACANCY in a_slots or _VACANCY in b_slots:
        db.SetStereo(Chem.BondStereo.STEREONONE)
        return False

    a_idx = db.GetBeginAtomIdx()
    b_idx = db.GetEndAtomIdx()
    # Align frame["a"]/frame["b"] with db's current begin/end atom order.
    if _slot_key(mol.GetAtomWithIdx(a_idx)) == frame["b"] and _slot_key(mol.GetAtomWithIdx(b_idx)) == frame["a"]:
        a_slots, b_slots = b_slots, a_slots

    ref_a = None
    for ia, key in enumerate(a_slots):
        idx_found = _find_nbr_idx_by_key(mol, a_idx, b_idx, key)
        if idx_found is not None:
            ref_a = (ia, idx_found)
            break

    ref_b = None
    for ib, key in enumerate(b_slots):
        idx_found = _find_nbr_idx_by_key(mol, b_idx, a_idx, key)
        if idx_found is not None:
            ref_b = (ib, idx_found)
            break

    if ref_a is None or ref_b is None:
        db.SetStereo(Chem.BondStereo.STEREONONE)
        return False

    ia, ref_a_idx = ref_a
    ib, ref_b_idx = ref_b
    db.SetStereoAtoms(ref_a_idx, ref_b_idx)
    db.SetStereo(Chem.BondStereo.STEREOZ if ia == ib else Chem.BondStereo.STEREOE)
    return True


def capture_pre_break_db_frames(
    mol: Chem.Mol, idx_a: int, idx_b: int
) -> dict[tuple[int, int], dict]:
    """Snapshot 2D frames of any E/Z double bonds attached to ``idx_a`` or ``idx_b``.

    Keyed by ``(db.GetBeginAtomIdx(), db.GetEndAtomIdx())`` because bond indices
    shift when ``RemoveBond`` runs while atom indices stay invariant.
    """
    captured: dict[tuple[int, int], dict] = {}
    for end_idx, dropped_idx in ((idx_a, idx_b), (idx_b, idx_a)):
        end_atom = mol.GetAtomWithIdx(end_idx)
        end_key = _slot_key(end_atom)
        dropped_key = _slot_key(mol.GetAtomWithIdx(dropped_idx))
        for db in end_atom.GetBonds():
            if db.GetBondType() != Chem.BondType.DOUBLE:
                continue
            pair = (db.GetBeginAtomIdx(), db.GetEndAtomIdx())
            if pair in captured:
                frame = captured[pair]
                if frame.get("ambiguous"):
                    continue
            else:
                frame = _read_db_frame(mol, db)
                if frame is None:
                    continue

            if end_key == frame["a"]:
                side = "a"
            elif end_key == frame["b"]:
                side = "b"
            else:
                continue

            if frame[f"{side}_broken"]:
                # Breaking a second substituent on the SAME end of the double bond -> ambiguous.
                captured[pair] = {"ambiguous": True}
                continue

            slots = list(frame[f"{side}_slots"])
            if dropped_key not in slots:
                continue
            slots = [_VACANCY if s == dropped_key else s for s in slots]
            frame[f"{side}_slots"] = slots
            frame[f"{side}_broken"] = True
            captured[pair] = frame
    return captured


def apply_post_break_db_frames(
    mol: Chem.Mol, captured: dict[tuple[int, int], dict]
) -> None:
    """Restore or store 2D double-bond retention frames after ``break_bond`` sanitizes."""
    if not captured:
        return
    need_refresh = False
    for (u, v), frame in captured.items():
        db = mol.GetBondBetweenAtoms(u, v)
        if db is None or db.GetBondType() != Chem.BondType.DOUBLE:
            continue
        if frame.get("ambiguous"):
            clear_db_frame(db)
            db.SetStereo(Chem.BondStereo.STEREONONE)
            need_refresh = True
            continue

        # Map each side ("a", "b") to its atom index in `mol`.
        u_key = _slot_key(mol.GetAtomWithIdx(u))
        side_idx = {"a": u, "b": v} if u_key == frame["a"] else {"a": v, "b": u}
        partner_idx = {"a": side_idx["b"], "b": side_idx["a"]}

        for side in ("a", "b"):
            slots = frame[f"{side}_slots"]
            if _VACANCY not in slots:
                continue
            other_slot = next(s for s in slots if s != _VACANCY)
            end_atom = mol.GetAtomWithIdx(side_idx[side])
            heavy_cnt = sum(
                1 for n in end_atom.GetNeighbors() if n.GetIdx() != partner_idx[side]
            )
            # Trisubstituted -> disubstituted: the other slot is a heavy group
            # and the refilled H directly occupies the vacated 2D slot.
            if (
                other_slot not in ("H", "LP", _VACANCY)
                and heavy_cnt == 1
                and end_atom.GetTotalNumHs() == 1
            ):
                frame[f"{side}_slots"] = ["H" if s == _VACANCY else s for s in slots]

        db.SetProp(_DB_FRAME_PROP, json.dumps(frame))
        _apply_db_frame_if_complete(mol, db, frame)
        need_refresh = True

    if need_refresh:
        refresh_double_bond_dirs(mol)


def restore_db_frame_on_attach(
    mol: Chem.Mol, idx: int, new_nbr_idx: int, order: int
) -> None:
    """Fill a pending 2D double-bond vacancy on ``idx`` when a single bond to ``new_nbr_idx`` is added."""
    atom = mol.GetAtomWithIdx(idx)
    end_key = _slot_key(atom)
    new_key = _slot_key(mol.GetAtomWithIdx(new_nbr_idx))
    need_refresh = False

    for db in atom.GetBonds():
        if db.GetBondType() != Chem.BondType.DOUBLE or not db.HasProp(_DB_FRAME_PROP):
            continue
        if order != 1:
            clear_db_frame(db)
            db.SetStereo(Chem.BondStereo.STEREONONE)
            need_refresh = True
            continue

        try:
            frame = json.loads(db.GetProp(_DB_FRAME_PROP))
        except (ValueError, TypeError):
            clear_db_frame(db)
            continue

        if end_key == frame["a"]:
            side = "a"
        elif end_key == frame["b"]:
            side = "b"
        else:
            continue

        slots = list(frame[f"{side}_slots"])
        if _VACANCY in slots:
            slots = [new_key if s == _VACANCY else s for s in slots]
            frame[f"{side}_slots"] = slots
            frame[f"{side}_broken"] = False
        elif frame[f"{side}_broken"] and "H" in slots:
            # Trisubstituted -> disubstituted (H in vacated slot) -> re-substituted:
            # the incoming group replaces that H in the exact same 2D slot.
            slots = [new_key if s == "H" else s for s in slots]
            frame[f"{side}_slots"] = slots
            frame[f"{side}_broken"] = False
        else:
            continue

        _apply_db_frame_if_complete(mol, db, frame)
        if not frame["a_broken"] and not frame["b_broken"]:
            clear_db_frame(db)
        else:
            db.SetProp(_DB_FRAME_PROP, json.dumps(frame))
        need_refresh = True

    if need_refresh:
        refresh_double_bond_dirs(mol)
