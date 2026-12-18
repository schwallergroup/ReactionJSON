"""Tests for executor edge cases and diagnostic warnings.

Covers:
- Inferring attachment bond order from `*=` / `*#` fragments in `add_group`
- Cleaning chiral tags on atoms that become achiral under map-free symmetry
- Lowering hypervalent heteroatom bonds (S=O, S(=O)2, P=O) to normal valences
- Non-fatal diagnostic warnings for radicals, undefined E/Z bonds, and stereocenters
"""
import warnings

import pytest
from rdkit import Chem, RDLogger

from reactionjson import (
    ReactionWarning,
    apply_ops,
    apply_ops_with_warnings,
)
from reactionjson._chem import canonical, strip_maps
from reactionjson.executor import execute_ops_with_warnings
from reactionjson.ops.add_group import add_group

RDLogger.DisableLog("rdApp.*")


def _strip_naive(smiles: str) -> str:
    """Clear atom maps and render SMILES without re-running AssignStereochemistry."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


# ---------------------------------------------------------------------------
# add_group bond-order inference from `*=` / `*#`
# ---------------------------------------------------------------------------


def test_add_group_infers_double_bond_from_bracketed_fragment():
    mapped_product = "[CH3:1][CH2:2][CH3:3]"
    ops = [{"op": "add_group", "map_idx": 2, "fragment_smiles": "*=[O:101]"}]
    res, err, diag = execute_ops_with_warnings(
        ops, mapped_product, vocabulary="v2", kekulize=True
    )
    assert err is None, err
    assert diag == []
    assert canonical(res) == canonical("CC(=O)C")


def test_add_group_infers_double_bond_from_unbracketed_fragment():
    mapped_product = "[CH3:1][CH2:2][CH3:3]"
    res, err = apply_ops(
        [{"op": "add_group", "map_idx": 2, "fragment_smiles": "*=O"}],
        mapped_product,
    )
    assert err is None, err
    assert canonical(res) == canonical("CC(=O)C")


def test_add_group_infers_triple_bond_from_fragment():
    mapped_product = "[CH3:1][CH3:2]"
    res, err = apply_ops(
        [{"op": "add_group", "map_idx": 1, "fragment_smiles": "*#[N:101]"}],
        mapped_product,
    )
    assert err is None, err
    assert canonical(res) == canonical("CC#N")


def test_add_group_infers_methylidene_double_bond():
    mapped_product = "[CH3:1][CH2:2][OH:3]"
    res, err = apply_ops(
        [{"op": "add_group", "map_idx": 1, "fragment_smiles": "*=[CH2:101]"}],
        mapped_product,
    )
    assert err is None, err
    assert canonical(res) == canonical("C=CCO")


def test_add_group_rejects_explicit_order_disagreeing_with_fragment():
    mol = Chem.MolFromSmiles("CCC")
    with pytest.raises(ValueError, match="disagrees with explicit order=1"):
        add_group(mol, 1, "*=[O:101]", order=1)
    with pytest.raises(ValueError, match="disagrees with explicit order=1"):
        add_group(mol, 1, "*=O", order=1)
    with pytest.raises(ValueError, match="disagrees with explicit order=2"):
        add_group(mol, 0, "*#N", order=2)


def test_add_group_single_bond_fragment_with_explicit_order_two():
    mol = Chem.MolFromSmiles("CCO")
    out = add_group(mol, 0, "*[CH3]", order=2)
    assert Chem.MolToSmiles(out) == Chem.MolToSmiles(Chem.MolFromSmiles("C=CCO"))


def test_add_group_inferred_oxo_in_lactam_ring_opening():
    mapped_product = (
        "[CH3:1][C:2]([CH3:3])([CH3:4])[Si:5]([CH3:6])([CH3:7])[O:8][CH2:9][C:10]#[C:11]"
        "[CH2:12][N:13]1[CH:14]=[CH:15][C@@H:16]([c:17]2[cH:18][cH:19][cH:20][cH:21][c:22]2"
        "[N+:23](=[O:24])[O-:25])[CH2:26][C:27]1=[O:28]"
    )
    ops = [
        {"op": "break_bond", "map_a": 13, "map_b": 27},
        {"op": "add_group", "map_idx": 27, "fragment_smiles": "*[O:101][CH3:102]"},
        {"op": "break_bond", "map_a": 13, "map_b": 14},
        {"op": "break_bond", "map_a": 14, "map_b": 15},
        {"op": "add_group", "map_idx": 14, "fragment_smiles": "*=[O:103]"},
        {"op": "set_stereocenter", "map_idx": 16, "stereo": "R"},
    ]
    res, err, diag = apply_ops_with_warnings(ops, mapped_product)
    assert err is None, err
    assert diag == []
    assert canonical(res) == canonical(
        "CC(C)(C)[Si](C)(C)OCC#CCN.COC(=O)C[C@@H](CC=O)c1ccccc1[N+](=O)[O-]"
    )


# ---------------------------------------------------------------------------
# Map-free symmetry stereochemistry cleanup
# ---------------------------------------------------------------------------


def test_achiral_cleavage_clears_chiral_tag_on_mapped_output():
    # (R)-2-butanol -> achiral isopropanol + methane
    mapped_product = "[C@@H:1]([CH3:2])([CH2:3][CH3:4])[OH:5]"
    ops = [{"op": "break_bond", "map_a": 3, "map_b": 4}]
    res, err = apply_ops(ops, mapped_product)
    assert err is None, err
    assert "@" not in res
    assert _strip_naive(res) == canonical("C.CC(C)O")


def test_retro_diels_alder_clears_chiral_tag_on_symmetric_diene():
    mapped_product = (
        "[CH:1]#[C:2][C@@H:3]1[C@@H:4]([OH:5])[C@H:6]([CH3:7])[CH2:8][CH2:9][C@H:10]1"
        "[C:11](=[O:12])[C@H:13]1[C@H:14]([C:15](=[O:16])[O:17][CH3:18])[C@@:19]2([CH3:20])"
        "[C:21]([CH3:22])=[C:23]([CH3:24])[C:25]1([CH3:26])[C@@H:27]2[CH3:28]"
    )
    ops = [
        {"op": "break_bond", "map_a": 13, "map_b": 25},
        {"op": "break_bond", "map_a": 14, "map_b": 19},
        {"op": "break_bond", "map_a": 21, "map_b": 23},
        {"op": "add_bond", "map_a": 13, "map_b": 14},
        {"op": "add_bond", "map_a": 19, "map_b": 21},
        {"op": "add_bond", "map_a": 23, "map_b": 25},
        {"op": "set_bond_stereo", "map_a": 13, "map_b": 14, "stereo": "E", "map_ref_a": 11, "map_ref_b": 15},
    ]
    res, err = apply_ops(ops, mapped_product)
    assert err is None, err
    # Atom 27 is the symmetric C-H of pentamethylcyclopentadiene: must have no @/@@
    mol = Chem.MolFromSmiles(res)
    atom27 = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == 27)
    assert atom27.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
    assert _strip_naive(res) == canonical(
        "C#C[C@@H]1[C@@H](O)[C@H](C)CC[C@H]1C(=O)/C=C/C(=O)OC.CC1=C(C)C(C)C(C)=C1C"
    )


def test_retro_lactamization_clears_chiral_tag_on_symmetric_malonate():
    mapped_product = (
        "[CH3:1][CH2:2][O:3][C:4](=[O:5])[C@@:6]12[CH2:7][CH2:8][C@@H:9]3[N:10]"
        "([CH2:11][CH2:12][C@H:13]4[c:14]5[cH:15][cH:16][cH:17][cH:18][c:19]5"
        "[N:20]([S:21]([CH3:22])(=[O:23])=[O:24])[C@@:25]34[CH2:26][CH2:27]1)[C:28]2=[O:29]"
    )
    ops = [
        {"op": "break_bond", "map_a": 10, "map_b": 28},
        {"op": "add_group", "map_idx": 28, "fragment_smiles": "*[O:101][CH2:102][CH3:103]"},
    ]
    res, err = apply_ops(ops, mapped_product)
    assert err is None, err
    mol = Chem.MolFromSmiles(res)
    atom6 = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == 6)
    assert atom6.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
    expected = "CCOC(=O)C1(C(=O)OCC)CC[C@@H]2NCC[C@H]3c4ccccc4N(S(C)(=O)=O)[C@@]23CC1"
    assert _strip_naive(res) == canonical(expected)


def test_relative_ring_stereochemistry_is_preserved():
    # 1,4-dimethylcyclohexane has cis/trans relative stereo on C:2 and C:5
    mapped = "[CH3:1][C@H:2]1[CH2:3][CH2:4][C@@H:5]([CH3:6])[CH2:7][CH2:8]1"
    res, err = apply_ops([], mapped)
    assert err is None, err
    assert _strip_naive(res) == canonical("C[C@H]1CC[C@@H](C)CC1")


def test_strip_maps_cleans_achiral_chiral_tag():
    mol = Chem.MolFromSmiles("[C@@H:1]([CH3:2])([CH3:3])[OH:5]")
    unmapped = strip_maps(mol)
    assert unmapped.GetAtomWithIdx(0).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED


# ---------------------------------------------------------------------------
# Hypervalent heteroatom cleavage (sulfoxides, sulfones, phosphine oxides)
# ---------------------------------------------------------------------------


def test_sulfoxide_cleavage_yields_divalent_sulfide():
    mapped_product = "[CH3:1][S@@:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][cH:8][cH:9]1"
    ops = [
        {"op": "break_bond", "map_a": 2, "map_b": 3},
        {"op": "break_bond", "map_a": 2, "map_b": 3},
    ]
    res, err = apply_ops(ops, mapped_product)
    assert err is None, err
    assert canonical(res) == canonical("CSc1ccccc1.O")


def test_sulfoxide_cleavage_in_polycyclic_amide_yields_sulfide():
    mapped_product = (
        "[CH3:1][O:2][C:3](=[O:4])/[C:5]1=[CH:6]/[CH2:7][CH2:8][N:9]([C:10](=[O:11])"
        "[CH2:12][S:13](=[O:14])[c:15]2[cH:16][cH:17][cH:18][cH:19][cH:20]2)[CH2:21][CH2:22]"
        "[c:23]2[c:24]1[n:25]([C:26](=[O:27])[O:28][CH3:29])[c:30]1[cH:31][cH:32][cH:33][cH:34][c:35]21"
    )
    ops = [
        {"op": "break_bond", "map_a": 13, "map_b": 14},
        {"op": "break_bond", "map_a": 13, "map_b": 14},
    ]
    res, err = apply_ops(ops, mapped_product)
    assert err is None, err
    assert canonical(res) == canonical(
        "COC(=O)/C1=C/CCN(C(=O)CSc2ccccc2)CCc2c1n(C(=O)OC)c1ccccc21.O"
    )


def test_sulfone_and_phosphine_oxide_cleavage_drop_to_lower_neutral_valence():
    # Sulfone -> sulfoxide + H2O (valence 6 -> valence 4, not [SH2]=O)
    sulfone = "[CH3:1][S:2](=[O:3])(=[O:4])[CH3:5]"
    res, err = apply_ops(
        [{"op": "break_bond", "map_a": 2, "map_b": 3},
         {"op": "break_bond", "map_a": 2, "map_b": 3}],
        sulfone,
    )
    assert err is None, err
    assert canonical(res) == canonical("CS(=O)C.O")

    # Phosphine oxide -> phosphine + H2O (valence 5 -> valence 3, not [PH2])
    phos_ox = "[CH3:1][P:2](=[O:3])([CH3:4])[CH3:5]"
    res, err = apply_ops(
        [{"op": "break_bond", "map_a": 2, "map_b": 3},
         {"op": "break_bond", "map_a": 2, "map_b": 3}],
        phos_ox,
    )
    assert err is None, err
    assert canonical(res) == canonical("CP(C)C.O")


# ---------------------------------------------------------------------------
# Diagnostic warnings: newly introduced main-group radicals / carbenes
# ---------------------------------------------------------------------------


def test_radical_from_set_explicit_h_emits_warning_and_returns_result():
    mapped_product = "[CH3:1][CH2:2][CH3:3]"
    ops = [
        {"op": "set_explicit_h", "map_idx": 1, "n": 1},
        {"op": "set_explicit_h", "map_idx": 2, "n": 1},
        {"op": "add_bond", "map_a": 1, "map_b": 2},
    ]
    res, err, diag = execute_ops_with_warnings(
        ops, mapped_product, vocabulary="v2", kekulize=True
    )
    assert err is None
    assert canonical(res) == canonical("[C]=[C]C")
    rad_warns = [w for w in diag if "WARNING [radical]" in w]
    assert len(rad_warns) == 1
    assert "C:1 (2 rad)" in rad_warns[0]
    assert "C:2 (1 rad)" in rad_warns[0]
    order_warns = [w for w in diag if "WARNING [op_order]" in w]
    assert len(order_warns) == 2

    # Standard apply_ops emits ReactionWarning via Python's warnings module
    with pytest.warns(ReactionWarning, match=r"WARNING \[radical\].*C:1 \(2 rad\).*C:2 \(1 rad\)"):
        res2, err2 = apply_ops(ops, mapped_product)
    assert err2 is None
    assert res2 == res


def test_multiple_radicals_emit_warnings_while_adjacent_alkene_preserves_stereo():
    mapped_product = (
        "[CH3:1]/[CH:2]=[CH:3]/[C@@H:4]1[CH2:5][C@@H:6]2[N:7]([CH2:8][c:9]3[cH:10][cH:11]"
        "[cH:12][cH:13][cH:14]3)[C@H:15]([C:16](=[O:17])[O:18][CH3:19])[CH2:20][C@:21]23"
        "[C:22](=[C:23]1[C:24](=[O:25])[O:26][CH3:27])[NH:28][c:29]1[cH:30][cH:31][cH:32][cH:33][c:34]13"
    )
    ops = [
        {"op": "break_bond", "map_a": 21, "map_b": 6},
        {"op": "break_bond", "map_a": 22, "map_b": 23},
        {"op": "set_explicit_h", "map_idx": 21, "n": 0},
        {"op": "set_explicit_h", "map_idx": 22, "n": 0},
        {"op": "add_bond", "map_a": 21, "map_b": 22},
        {"op": "break_bond", "map_a": 7, "map_b": 6},
        {"op": "break_bond", "map_a": 23, "map_b": 4},
        {"op": "set_explicit_h", "map_idx": 4, "n": 1},
        {"op": "set_explicit_h", "map_idx": 5, "n": 1},
        {"op": "add_bond", "map_a": 4, "map_b": 5},
        {"op": "set_explicit_h", "map_idx": 6, "n": 1},
        {"op": "add_group", "map_idx": 6, "fragment_smiles": "*=[O:100]", "order": 2},
        {"op": "set_bond_stereo", "map_a": 4, "map_b": 5, "stereo": "E", "map_ref_a": 3, "map_ref_b": 6},
    ]
    res, err, diag = apply_ops_with_warnings(ops, mapped_product)
    assert err is None
    assert res is not None
    rad_warns = [w for w in diag if "WARNING [radical]" in w]
    assert len(rad_warns) == 1
    assert "C:4 (1 rad)" in rad_warns[0]
    assert "C:5 (1 rad)" in rad_warns[0]
    assert "C:6 (1 rad)" in rad_warns[0]
    # Adjacent untouched C:2=C:3 preserves its E geometry across add_bond(4, 5)
    assert not any("WARNING [bond_stereo]" in w and "C:2=C:3" in w for w in diag)


def test_preexisting_radicals_and_transition_metals_do_not_warn():
    # Pre-existing carbon radical carried through unchanged -> no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res, err = apply_ops([], "[CH2:1][CH3:2]")
    assert err is None and res is not None
    assert [w for w in caught if issubclass(w.category, ReactionWarning)] == []

    # Transition metal (Co) with unpaired electrons -> not flagged
    res, err, diag = apply_ops_with_warnings(
        [{"op": "break_bond", "map_a": 1, "map_b": 2}],
        "[Co:1][CH3:2]",
    )
    assert err is None and res is not None
    assert diag == []


def test_add_group_radical_warns_at_finalize_and_allows_ring_closure():
    # Bracketed fragment missing H succeeds with WARNING [radical] at finalize
    res, err, diag = apply_ops_with_warnings(
        [{"op": "add_group", "map_idx": 1, "fragment_smiles": "*[C:36](C)C"}],
        "[CH3:1][CH2:2][OH:3]",
    )
    assert err is None and res is not None
    assert len(diag) == 1
    assert "WARNING [radical]" in diag[0]
    assert "C:36 (1 rad)" in diag[0]
    assert "[CH:36]" in diag[0]

    # Multi-step ring closure: open-valence mapped carbon saturated by add_bond -> 0 warnings
    res_ring, err_ring, diag_ring = apply_ops_with_warnings(
        [
            {"op": "add_group", "map_idx": 1, "fragment_smiles": "*[C:101](C)C"},
            {"op": "add_bond", "map_a": 101, "map_b": 2},
        ],
        "[CH3:1][CH3:2]",
    )
    assert err_ring is None and res_ring is not None
    assert canonical(res_ring) == canonical("CC1(C)CC1")
    assert diag_ring == []

    # Transition-metal fragment via add_group succeeds with 0 warnings
    res_tm, err_tm, diag_tm = apply_ops_with_warnings(
        [{"op": "add_group", "map_idx": 1, "fragment_smiles": "*[Co:101]"}],
        "[CH3:1][CH3:2]",
    )
    assert err_tm is None and res_tm is not None
    assert diag_tm == []


def test_closed_shell_outputs_do_not_emit_stale_radical_warnings():
    # 1. Single-bond bracketed *[O:102] (1 rad in fragment) attached with order=2 -> ketone
    res_oxo, err_oxo, diag_oxo = apply_ops_with_warnings(
        [{"op": "add_group", "map_idx": 2, "fragment_smiles": "*[O:102]", "order": 2}],
        "[CH3:1][CH2:2][CH3:3]",
    )
    assert err_oxo is None and res_oxo is not None
    assert canonical(res_oxo) == canonical("CC(=O)C")
    assert diag_oxo == []

    # 2. Bracketed charged nitrogen fragment *[N+:100](=[O:101])[O-:102] -> nitroalkane
    res_nitro, err_nitro, diag_nitro = apply_ops_with_warnings(
        [{"op": "add_group", "map_idx": 1, "fragment_smiles": "*[N+:100](=[O:101])[O-:102]"}],
        "[CH3:1][CH3:2]",
    )
    assert err_nitro is None and res_nitro is not None
    assert canonical(res_nitro) == canonical("CC[N+](=O)[O-]")
    assert diag_nitro == []

    # 3. Bracketed *[N+:100](=[O:101]) attached with order=2 -> nitroso/iminium-like closed shell
    res_im, err_im, diag_im = apply_ops_with_warnings(
        [{"op": "add_group", "map_idx": 2, "fragment_smiles": "*[N+:100]([CH3:101])[CH3:102]", "order": 2}],
        "[CH3:1][CH2:2][CH3:3]",
    )
    assert err_im is None and res_im is not None
    assert canonical(res_im) == canonical("CC(C)=[N+](C)C")
    assert diag_im == []

    # 4. set_explicit_h(0) + add_bond forming a closed-shell aromatic indole ring
    #    must not trigger radical warnings on the aromatized carbons (C:21, C:22)
    mapped_indoline = (
        "[CH3:1]/[CH:2]=[CH:3]/[C@@H:4]1[CH2:5][C@@H:6]2[N:7]([CH2:8][c:9]3[cH:10][cH:11]"
        "[cH:12][cH:13][cH:14]3)[C@H:15]([C:16](=[O:17])[O:18][CH3:19])[CH2:20][C@:21]23"
        "[C:22](=[C:23]1[C:24](=[O:25])[O:26][CH3:27])[NH:28][c:29]1[cH:30][cH:31][cH:32][cH:33][c:34]13"
    )
    res_ar, err_ar, diag_ar = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 21, "map_b": 6},
            {"op": "break_bond", "map_a": 22, "map_b": 23},
            {"op": "set_explicit_h", "map_idx": 21, "n": 0},
            {"op": "set_explicit_h", "map_idx": 22, "n": 0},
            {"op": "add_bond", "map_a": 21, "map_b": 22},
        ],
        mapped_indoline,
    )
    assert err_ar is None and res_ar is not None
    assert not any("WARNING [radical]" in w for w in diag_ar)

    # 5. Re-parsing neutralizes stale NumRadicalElectrons even when an op mutates
    #    an atom whose radical flag wasn't cleared in-place by RDKit
    from unittest.mock import patch
    from reactionjson.ops.add_group import add_group as _real_add_group

    def _add_group_with_stale_rad(*args, **kwargs):
        out = _real_add_group(*args, **kwargs)
        for atom in out.GetAtoms():
            if atom.GetAtomMapNum() == 102:
                atom.SetNumRadicalElectrons(1)
        return out

    with patch("reactionjson.executor.add_group", side_effect=_add_group_with_stale_rad):
        res_stale, err_stale, diag_stale = apply_ops_with_warnings(
            [{"op": "add_group", "map_idx": 2, "fragment_smiles": "*[O:102]", "order": 2}],
            "[CH3:1][CH2:2][CH3:3]",
        )
    assert err_stale is None and res_stale is not None
    assert canonical(res_stale) == canonical("CC(=O)C")
    assert diag_stale == []


# ---------------------------------------------------------------------------
# Diagnostic warnings: undefined double-bond E/Z & tetrahedral stereocenters
# ---------------------------------------------------------------------------


def test_newly_formed_alkene_without_ez_geometry_emits_warning():
    # Retro-Diels-Alder forming acyclic C:13=C:14 without set_bond_stereo
    mapped_product = (
        "[CH:1]#[C:2][C@@H:3]1[C@@H:4]([OH:5])[C@H:6]([CH3:7])[CH2:8][CH2:9][C@H:10]1"
        "[C:11](=[O:12])[C@H:13]1[C@H:14]([C:15](=[O:16])[O:17][CH3:18])[C@@:19]2([CH3:20])"
        "[C:21]([CH3:22])=[C:23]([CH3:24])[C:25]1([CH3:26])[C@@H:27]2[CH3:28]"
    )
    ops_flat = [
        {"op": "break_bond", "map_a": 13, "map_b": 25},
        {"op": "break_bond", "map_a": 14, "map_b": 19},
        {"op": "break_bond", "map_a": 21, "map_b": 23},
        {"op": "add_bond", "map_a": 13, "map_b": 14},
        {"op": "add_bond", "map_a": 19, "map_b": 21},
        {"op": "add_bond", "map_a": 23, "map_b": 25},
    ]
    res, err, diag = apply_ops_with_warnings(ops_flat, mapped_product)
    assert err is None and res is not None
    bond_warns = [w for w in diag if "WARNING [bond_stereo]" in w]
    assert len(bond_warns) == 1
    assert "C:13=C:14" in bond_warns[0]
    assert "newly formed" in bond_warns[0]

    # Also emits via ReactionWarning on standard apply_ops
    with pytest.warns(ReactionWarning, match=r"WARNING \[bond_stereo\].*C:13=C:14"):
        apply_ops(ops_flat, mapped_product)

    # Once set_bond_stereo is added, no warnings remain
    ops_fixed = ops_flat + [
        {"op": "set_bond_stereo", "map_a": 13, "map_b": 14, "stereo": "E", "map_ref_a": 11, "map_ref_b": 15}
    ]
    res2, err2, diag2 = apply_ops_with_warnings(ops_fixed, mapped_product)
    assert err2 is None and res2 is not None
    assert diag2 == []


def test_lost_alkene_geometry_warns_while_small_rings_and_preexisting_do_not():
    # Lost existing E/Z geometry (reduce C=C then re-raise without set_bond_stereo)
    mapped = "[CH3:1]/[CH:2]=[CH:3]/[CH3:4]"
    ops = [
        {"op": "break_bond", "map_a": 2, "map_b": 3},
        {"op": "add_bond", "map_a": 2, "map_b": 3},
    ]
    res, err, diag = apply_ops_with_warnings(ops, mapped)
    assert err is None and res is not None
    assert any("WARNING [bond_stereo]" in w and "C:2=C:3" in w and "lost during ops" in w for w in diag)

    # Small ring (cyclohexene) double bond is NOT stereogenic -> no warning
    res_ring, err_ring, diag_ring = apply_ops_with_warnings(
        [{"op": "add_bond", "map_a": 1, "map_b": 2}],
        "[CH2:1]1[CH2:2][CH2:3][CH2:4][CH2:5][CH2:6]1",
    )
    assert err_ring is None and res_ring is not None
    assert diag_ring == []

    # Untouched pre-existing unspecified alkene -> no warning
    res_pre, err_pre, diag_pre = apply_ops_with_warnings([], "[CH3:1][CH:2]=[CH:3][CH3:4]")
    assert err_pre is None and res_pre is not None
    assert diag_pre == []


def test_lost_and_newly_created_unassigned_stereocenters_emit_warnings():
    # Single-bond substitution at a stereocenter now retains 3D geometry with zero warnings
    mapped = "[CH3:1][C@H:2]([NH2:3])[CH2:4][CH3:5]"
    ops_retain = [
        {"op": "break_bond", "map_a": 2, "map_b": 3},
        {"op": "add_group", "map_idx": 2, "fragment_smiles": "*[OH:101]"},
    ]
    res_ret, err_ret, diag_ret = apply_ops_with_warnings(ops_retain, mapped)
    assert err_ret is None and res_ret is not None
    assert diag_ret == []
    assert canonical(res_ret) == canonical("CC[C@@H](C)O.N") or canonical(res_ret) == canonical("CC[C@H](C)O.N")
    assert "@" in canonical(res_ret)

    # Lost stereo: breaking TWO bonds at the same stereocenter is geometrically
    # ambiguous, so chirality is cleared and WARNING [stereocenter] fires if
    # re-substituted without set_stereocenter.
    ops_two_breaks = [
        {"op": "break_bond", "map_a": 2, "map_b": 3},
        {"op": "break_bond", "map_a": 2, "map_b": 4},
        {"op": "add_group", "map_idx": 2, "fragment_smiles": "*[OH:101]"},
        {"op": "add_group", "map_idx": 2, "fragment_smiles": "*[Cl:102]"},
    ]
    res, err, diag = apply_ops_with_warnings(ops_two_breaks, mapped)
    assert err is None and res is not None
    sc_warns = [w for w in diag if "WARNING [stereocenter]" in w]
    assert len(sc_warns) == 1
    assert "C:2" in sc_warns[0]
    assert "was assigned in product, cleared during ops" in sc_warns[0]

    # Restoring chirality clears the warning
    res2, err2, diag2 = apply_ops_with_warnings(
        ops_two_breaks + [{"op": "set_stereocenter", "map_idx": 2, "stereo": "R"}],
        mapped,
    )
    assert err2 is None and res2 is not None
    assert diag2 == []

    # Newly created unassigned stereocenter: reduce 2-butanone C=O -> 2-butanol without R/S
    ketone = "[CH3:1][C:2](=[O:3])[CH2:4][CH3:5]"
    res_new, err_new, diag_new = apply_ops_with_warnings(
        [{"op": "break_bond", "map_a": 2, "map_b": 3}],
        ketone,
    )
    assert err_new is None and res_new is not None
    assert len(diag_new) == 1
    assert "WARNING [stereocenter]" in diag_new[0]
    assert "C:2" in diag_new[0]
    assert "newly created" in diag_new[0]


def test_explicitly_cleared_and_preexisting_unassigned_stereocenters_do_not_warn():
    # Explicit set_stereocenter(stereo=None) suppresses lost-stereo warning
    res, err, diag = apply_ops_with_warnings(
        [{"op": "set_stereocenter", "map_idx": 2, "stereo": None}],
        "[CH3:1][C@@H:2]([NH2:3])[C:4](=[O:5])[OH:6]",
    )
    assert err is None and res is not None
    assert diag == []

    # Pre-existing unassigned stereocenter left untouched -> no warning
    res2, err2, diag2 = apply_ops_with_warnings(
        [],
        "[CH3:1][CH:2]([OH:3])[CH2:4][CH3:5]",
    )
    assert err2 is None and res2 is not None
    assert diag2 == []


# ---------------------------------------------------------------------------
# Diagnostic warnings: set_explicit_h before bond operations on the same atom
# ---------------------------------------------------------------------------


def test_set_explicit_h_before_bond_op_on_same_atom_warns():
    # Before break_bond on the same atom -> warns once for that set_explicit_h
    sulfoxide = "[CH3:1][S@@:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][cH:8][cH:9]1"
    ops_before = [
        {"op": "set_explicit_h", "map_idx": 2, "n": 0},
        {"op": "break_bond", "map_a": 2, "map_b": 3},
        {"op": "break_bond", "map_a": 2, "map_b": 3},
    ]
    res, err, diag = apply_ops_with_warnings(ops_before, sulfoxide)
    assert err is None and res is not None
    order_warns = [w for w in diag if "WARNING [op_order]" in w]
    assert len(order_warns) == 1
    assert "atom 2" in order_warns[0]
    assert "break_bond" in order_warns[0]

    # Before add_group on the same atom -> warns
    res2, err2, diag2 = apply_ops_with_warnings(
        [
            {"op": "set_explicit_h", "map_idx": 1, "n": 1},
            {"op": "add_group", "map_idx": 1, "fragment_smiles": "*=[O:100]"},
        ],
        "[CH3:1][CH3:2]",
    )
    assert err2 is None and res2 is not None
    assert any("WARNING [op_order]" in w and "atom 1" in w and "add_group" in w for w in diag2)

    # After bond ops on the same atom -> no op_order warning
    res3, err3, diag3 = apply_ops_with_warnings(
        [
            {"op": "add_group", "map_idx": 1, "fragment_smiles": "*=[O:100]"},
            {"op": "set_explicit_h", "map_idx": 1, "n": 1},
        ],
        "[CH3:1][CH3:2]",
    )
    assert err3 is None and res3 is not None
    assert diag3 == []

    # Before a bond op on a DIFFERENT atom -> no op_order warning
    res4, err4, diag4 = apply_ops_with_warnings(
        [
            {"op": "set_explicit_h", "map_idx": 1, "n": 3},
            {"op": "add_bond", "map_a": 2, "map_b": 3},
        ],
        "[CH3:1][CH2:2][CH3:3]",
    )
    assert err4 is None and res4 is not None
    assert not any("WARNING [op_order]" in w for w in diag4)


# ---------------------------------------------------------------------------
# Tetrahedral geometric retention across break_bond + invert_stereocenter
# ---------------------------------------------------------------------------


def _cip_by_map(smiles: str, map_num: int) -> str | None:
    from rdkit.Chem import rdCIPLabeler

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    rdCIPLabeler.AssignCIPLabels(mol)
    atom = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() == map_num)
    return atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None


def _expected_3d_retention_cip(
    mapped_smiles: str, center_map: int, drop_map: int, replacement_atomic_num: int
) -> str:
    """Ground-truth CIP label obtained by replacing ``drop_map`` at the exact same 3D coordinate."""
    from rdkit.Chem import AllChem, rdCIPLabeler

    m = Chem.MolFromSmiles(mapped_smiles)
    m3d = Chem.AddHs(m)
    assert AllChem.EmbedMolecule(m3d, randomSeed=42) == 0
    Chem.AssignStereochemistryFrom3D(m3d)
    rw3d = Chem.RWMol(m3d)
    for atom in rw3d.GetAtoms():
        if atom.GetAtomMapNum() == drop_map:
            atom.SetAtomicNum(replacement_atomic_num)
            atom.SetAtomMapNum(0 if replacement_atomic_num == 1 else 101)
    gt = rw3d.GetMol()
    Chem.SanitizeMol(gt)
    Chem.AssignStereochemistryFrom3D(gt)
    gt = Chem.RemoveHs(gt)
    Chem.AssignStereochemistry(gt, force=True, cleanIt=True)
    rdCIPLabeler.AssignCIPLabels(gt)
    gt_c = next(a for a in gt.GetAtoms() if a.GetAtomMapNum() == center_map)
    return gt_c.GetProp("_CIPCode")


@pytest.mark.parametrize(
    "mapped,center_map,drop_maps",
    [
        ("[C@:1]([F:2])([Cl:3])([Br:4])[I:5]", 1, [2, 3, 4, 5]),
        ("[C@@:1]([F:2])([Cl:3])([Br:4])[I:5]", 1, [2, 3, 4, 5]),
        ("[F:1][C@:2]([Cl:3])([Br:4])[I:5]", 2, [1, 3, 4, 5]),
        ("[F:1][C@@:2]([Cl:3])([Br:4])[I:5]", 2, [1, 3, 4, 5]),
    ],
)
def test_quaternary_break_bond_retains_3d_geometry_for_h_and_substitution(
    mapped, center_map, drop_maps
):
    for drop_map in drop_maps:
        # 1. Quaternary -> tertiary (refilled H occupies the vacated bond slot)
        gt_h = _expected_3d_retention_cip(mapped, center_map, drop_map, 1)
        res_h, err_h, diag_h = apply_ops_with_warnings(
            [{"op": "break_bond", "map_a": center_map, "map_b": drop_map}],
            mapped,
        )
        assert err_h is None, err_h
        assert diag_h == []
        assert _cip_by_map(res_h, center_map) == gt_h

        # 2. Invert after break_bond flips to the opposite configuration
        res_inv, err_inv, diag_inv = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "invert_stereocenter", "map_idx": center_map},
            ],
            mapped,
        )
        assert err_inv is None, err_inv
        assert diag_inv == []
        assert _cip_by_map(res_inv, center_map) == ("S" if gt_h == "R" else "R")

        # 3. Quaternary -> break_bond -> add_group(*O) (unmapped fragment) retains 3D slot
        gt_o = _expected_3d_retention_cip(mapped, center_map, drop_map, 8)
        res_o, err_o, diag_o = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "add_group", "map_idx": center_map, "fragment_smiles": "*O"},
            ],
            mapped,
        )
        assert err_o is None, err_o
        assert diag_o == []
        assert _cip_by_map(res_o, center_map) == gt_o


@pytest.mark.parametrize(
    "mapped,center_map,drop_maps",
    [
        ("[F:1][C@H:2]([Cl:3])[Br:4]", 2, [1, 3, 4]),
        ("[F:1][C@@H:2]([Cl:3])[Br:4]", 2, [1, 3, 4]),
        ("[C@H:1]([F:2])([Cl:3])[Br:4]", 1, [2, 3, 4]),
        ("[C@@H:1]([F:2])([Cl:3])[Br:4]", 1, [2, 3, 4]),
    ],
)
def test_tertiary_break_bond_then_attach_retains_3d_geometry_across_all_slots(
    mapped, center_map, drop_maps
):
    for drop_map in drop_maps:
        # Replacing Cl (priority 2) with I (priority 1) flips CIP R<->S while
        # preserving the exact relative 3D positions of all four tetrahedral bonds.
        gt_cip = _expected_3d_retention_cip(mapped, center_map, drop_map, 53)

        # Mapped add_group
        res_m, err_m, diag_m = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "add_group", "map_idx": center_map, "fragment_smiles": "*[I:101]"},
            ],
            mapped,
        )
        assert err_m is None, err_m
        assert diag_m == []
        assert _cip_by_map(res_m, center_map) == gt_cip

        # Unmapped add_group (*I)
        res_u, err_u, diag_u = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "add_group", "map_idx": center_map, "fragment_smiles": "*I"},
            ],
            mapped,
        )
        assert err_u is None, err_u
        assert diag_u == []
        assert _cip_by_map(res_u, center_map) == gt_cip

        # Re-attaching via add_bond (break then re-form the same bond) restores exact original CIP
        orig_cip = _cip_by_map(mapped, center_map)
        res_b, err_b, diag_b = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "add_bond", "map_a": center_map, "map_b": drop_map},
            ],
            mapped,
        )
        assert err_b is None, err_b
        assert diag_b == []
        assert _cip_by_map(res_b, center_map) == orig_cip

        # Follow-up invert_stereocenter produces the exact inverted configuration (SN2)
        res_inv, err_inv, diag_inv = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "add_group", "map_idx": center_map, "fragment_smiles": "*[I:101]"},
                {"op": "invert_stereocenter", "map_idx": center_map},
            ],
            mapped,
        )
        assert err_inv is None, err_inv
        assert diag_inv == []
        assert _cip_by_map(res_inv, center_map) == ("S" if gt_cip == "R" else "R")


def test_ring_stereocenter_retention_and_relative_ring_inversion():
    # Exocyclic substitution on a cyclohexane stereocenter retains 3D geometry
    ring = "[F:1][C@@H:2]1[CH2:3][CH2:4][CH2:5][CH2:6][C@H:7]1[Cl:8]"
    gt_cip = _expected_3d_retention_cip(ring, 2, 1, 53)
    res, err, diag = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 1, "map_b": 2},
            {"op": "add_group", "map_idx": 2, "fragment_smiles": "*[I:101]"},
        ],
        ring,
    )
    assert err is None, err
    assert diag == []
    assert _cip_by_map(res, 2) == gt_cip

    # Relative-only stereocenter (1,4-dimethylcyclohexane, no CIP R/S):
    # invert_stereocenter flips trans <-> cis without needing R/S
    trans_cyc = "[CH3:1][C@H:2]1[CH2:3][CH2:4][C@@H:5]([CH3:6])[CH2:7][CH2:8]1"
    cis_cyc = "[CH3:1][C@@H:2]1[CH2:3][CH2:4][C@@H:5]([CH3:6])[CH2:7][CH2:8]1"
    res_flip, err_flip, diag_flip = apply_ops_with_warnings(
        [{"op": "invert_stereocenter", "map_idx": 2}],
        trans_cyc,
    )
    assert err_flip is None, err_flip
    assert diag_flip == []
    assert canonical(res_flip) == canonical(cis_cyc)
    assert canonical(res_flip) != canonical(trans_cyc)


def test_quaternary_double_break_clears_chirality_as_ambiguous():
    mapped = "[C@@:1]([F:2])([Cl:3])([Br:4])[I:5]"
    ops = [
        {"op": "break_bond", "map_a": 1, "map_b": 2},
        {"op": "break_bond", "map_a": 1, "map_b": 3},
        {"op": "add_group", "map_idx": 1, "fragment_smiles": "*[OH:101]"},
    ]
    res, err, diag = apply_ops_with_warnings(ops, mapped)
    assert err is None, err
    assert _cip_by_map(res, 1) is None
    assert any("WARNING [stereocenter]" in w and "C:1" in w for w in diag)


def test_tertiary_break_without_reattach_and_retro_aldol_stay_clean():
    # Breaking C2-N3 on tertiary C:2 leaves achiral CH2 with no @ and no warnings
    mapped = "[CH3:1][C@H:2]([NH2:3])[CH2:4][CH3:5]"
    res, err, diag = apply_ops_with_warnings(
        [{"op": "break_bond", "map_a": 2, "map_b": 3}],
        mapped,
    )
    assert err is None, err
    assert diag == []
    assert "@" not in res
    assert canonical(res) == canonical("CCCC.N")

    # Retro-aldol: break C-C at chiral C-OH then raise C-O to C=O -> planar aldehyde, no warning
    aldol = "[CH3:1][C@H:2]([OH:3])[CH2:4][C:5](=[O:6])[CH3:7]"
    res_aldol, err_aldol, diag_aldol = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 2, "map_b": 4},
            {"op": "add_bond", "map_a": 2, "map_b": 3},
        ],
        aldol,
    )
    assert err_aldol is None, err_aldol
    assert diag_aldol == []
    assert "@" not in res_aldol
    assert canonical(res_aldol) == canonical("CC=O.CC(=O)C")


# ---------------------------------------------------------------------------
# Double-bond (E/Z) 2D geometric retention across break_bond + add_group/add_bond
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mapped,expected_br",
    [
        ("[CH3:1]/[CH:2]=[CH:3]/[CH3:4]", "C/C=C/Br.C"),
        ("[CH3:1]/[CH:2]=[CH:3]\\[CH3:4]", "C/C=C\\Br.C"),
    ],
)
def test_disubstituted_alkene_vinyl_substitution_retains_geometry(mapped, expected_br):
    # Mapped add_group
    res_m, err_m, diag_m = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 4},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[Br:101]"},
        ],
        mapped,
    )
    assert err_m is None, err_m
    assert diag_m == []
    assert canonical(res_m) == canonical(expected_br)

    # Unmapped add_group (*Br)
    res_u, err_u, diag_u = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 4},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*Br"},
        ],
        mapped,
    )
    assert err_u is None, err_u
    assert diag_u == []
    assert canonical(res_u) == canonical(expected_br)

    # Break then re-form the exact same bond via add_bond restores original E/Z
    res_b, err_b, diag_b = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 4},
            {"op": "add_bond", "map_a": 3, "map_b": 4},
        ],
        mapped,
    )
    assert err_b is None, err_b
    assert diag_b == []
    assert canonical(res_b) == canonical(mapped)


def test_trisubstituted_alkene_break_and_replace_retain_2d_slots():
    # C:1 is TRANS to Me:4 and CIS to Cl:5
    trisub = "[CH3:1]/[CH:2]=[C:3](/[CH3:4])[Cl:5]"

    # Break Me:4 (the bond carrying `/`!) -> H occupies Me:4's slot, so C:1 stays CIS to Cl:5
    res_a, err_a, diag_a = apply_ops_with_warnings(
        [{"op": "break_bond", "map_a": 3, "map_b": 4}],
        trisub,
    )
    assert err_a is None, err_a
    assert diag_a == []
    assert canonical(res_a) == canonical("C/C=C\\Cl.C")

    # Break Cl:5 -> H occupies Cl:5's slot, so C:1 stays TRANS to Me:4
    res_b, err_b, diag_b = apply_ops_with_warnings(
        [{"op": "break_bond", "map_a": 3, "map_b": 5}],
        trisub,
    )
    assert err_b is None, err_b
    assert diag_b == []
    assert canonical(res_b) == canonical("C/C=C/C.Cl")

    # Replace Me:4 with Br:101 -> C:1 stays TRANS to Br:101 and CIS to Cl:5
    # (CIP flips Z -> E because Br > Cl while Cl > Me, but 2D geometry is retained!)
    res_c, err_c, diag_c = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 4},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[Br:101]"},
        ],
        trisub,
    )
    assert err_c is None, err_c
    assert diag_c == []
    assert canonical(res_c) == canonical("C/C=C(/Br)Cl.C")

    # Replace Cl:5 with Br:101 -> C:1 stays CIS to Br:101 and TRANS to Me:4
    res_d, err_d, diag_d = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 5},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[Br:101]"},
        ],
        trisub,
    )
    assert err_d is None, err_d
    assert diag_d == []
    assert canonical(res_d) == canonical("C/C=C(/C)Br.Cl")


def test_tetrasubstituted_alkene_retains_2d_slots_for_all_four_substituents():
    # F:1 is TRANS to Br:5, CIS to I:6; Cl:3 is CIS to Br:5, TRANS to I:6
    tetra = "[F:1]/[C:2]([Cl:3])=[C:4](/[Br:5])[I:6]"

    cases = [
        # (center_map, drop_map, expected_h_smiles, expected_o_smiles)
        (2, 1, "Cl/C=C(\\Br)I.F", "O/C(Cl)=C(/Br)I.F"),
        (2, 3, "F/C=C(/Br)I.Cl", "F/C(O)=C(/Br)I.Cl"),
        (4, 5, "F/C(Cl)=C\\I.Br", "F/C(Cl)=C(/O)I.Br"),
        (4, 6, "F/C(Cl)=C/Br.I", "F/C(Cl)=C(/Br)O.I"),
    ]
    for center_map, drop_map, exp_h, exp_o in cases:
        res_h, err_h, diag_h = apply_ops_with_warnings(
            [{"op": "break_bond", "map_a": center_map, "map_b": drop_map}],
            tetra,
        )
        assert err_h is None, err_h
        assert diag_h == []
        assert canonical(res_h) == canonical(exp_h)

        res_o, err_o, diag_o = apply_ops_with_warnings(
            [
                {"op": "break_bond", "map_a": center_map, "map_b": drop_map},
                {"op": "add_group", "map_idx": center_map, "fragment_smiles": "*O"},
            ],
            tetra,
        )
        assert err_o is None, err_o
        assert diag_o == []
        assert canonical(res_o) == canonical(exp_o)


@pytest.mark.parametrize(
    "mapped,expected",
    [
        ("[CH3:1]/[CH:2]=[CH:3]/[CH3:4]", "Cl/C=C/Br.C.C"),
        ("[CH3:1]/[CH:2]=[CH:3]\\[CH3:4]", "Cl/C=C\\Br.C.C"),
    ],
)
def test_alkene_swapping_one_substituent_on_each_end_retains_geometry(mapped, expected):
    ops = [
        {"op": "break_bond", "map_a": 1, "map_b": 2},
        {"op": "break_bond", "map_a": 3, "map_b": 4},
        {"op": "add_group", "map_idx": 2, "fragment_smiles": "*[Cl:101]"},
        {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[Br:102]"},
    ]
    res, err, diag = apply_ops_with_warnings(ops, mapped)
    assert err is None, err
    assert diag == []
    assert canonical(res) == canonical(expected)


def test_conjugated_diene_and_oxime_retain_geometry():
    # Conjugated (E,E)-2,4-hexadiene: swap terminal methyl for Br -> both bonds stay E
    diene = "[CH3:1]/[CH:2]=[CH:3]/[CH:4]=[CH:5]/[CH3:6]"
    res_sub, err_sub, diag_sub = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 5, "map_b": 6},
            {"op": "add_group", "map_idx": 5, "fragment_smiles": "*[Br:101]"},
        ],
        diene,
    )
    assert err_sub is None, err_sub
    assert diag_sub == []
    assert canonical(res_sub) == canonical("C/C=C/C=C/Br.C")

    # Breaking terminal methyl without re-attach leaves terminal =CH2 while preserving C2=C3 E
    res_term, err_term, diag_term = apply_ops_with_warnings(
        [{"op": "break_bond", "map_a": 5, "map_b": 6}],
        diene,
    )
    assert err_term is None, err_term
    assert diag_term == []
    assert canonical(res_term) == canonical("C/C=C/C=C.C")

    # Oxime C=N-OH -> C=N-Cl retains E geometry
    oxime = "[CH3:1]/[CH:2]=[N:3]/[OH:4]"
    res_ox, err_ox, diag_ox = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 4},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[Cl:101]"},
        ],
        oxime,
    )
    assert err_ox is None, err_ox
    assert diag_ox == []
    assert canonical(res_ox) == canonical("C/C=N/Cl.O")


def test_alkene_two_breaks_on_same_end_clears_stereo_and_symmetric_cleans_dirs():
    trisub = "[CH3:1]/[CH:2]=[C:3](/[CH3:4])[Cl:5]"

    # Breaking BOTH substituents on C:3 is geometrically ambiguous -> stereo cleared + warns
    res_amb, err_amb, diag_amb = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 4},
            {"op": "break_bond", "map_a": 3, "map_b": 5},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[Br:101]"},
        ],
        trisub,
    )
    assert err_amb is None, err_amb
    assert "/" not in res_amb and "\\" not in res_amb
    assert any("WARNING [bond_stereo]" in w and "C:2=C:3" in w for w in diag_amb)

    # Replacing Cl:5 with methyl creates symmetric CC=C(C)C -> map-free cleanup strips `/`
    res_sym, err_sym, diag_sym = apply_ops_with_warnings(
        [
            {"op": "break_bond", "map_a": 3, "map_b": 5},
            {"op": "add_group", "map_idx": 3, "fragment_smiles": "*[CH3:101]"},
        ],
        trisub,
    )
    assert err_sym is None, err_sym
    assert diag_sym == []
    assert "/" not in res_sym and "\\" not in res_sym
    assert _strip_naive(res_sym) == canonical("CC=C(C)C.Cl")


@pytest.mark.parametrize(
    "mapped,expected_raised,expected_diene_e",
    [
        ("[CH3:1]/[CH:2]=[CH:3]/[CH2:4][CH3:5]", "C/C=C/C=C", None),
        ("[CH3:1]/[CH:2]=[CH:3]\\[CH2:4][CH3:5]", "C/C=C\\C=C", None),
        ("[CH3:1]/[CH:2]=[CH:3]/[CH2:4][CH2:5][CH3:6]", "C/C=C/C=CC", "C/C=C/C=C/C"),
        ("[CH3:1]/[CH:2]=[CH:3]\\[CH2:4][CH2:5][CH3:6]", "C/C=C\\C=CC", "C/C=C\\C=C\\C"),
    ],
)
def test_bond_order_raise_next_to_ez_alkene_preserves_adjacent_geometry(
    mapped, expected_raised, expected_diene_e
):
    # Raising allylic C4-C5 -> C4=C5 must NOT wipe E/Z on untouched C2=C3
    res, err, diag = apply_ops_with_warnings(
        [{"op": "add_bond", "map_a": 4, "map_b": 5}],
        mapped,
    )
    assert err is None, err
    assert canonical(res) == canonical(expected_raised)
    assert not any("C:2=C:3" in w for w in diag)

    if expected_diene_e is not None:
        res2, err2, diag2 = apply_ops_with_warnings(
            [
                {"op": "add_bond", "map_a": 4, "map_b": 5},
                {"op": "set_bond_stereo", "map_a": 4, "map_b": 5, "stereo": "E", "map_ref_a": 3, "map_ref_b": 6},
            ],
            mapped,
        )
        assert err2 is None, err2
        assert diag2 == []
        assert canonical(res2) == canonical(expected_diene_e)


@pytest.mark.parametrize(
    "diene,ops,expected",
    [
        # Lower C4=C5 pi bond -> C4-C5 while preserving C2=C3 (E)
        ("[CH3:1]/[CH:2]=[CH:3]/[CH:4]=[CH:5]/[CH3:6]", [{"op": "break_bond", "map_a": 4, "map_b": 5}], "C/C=C/CCC"),
        # Lower C4=C5 pi bond -> C4-C5 while preserving C2=C3 (Z)
        ("[CH3:1]/[CH:2]=[CH:3]\\[CH:4]=[CH:5]/[CH3:6]", [{"op": "break_bond", "map_a": 4, "map_b": 5}], "C/C=C\\CCC"),
        # Raise C4=C5 -> C4#C5 (enyne) while preserving C2=C3 (E)
        ("[CH3:1]/[CH:2]=[CH:3]/[CH:4]=[CH:5]/[CH3:6]", [{"op": "add_bond", "map_a": 4, "map_b": 5}], "C/C=C/C#CC"),
        # Raise C4=C5 -> C4#C5 (enyne) while preserving C2=C3 (Z)
        ("[CH3:1]/[CH:2]=[CH:3]\\[CH:4]=[CH:5]/[CH3:6]", [{"op": "add_bond", "map_a": 4, "map_b": 5}], "C/C=C\\C#CC"),
    ],
)
def test_conjugated_diene_pi_bond_edit_preserves_adjacent_alkene_geometry(diene, ops, expected):
    res, err, diag = apply_ops_with_warnings(ops, diene)
    assert err is None, err
    assert diag == []
    assert canonical(res) == canonical(expected)
