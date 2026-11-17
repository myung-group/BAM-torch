"""Repeat unit -> oligomer, composition rounding (form helpers)."""
import pytest
rd = pytest.importorskip("rdkit")
from bamprop.chem_tools import oligomer_from_unit, info, ChemError
from bamprop.config import substitution_counts, suggest_supercell


def test_oligomer_joins_units_and_caps_ends():
    assert oligomer_from_unit("*CCO*", 3) == "CCOCCOCCO"
    assert oligomer_from_unit("[R]CCO[R1]", 2) == "CCOCCO"                     # drawing-editor attachment atoms
    pla = oligomer_from_unit("*OC(C)C(=O)*", 2)                                  # acyl end -> acid (OH), not aldehyde
    assert "C=O" not in pla.replace("C(=O)O", "") and pla.endswith("C(=O)O")


def test_unit_needs_two_attachment_points():
    with pytest.raises(ChemError):
        oligomer_from_unit("*CCO", 2)
    assert info("*CCO*", unit=True)["elements"] == ["C", "H", "O"]


def test_substitution_rounding_and_supercell_suggestion():
    c = substitution_counts(108, {"Mg": 0.03, "Cu": 0.004})
    assert c["Mg"]["n"] == 3 and abs(c["Mg"]["real_pct"] - 2.78) < 0.01 and c["Cu"]["n"] == 0
    assert suggest_supercell({"Cu": 0.004}) == [4, 4, 4]
