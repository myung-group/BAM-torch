"""Structure elements vs model elements (bamprop/elements.py)."""
import pytest
from bamprop.elements import extend_model, structure_elements, smiles_elements, warning_text, ElementError

AL = dict(name="al", species=["Al", "Mg", "Si"], supported_elements="all")


def al_cfg(sub):
    return dict(system="aluminum", structure=dict(type="fcc", element="Al", substitute=sub))


def test_trained_elements_unchanged():
    m = extend_model(AL, al_cfg({"Mg": 0.03, "Si": 0.03}))
    assert m["species"] == ["Al", "Mg", "Si"] and "untrained_elements" not in m and warning_text(m) is None


def test_untrained_element_appended_with_warning():
    m = extend_model(AL, al_cfg({"Cu": 0.02, "Mg": 0.01}))
    assert m["species"] == ["Al", "Mg", "Si", "Cu"]            # trained order kept, new element appended
    assert m["untrained_elements"] == ["Cu"] and "NOT validated" in warning_text(m)
    assert AL["species"] == ["Al", "Mg", "Si"]                  # registry entry not mutated


def test_student_warning_is_stronger():
    m = extend_model(dict(AL, student=True), al_cfg({"Cu": 0.02}))
    assert "learned nothing" in warning_text(m)


def test_unsupported_element_refused():
    with pytest.raises(ElementError):
        extend_model(AL, al_cfg({"Pu": 0.02}))                  # beyond the 89-element pretraining table
    with pytest.raises(ElementError):
        extend_model(dict(AL, supported_elements=None), al_cfg({"Cu": 0.02}))   # default: only `species`


def test_smiles_and_quinone_elements():
    assert smiles_elements("O=C1C=CC(=O)C(Cl)=C1") >= {"C", "O", "Cl", "H"}
    assert structure_elements(dict(system="quinone", structure=dict(type="smiles", smiles="O=C1C=CC=CC1=O"))) >= {"C", "O", "H"}
