"""Elements of a run's structure vs the elements its model was fine-tuned on.

registry `species`            : elements the model was fine-tuned / validated on (also the LAMMPS type order)
registry `supported_elements` : elements the checkpoint can evaluate at all - `all` (every element of its species table,
                                e.g. the 89 MPtrj elements of a foundation-based model) or an explicit list. Default: `species`.

A structure element inside `supported_elements` but outside `species` is allowed with a warning: the run appends it to
the species list (type order of the run only), records it as `untrained_elements`, and the closed loop treats it as
novelty (DFT labels containing it -> fine-tuning -> the next model lists it in `species`). An element outside
`supported_elements` is refused.
"""
import os, re
from pathlib import Path

ORGANIC = ("Cl", "Br", "B", "C", "N", "O", "P", "S", "F", "I")
_BRACKET = re.compile(r"\[(?:\d+)?([A-Z][a-z]?|[a-z][a-z]?)")


def smiles_elements(smiles):
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return {a.GetSymbol() for a in mol.GetAtoms()} | ({"H"} if any(a.GetTotalNumHs() for a in mol.GetAtoms()) else set())
    except ImportError:
        pass
    out, s = set(), re.sub(r"\[[^\]]*\]", lambda m: " ", smiles)
    for m in _BRACKET.finditer(smiles):
        out.add(m.group(1).capitalize())
    i = 0
    while i < len(s):
        two, one = s[i:i + 2], s[i]
        if two in ("Cl", "Br"):
            out.add(two); i += 2; continue
        if one.upper() in ("B", "C", "N", "O", "P", "S", "F", "I") and one.isalpha():
            out.add(one.upper())
        i += 1
    return out | {"H"}


def _file_elements(path):
    from ase.io import read
    p = str(path)
    if os.path.isdir(p):
        syms = set()
        for f in sorted(Path(p).glob("*/complex.extxyz"))[:200]:
            syms |= set(read(str(f)).get_chemical_symbols())
        return syms
    if p.endswith((".data", ".lmp")):
        return None                       # element names are not in a LAMMPS data file: the builder maps types itself
    syms = set()
    for a in read(p, index=":"):
        syms |= set(a.get_chemical_symbols())
    return syms


def structure_elements(cfg):
    """Set of element symbols the run's structure will contain, or None when it cannot be known before building."""
    st, system = cfg.get("structure") or {}, cfg.get("system")
    if st.get("type") == "file":
        try:
            els = _file_elements(st["path"])
        except Exception:
            return None
    elif system == "aluminum":
        els = {st.get("element", "Al")} | set((st.get("substitute") or {}).keys())
    elif st.get("smiles"):
        els = smiles_elements(st["smiles"])
    else:
        return None
    if els is not None and system == "quinone":
        els = set(els) | {"C", "O"}           # the CO2 adduct
    return els


def supported(model):
    sup = model.get("supported_elements")
    if sup in (None, "", []):
        return set(model["species"])
    if str(sup).lower() == "all":
        from ase.data import chemical_symbols
        return set(chemical_symbols[1:90])    # the MPtrj species table (H .. Ac), what a foundation-based RACE embeds
    return set(sup) | set(model["species"])


class ElementError(ValueError):
    pass


def extend_model(model, cfg):
    """Return the model with species extended by the structure's new (supported) elements. Raises ElementError otherwise."""
    els = structure_elements(cfg)
    if not els:
        return model
    trained = list(model["species"])
    new = sorted(e for e in els if e not in trained)
    if not new:
        return model
    bad = [e for e in new if e not in supported(model)]
    if bad:
        raise ElementError(f"model '{model['name']}' cannot evaluate {', '.join(bad)} (fine-tuned on {', '.join(trained)}; "
                           f"supported_elements: {model.get('supported_elements') or 'same as species'})")
    m = dict(model)
    m["species"] = trained + new
    m["untrained_elements"] = new
    return m


def warning_text(model):
    new = model.get("untrained_elements") or []
    if not new:
        return None
    base = [e for e in model["species"] if e not in new]
    if model.get("student"):
        txt = (f"elements {', '.join(new)} are not in the training data of model '{model['name']}' (a distilled student trained on {', '.join(base)} "
               f"structures only): it has learned nothing about them - expect unreliable numbers (use the teacher model, or the closed loop)")
    else:
        txt = (f"elements {', '.join(new)} are not in the fine-tuning data of model '{model['name']}' (fine-tuned on {', '.join(base)}): "
               f"its predictions for them rest on the pretraining only and are NOT validated")
    return txt + ". With loop.enabled and the novelty trigger, the loop asks for DFT labels containing them."
