"""Small chemistry helpers for the input forms: repeat unit -> oligomer, 2D depiction, PubChem name lookup.

Repeat units use the common polymer notation with two attachment points, e.g. PEG `*CCO*`, PET `*OCCOC(=O)c1ccc(cc1)C(=O)*`
(`[*]`, `[R]`, `[R1]` are accepted too - what drawing editors write). The oligomer joins `dp` copies head-to-tail and caps
both ends with hydrogen (with OH where the end atom is a carbonyl carbon: acid end, not aldehyde).
"""
import json, re, urllib.parse, urllib.request

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/Title,IUPACName,MolecularFormula,SMILES,ConnectivitySMILES/JSON"


class ChemError(ValueError):
    pass


def _rd():
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        return Chem
    except ImportError:
        raise ChemError("RDKit is not installed in this python (needed for SMILES input)")


def _stars(smiles):
    return re.sub(r"\[(?:R\d*|\*:?\d*|\d*\*)\]", "[*]", smiles.strip())


def mol(smiles):
    Chem = _rd()
    m = Chem.MolFromSmiles(_stars(smiles))
    if m is None:
        raise ChemError(f"not a valid SMILES: {smiles!r}")
    return m


def oligomer_from_unit(unit, dp):
    """'*CCO*', 3 -> 'CCOCCOCCO' : dp copies joined at the attachment points, ends capped with H."""
    Chem = _rd()
    dp = int(dp)
    if dp < 1:
        raise ChemError("dp must be >= 1")
    m = mol(unit)
    stars = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2:
        raise ChemError(f"a repeat unit needs exactly two attachment points (*), found {len(stars)} in {unit!r}")
    if any(m.GetAtomWithIdx(s).GetDegree() != 1 for s in stars):
        raise ChemError("each attachment point (*) must be bonded to exactly one atom")
    head, tail = [m.GetAtomWithIdx(s).GetNeighbors()[0].GetIdx() for s in stars]
    n = m.GetNumAtoms()
    rw = Chem.RWMol()
    for k in range(dp):
        rw.InsertMol(m)
    for k in range(dp - 1):                      # tail atom of copy k  -  head atom of copy k+1
        b = m.GetBondBetweenAtoms(stars[1], tail).GetBondType()
        rw.AddBond(k * n + tail, (k + 1) * n + head, b)
    def acyl(i):                                  # carbonyl carbon -> cap with OH (acid end), not H (aldehyde)
        a = m.GetAtomWithIdx(i)
        return a.GetSymbol() == "C" and any(bd.GetBondTypeAsDouble() == 2 and bd.GetOtherAtom(a).GetSymbol() == "O" for bd in a.GetBonds())
    caps = {stars[0]: 8 if acyl(head) else 1, stars[1]: 8 if acyl(tail) else 1}
    for k in range(dp):
        for s in stars:
            rw.GetAtomWithIdx(k * n + s).SetAtomicNum(caps[s])   # end caps; inner ones are removed below
            rw.GetAtomWithIdx(k * n + s).SetNoImplicit(False)
    inner = [k * n + stars[1] for k in range(dp - 1)] + [(k + 1) * n + stars[0] for k in range(dp - 1)]
    for i in sorted(inner, reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(Chem.RemoveHs(out))


def info(smiles, unit=False):
    """Validity, formula, heavy-atom count, 2D SVG of a molecule or of a repeat unit."""
    Chem = _rd()
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    m = mol(smiles)
    if unit:
        stars = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0)
        if stars != 2:
            raise ChemError(f"a repeat unit needs exactly two attachment points (*), found {stars}")
    d = rdMolDraw2D.MolDraw2DSVG(360, 240)
    o = d.drawOptions(); o.clearBackground = False; o.bondLineWidth = 2; o.addStereoAnnotation = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    hm = Chem.AddHs(m)
    elements = sorted({a.GetSymbol() for a in hm.GetAtoms() if a.GetAtomicNum() > 0})
    formula = rdMolDescriptors.CalcMolFormula(m)
    return dict(ok=True, smiles=Chem.MolToSmiles(m), formula=formula, elements=elements,
                natoms=sum(1 for a in hm.GetAtoms() if a.GetAtomicNum() > 0), svg=d.GetDrawingText())


def pubchem(name, timeout=10):
    """PubChem PUG REST name lookup (public-domain NIH data). Returns up to 5 hits."""
    q = urllib.parse.quote(name.strip())
    if not q:
        raise ChemError("empty name")
    req = urllib.request.Request(PUBCHEM.format(q), headers={"User-Agent": "bamprop-web (research use)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise ChemError(f"PubChem error {e.code}")
    except Exception as e:
        raise ChemError(f"PubChem not reachable: {e}")
    hits = []
    for p in data.get("PropertyTable", {}).get("Properties", [])[:5]:
        smi = p.get("SMILES") or p.get("IsomericSMILES") or p.get("ConnectivitySMILES") or p.get("CanonicalSMILES")
        hits.append(dict(cid=p.get("CID"), title=p.get("Title"), iupac=p.get("IUPACName"), formula=p.get("MolecularFormula"), smiles=smi,
                         url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{p.get('CID')}"))
    return hits
