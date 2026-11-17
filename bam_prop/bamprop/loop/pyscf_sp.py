"""gpu4pyscf single point (energy + forces) of ONE non-periodic structure, for the learning loop.

    python pyscf_sp.py <folder>      <folder>/geometry.extxyz + <folder>/input.json  ->  <folder>/result.json

Runs in the pyscf python environment named by the site file (dft.pyscf.python), which need not have bamprop:
this file is copied next to the structure folders and imports only numpy, ase, pyscf and gpu4pyscf.
input.json = {"charge": int, "spin": int, "settings": {...}} where settings come from the DFT protocol
(data/dft/quinone_wb97mv.yaml) and reproduce run_gpu4pyscf.py of the quinone training data:
wB97M-V + VV10, def2-TZVPD (+ECP), def2-universal-jkfit density fitting, (99,590) grid.
A finished folder has result.json; result.json says whether the SCF converged.
"""
import json, os, sys, time
import numpy as np


def _cap_gpu_memory(gb):
    """Make gpu4pyscf size its density-fitting batches for `gb` GB instead of the whole card (the analytic gradient
    needs headroom, and other jobs may share the GPU). Best effort: module paths differ between gpu4pyscf versions."""
    if not gb or float(gb) <= 0:
        return
    cap = int(float(gb) * 1024 ** 3)
    try:
        import cupy
        cupy.get_default_memory_pool().set_limit(size=cap)
    except Exception:
        pass
    try:
        from gpu4pyscf.lib import cupy_helper
        orig = cupy_helper.get_avail_mem

        def capped(*a, **k):
            return min(orig(*a, **k), cap)
        for modname in ("gpu4pyscf.df.df", "gpu4pyscf.df.df_jk", "gpu4pyscf.df.grad.rhf", "gpu4pyscf.df.grad.rks", "gpu4pyscf.df.grad.uhf"):
            try:
                mod = __import__(modname, fromlist=["get_avail_mem"])
                if hasattr(mod, "get_avail_mem"):
                    mod.get_avail_mem = capped
            except Exception:
                pass
    except Exception:
        pass


def run(folder):
    from ase.io import read
    from ase.units import Hartree, Bohr
    from pyscf import gto
    import gpu4pyscf
    from gpu4pyscf import dft as gpu_dft
    folder = os.path.abspath(folder)
    inp = json.load(open(os.path.join(folder, "input.json")))
    s = inp["settings"]
    _cap_gpu_memory(s.get("mem_cap_gb", 0))
    a = read(os.path.join(folder, "geometry.extxyz"))
    atom = [(sym, tuple(float(x) for x in p)) for sym, p in zip(a.get_chemical_symbols(), a.get_positions())]
    mol = gto.M(atom=atom, basis=s["basis"], ecp=s.get("ecp"), charge=int(inp["charge"]), spin=int(inp.get("spin", 0)),
                unit="Angstrom", verbose=0, max_memory=int(s.get("max_memory_mb", 32000)))
    ks = gpu_dft.RKS if mol.spin == 0 else gpu_dft.UKS
    mf = ks(mol)
    mf.xc = s["xc"]
    if s.get("nlc"):
        mf.nlc = s["nlc"]
    mf.grids.atom_grid = tuple(int(x) for x in s["grid"])
    mf.grids.prune = None
    mf.nlcgrids.atom_grid = tuple(int(x) for x in s["nlcgrid"])
    n = mol.natm
    mf.conv_tol = n * float(s["conv_tol_per_atom"])
    mf.conv_tol_grad = np.sqrt(n) * float(s["conv_tol_grad_sqrt_atoms"])
    mf.max_cycle = int(s["max_cycle"])
    mf = mf.density_fit(auxbasis=s["auxbasis"])
    t0 = time.time()
    e = mf.kernel()
    converged = bool(mf.converged)
    g = mf.nuc_grad_method().kernel()
    e = float(getattr(e, "get", lambda: e)())
    g = np.asarray(getattr(g, "get", lambda: g)(), dtype=float)
    res = dict(converged=converged, energy_eV=e * Hartree, forces_eV_A=(-g * Hartree / Bohr).tolist(), n_atoms=int(n),
               charge=int(mol.charge), spin=int(mol.spin), seconds=round(time.time() - t0, 1),
               code=f"gpu4pyscf {getattr(gpu4pyscf, '__version__', '?')}", settings=s)
    with open(os.path.join(folder, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[pyscf_sp] {os.path.basename(folder)}: E = {res['energy_eV']:.6f} eV, converged={converged}, {res['seconds']} s", flush=True)
    return 0 if converged else 3


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__); sys.exit(2)
    sys.exit(run(sys.argv[1]))
