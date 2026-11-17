"""Build the replay set of a fine-tuning recipe from an existing labelled corpus (extxyz shards in class folders).

    python -m bamprop.loop.replay --src /data/.../extracted_corpus --n 3000 --out /data/.../replay/corpus_replay

The replay head keeps the foundation model anchored to its original labels while the target head learns the new
ones, so the sample is stratified: the same number of frames from every class folder, from randomly chosen shards
(a few frames per shard - neighbouring frames of one shard are strongly correlated).
Writes <out>_train.traj / <out>_valid.traj (90/10) and <out>.json (what was taken from where).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np


def sample_class(folder, n, rng, per_shard=5, max_atoms=None, neutral_only=True):
    from ase.io import read
    shards = sorted(Path(folder).glob("*.xyz")) + sorted(Path(folder).glob("*.extxyz"))
    rng.shuffle(shards)
    out, used = [], 0
    for sh in shards:
        if len(out) >= n:
            break
        try:
            fr = read(str(sh), index=":")
        except Exception:
            continue
        used += 1
        fr = [a for a in fr if a.calc is not None and (max_atoms is None or len(a) <= max_atoms)
              and (not neutral_only or (int(a.info.get("charge", 0)) == 0 and int(a.info.get("spin", 1)) == 1))]
        if not fr:
            continue
        for i in rng.choice(len(fr), size=min(per_shard, len(fr), n - len(out)), replace=False):
            a = fr[int(i)]
            a.info["replay_class"] = Path(folder).name
            a.info["replay_shard"] = sh.name
            out.append(a)
    return out, used


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="folder with one sub-folder per class, each holding extxyz shards with energy/forces")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--per-shard", type=int, default=5)
    p.add_argument("--max-atoms", type=int, default=None)
    p.add_argument("--seed", type=int, default=20260920)
    p.add_argument("--all-charges", action="store_true", help="keep charged / open-shell frames too (default: neutral singlets only)")
    a = p.parse_args(argv)
    from ase.io.trajectory import Trajectory
    rng = np.random.default_rng(a.seed)
    classes = sorted(d for d in Path(a.src).iterdir() if d.is_dir() and not d.name.startswith("_"))
    if not classes:
        sys.exit(f"no class folders under {a.src}")
    per = int(np.ceil(a.n / len(classes)))
    frames, summary = [], {}
    for c in classes:
        fr, used = sample_class(c, per, rng, per_shard=a.per_shard, max_atoms=a.max_atoms, neutral_only=not a.all_charges)
        summary[c.name] = dict(frames=len(fr), shards_read=used)
        print(f"[replay] {c.name}: {len(fr)} frames from {used} shards", flush=True)
        frames += fr
    idx = rng.permutation(len(frames)); nv = max(1, len(frames) // 10)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for name, ids in (("valid", idx[:nv]), ("train", idx[nv:])):
        t = Trajectory(f"{a.out}_{name}.traj", "w")
        for i in ids:
            t.write(frames[int(i)])
        t.close()
    with open(f"{a.out}.json", "w") as f:
        json.dump(dict(src=a.src, n=len(frames), n_train=len(frames) - nv, n_valid=nv, seed=a.seed, classes=summary), f, indent=1)
    print(f"[replay] wrote {len(frames) - nv} train / {nv} valid -> {a.out}_{{train,valid}}.traj", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
