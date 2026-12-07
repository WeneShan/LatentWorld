"""Immutable provenance, safe output paths and atomic sharding for prospective B* runs."""
import argparse
from collections import Counter
from functools import lru_cache
import getpass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

sys.dont_write_bytecode = True
# BLAS reads its environment at import time. Set the CLI option before the
# frozen IO module imports NumPy, while leaving library callers' settings alone.
if Path(sys.argv[0]).stem.startswith("bstar_run_"):
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--threads", type=int, default=1)
    threads = early.parse_known_args()[0].threads
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(threads)
from v5_experiment_io import ROOT, SEEDS, _rows, atomic_path, encode, file_lock, fingerprint

# Permit invoking the runners directly from the checkout, as well as from an installed package.
sys.path.insert(0, str(ROOT / "src"))
FROZEN_V5_HASH = "e8ee09ad5bdff87da98e95711be63f65962278e8f5ca7d0b2720953f7ac82699"
# Historical B* worker/aggregation fingerprints prior to post-audit L2 menu-equality certification:
# - 84624c41...: initial B* worker fingerprint across fresh_e1_e2 (15/15 shards), e4_occlusion (5/5 shards), and e5_timing seeds {41,42,43,45}.
# - 6a0dcfe9...: post-timing CPU-packed reference verification on e5_timing seed 44.
# - 1bc52bfa...: post-aggregation username-list cleanup in bstar_io._usernames().
PRE_TIEFIX_BSTAR_HASH = "84624c416adeb706276ca68d71a3920d7e5cf96e2dff4d237e9686fd7fa3d8d0"
TIEFIX_BSTAR_HASH = "6a0dcfe9f715b40b33eb3404078c23caf4e1ffa98a406cd6e741230f8fdd59e5"
PRE_L2CERT_BSTAR_HASH = "1bc52bfa16efa20b7a7a1b5a9ad4e08970f22e4ce8c9fff7a03fdeabff84818d"
L2CERT_V1_BSTAR_HASH = "edbe47e3fec9dcd684b5be22933cdbadd7b10c926e537b15afcce821c3886bd2"
L2CERT_V2_BSTAR_HASH = "5c25704b0d2d36c8fa3af764086708ff911674199c0d762e85a1809f7a7014c4"


def allowed_bstar_hashes():
    return {
        source_fingerprint(),
        PRE_TIEFIX_BSTAR_HASH,
        TIEFIX_BSTAR_HASH,
        PRE_L2CERT_BSTAR_HASH,
        L2CERT_V1_BSTAR_HASH,
        L2CERT_V2_BSTAR_HASH,
    }


def _verified_bstar_rows(path, expected_header):
    allowed_hashes = allowed_bstar_hashes()
    with path.open("rb") as stream:
        actual_header = json.loads(stream.readline())
    actual_bstar_hash = actual_header.get("options", {}).get("bstar_hash")
    if actual_bstar_hash not in allowed_hashes:
        raise ValueError(f"Incompatible shard B* fingerprint in {path}")
    matched_header = json.loads(encode(expected_header))
    matched_header["options"]["bstar_hash"] = actual_bstar_hash
    return actual_bstar_hash, _rows(path, matched_header)


def assert_frozen():
    if fingerprint() != FROZEN_V5_HASH:
        raise RuntimeError("Frozen V5 code/protocol fingerprint differs from the locked digest")


@lru_cache(maxsize=1)
def source_fingerprint():
    digest = hashlib.sha256()
    files = [*ROOT.glob("scripts/bstar_*.py"), ROOT / "docs/V5_BSTAR_PROTOCOL.md"]
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def ensure_writable(path):
    path = Path(path).resolve()
    protected = [ROOT / "runs/v5_shared_fits", *ROOT.glob("results/2026-12-06_v5_*"),
                 ROOT / "src/latentworld", ROOT / "docs/V5_PROTOCOL.md", *ROOT.glob("scripts/v5_*.py")]
    if any(path == p or p in path.parents for p in protected):
        raise ValueError("Output destination overlaps a protected V5 artifact")
    return path


def portable(value):
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, Path) or (isinstance(value, str) and value.startswith("/")):
        path = Path(value).resolve()
        value = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else "external/" + path.name
    if isinstance(value, str):
        for username in _usernames():
            if username:
                value = value.replace(username, "redacted")
        if "/gpfs/" in value:
            raise ValueError("Nonportable cluster path in result metadata")
    return value


@lru_cache(maxsize=1)
def _usernames():
    return {getpass.getuser(), ROOT.parent.name, Path.home().name}


def run_cli(experiment, worker, *, configure=None, report=None):
    assert_frozen()
    parser = argparse.ArgumentParser(description="Prospective B* " + experiment)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fit-dir", type=Path, default=ROOT / "runs/v5_shared_fits")
    parser.add_argument("--lock-dir", type=Path, default=ROOT / "runs/bstar_locks")
    parser.add_argument("--output-dir", type=Path)
    if configure:
        configure(parser)
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.shard_idx < args.num_shards:
        parser.error("Invalid shard or thread count")
    args.device = "cpu" if args.smoke else "cuda"
    directory = ROOT / ("outputs/bstar_smoke" if args.smoke else "results")
    args.output_dir = ensure_writable(args.output_dir or directory / ("2026-12-07_bstar_" + experiment))
    args.lock_dir = ensure_writable(args.lock_dir)
    args.code_hash = FROZEN_V5_HASH
    args.bstar_hash = source_fingerprint()
    options = portable({k: v for k, v in vars(args).items()
                        if k not in {"seed", "shard_idx", "aggregate", "output_dir"}})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.threads)

    def shard(seed, part):
        path = args.output_dir / "shards" / f"seed{seed}-part{part:04d}-of{args.num_shards:04d}.jsonl"
        return ensure_writable(path), dict(experiment=experiment, seed=seed, shard=part, options=options)

    if args.aggregate:
        seeds = (args.seed,) if args.seed is not None else ((41,) if args.smoke else SEEDS)
        suffix = "" if args.seed is None else f"-seed{args.seed}"
        data = ensure_writable(args.output_dir / f"rows{suffix}.jsonl")
        summary_file = ensure_writable(args.output_dir / f"summary{suffix}.json")
        counts = Counter()
        with file_lock(data.with_suffix(".lock")), tempfile.TemporaryDirectory() as stage:
            db = sqlite3.connect(str(Path(stage) / "sorted.sqlite"))
            try:
                db.execute("CREATE TABLE rows(seed INTEGER,id TEXT,data TEXT,PRIMARY KEY(seed,id)) WITHOUT ROWID")
                shard_hashes = {}
                for seed in seeds:
                    for i in range(args.num_shards):
                        path, header = shard(seed, i)
                        if not path.is_file():
                            parser.error(f"Missing shard {path.name}")
                        sh_hash, row_iter = _verified_bstar_rows(path, header)
                        shard_hashes[path.name] = sh_hash
                        for row in row_iter:
                            if row["seed"] != seed:
                                raise ValueError("Seed mismatch in shard")
                            db.execute("INSERT INTO rows VALUES(?,?,?)", (seed, row["row_id"], encode(row)))
                            counts[row.get("experiment", experiment)] += 1
                        db.commit()
                with atomic_path(data) as tmp:
                    with tmp.open("w") as out:
                        for (line,) in db.execute("SELECT data FROM rows ORDER BY seed,id"):
                            out.write(line + "\n")
                    with tmp.open() as stream:
                        stats = report(map(json.loads, stream), args) if report else {}
                with atomic_path(summary_file) as tmp:
                    tmp.write_text(encode(portable(dict(options=options, shard_bstar_hashes=shard_hashes,
                                                       seeds=seeds, counts=dict(counts),
                                                       rows=sum(counts.values()), report=stats))) + "\n")
            finally:
                db.close()
        print(f"{summary_file.name}: {sum(counts.values())} rows")
        return
    import torch
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Formal workers require an allocated GPU")
    args.seed = args.seed or SEEDS[0]
    path, header = shard(args.seed, args.shard_idx)
    with file_lock(path.with_suffix(".lock")):
        if path.exists():
            _, row_iter = _verified_bstar_rows(path, header)
            count = sum(1 for _ in row_iter)
        else:
            seen = set()
            digest = hashlib.sha256()
            with atomic_path(path) as tmp, tmp.open("wb") as out:
                out.write((encode(header) + "\n").encode())
                for row in worker(args):
                    key = row["row_id"]
                    if not isinstance(key, str) or not key or key in seen:
                        raise ValueError(f"Duplicate or invalid row ID {key}")
                    seen.add(key)
                    line = (encode(portable(dict(row, seed=args.seed))) + "\n").encode()
                    out.write(line)
                    digest.update(line)
                count = len(seen)
                out.write((encode(dict(_end=count, sha256=digest.hexdigest())) + "\n").encode())
    print(f"{path.name}: {count} rows")
