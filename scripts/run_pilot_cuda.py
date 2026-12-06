"""Download pretrain_t2t_mini.jsonl, pack windows, and run the iWSP stub loop on CUDA.

This is the real MiniMind-pretrain pilot, not the synthetic smoke demo.
It does not call a paid API, does not train with backpropagation, and is not NCM-GPT1.
The corpus file is written under dataset/ and must not be committed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
CORPUS_NAME = "pretrain_t2t_mini.jsonl"
CORPUS_PATH = DATASET_DIR / CORPUS_NAME
EXPECTED_BYTES = 1_241_043_656
PACKED = ROOT / "cache" / "pilot.pt"
CONFIG = ROOT / "configs" / "pilot.yaml"
WRITER = ROOT / "ncm_iwsp" / "writers" / "stub.py"
OUT_DIR = ROOT / "runs" / "pilot"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def find_corpus() -> Path | None:
    candidates = [
        CORPUS_PATH,
        DATASET_DIR / "jingyaogong" / "minimind_dataset" / CORPUS_NAME,
    ]
    for path in DATASET_DIR.rglob(CORPUS_NAME) if DATASET_DIR.exists() else []:
        candidates.append(path)
    seen: set[Path] = set()
    for path in candidates:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        return path
    return None


def download_corpus() -> Path:
    existing = find_corpus()
    if existing is not None and existing.stat().st_size == EXPECTED_BYTES:
        print(f"using existing corpus: {existing} ({existing.stat().st_size} bytes)", flush=True)
        return existing
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    hf = shutil.which("hf") or shutil.which("huggingface-cli")
    if not hf:
        raise SystemExit("hf or huggingface-cli is required to download pretrain_t2t_mini.jsonl")
    if Path(hf).name.lower().startswith("huggingface"):
        cmd = [hf, "download", "jingyaogong/minimind_dataset", CORPUS_NAME, "--repo-type", "dataset", "--local-dir", str(DATASET_DIR)]
    else:
        cmd = [hf, "download", "jingyaogong/minimind_dataset", CORPUS_NAME, "--repo-type", "dataset", "--local-dir", str(DATASET_DIR)]
    run(cmd)
    path = find_corpus()
    if path is None:
        raise SystemExit(f"download finished but {CORPUS_NAME} was not found under {DATASET_DIR}")
    size = path.stat().st_size
    if size != EXPECTED_BYTES:
        print(f"warning: expected {EXPECTED_BYTES} bytes, got {size}", flush=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NCM-MiniMind-iWSP-pilot on CUDA with MiniMind pretrain data")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-pack", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    if args.skip_download:
        corpus = find_corpus()
        if corpus is None:
            raise SystemExit("no corpus found; omit --skip-download to fetch it")
    else:
        corpus = download_corpus()

    if not args.skip_pack or not PACKED.exists():
        PACKED.parent.mkdir(parents=True, exist_ok=True)
        pack_started = time.perf_counter()
        run([
            sys.executable, "-m", "ncm_iwsp", "pack",
            "--config", str(CONFIG),
            "--jsonl", str(corpus),
            "--out", str(PACKED),
        ])
        print(f"pack wall time: {time.perf_counter() - pack_started:.1f}s", flush=True)
    else:
        print(f"using existing packed cache: {PACKED}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    loop_started = time.perf_counter()
    run([
        sys.executable, "-m", "ncm_iwsp", "loop",
        "--config", str(CONFIG),
        "--packed", str(PACKED),
        "--writer", str(WRITER),
        "--iters", str(int(args.iters)),
        "--out", str(OUT_DIR),
        "--device", args.device,
    ])
    print(f"loop wall time: {time.perf_counter() - loop_started:.1f}s", flush=True)
    print(f"total wall time: {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
