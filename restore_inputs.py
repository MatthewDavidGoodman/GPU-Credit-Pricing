"""Restore authorized input CSVs from the private replication archive, locally only."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Authorized Credit_Project.zip or data-only archive")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing local input files")
    args = parser.parse_args()
    with (ROOT / "INPUT_SCHEMAS.csv").open(newline="", encoding="utf-8") as f:
        required = [r["relative_path"] for r in csv.DictReader(f)]
    with zipfile.ZipFile(args.archive) as z:
        names = set(z.namelist())
        mapping = {}
        for rel in required:
            path = PurePosixPath(rel)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe input path: {rel}")
            hits = [n for n in names if n == rel or n.endswith("/" + rel)]
            canonical = "GPU_Credit_Project/" + rel
            if canonical in hits:
                hits = [canonical]
            elif rel in hits:
                hits = [rel]
            if len(hits) != 1:
                raise FileNotFoundError(f"Expected exactly one input for {rel}; found {hits}")
            mapping[rel] = hits[0]
        for rel, member in mapping.items():
            dest = ROOT / rel
            if dest.exists() and not args.overwrite:
                print(f"Keep existing {rel}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            print(f"Restored {rel}")
    print(f"Verified {len(required)} required input paths. Data remain local; do not commit.")

if __name__ == "__main__":
    main()
