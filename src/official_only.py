"""Derive official-only training data while preserving existing fold bytes."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from .contracts import file_digest, new_directory, write_json
from .data import validate_prepared


def derive(source, output):
    source, output = Path(source), Path(output)
    manifest = validate_prepared(source)
    output = new_directory(output)
    shutil.copy2(source / "train_folds.parquet", output / "train_folds.parquet")
    official = pd.read_parquet(output / "train_folds.parquet")
    official.iloc[:0].drop(columns="fold").to_parquet(output / "external_dedup.parquet", index=False)
    manifest.update(external_rows=0, external_revisions={}, counts={}, data_policy="official_only",
                    parent_manifest_sha256=file_digest(source / "manifest.json"))
    manifest["prepared_sha256"] = {name: file_digest(output / name) for name in
                                   ("train_folds.parquet", "external_dedup.parquet")}
    write_json(output / "manifest.json", manifest)
    validate_prepared(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(derive(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
