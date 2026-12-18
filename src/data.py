"""Dataset acquisition, verification, parsing, labeling, and engine splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import requests

ZENODO_RECORD_URL = "https://zenodo.org/records/15346912"
ZENODO_ZIP_URL = "https://zenodo.org/api/records/15346912/files/CMAPSSData.zip/content"
ZENODO_ZIP_MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
REQUIRED_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")

CMAPSS_COLUMNS = (
    ["engine_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_fd001_data(data_dir: Path | str = "data") -> dict[str, Path]:
    """Verify local FD001 files or download and extract only required FD001 files."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    resolved = {name: data_path / name for name in REQUIRED_FILES}
    if all(p.is_file() and p.stat().st_size > 0 for p in resolved.values()):
        return resolved

    downloads_dir = data_path / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    zip_path = downloads_dir / "CMAPSSData.zip"

    if not zip_path.is_file() or _file_md5(zip_path) != ZENODO_ZIP_MD5:
        response = requests.get(ZENODO_ZIP_URL, stream=True, timeout=60)
        response.raise_for_status()
        with zip_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        actual_md5 = _file_md5(zip_path)
        if actual_md5 != ZENODO_ZIP_MD5:
            raise ValueError(
                f"Checksum mismatch for {zip_path}: expected {ZENODO_ZIP_MD5}, got {actual_md5}"
            )

    with zipfile.ZipFile(zip_path, "r") as archive:
        member_map = {Path(name).name: name for name in archive.namelist()}
        missing = [req for req in REQUIRED_FILES if req not in member_map]
        if missing:
            raise FileNotFoundError(
                f"Required FD001 files missing from archive: {missing}"
            )
        for req in REQUIRED_FILES:
            with archive.open(member_map[req]) as src, resolved[req].open("wb") as dst:
                dst.write(src.read())

    return resolved


def parse_trajectory_file(path: Path | str) -> pd.DataFrame:
    """Parse a space-delimited C-MAPSS trajectory file and validate schema."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {file_path}")

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=CMAPSS_COLUMNS,
        engine="c",
    )
    if df.shape[1] != len(CMAPSS_COLUMNS):
        raise ValueError(
            f"Expected {len(CMAPSS_COLUMNS)} columns in {file_path}, found {df.shape[1]}"
        )
    if df.isna().any().any():
        raise ValueError(f"Unexpected missing values in {file_path}")

    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)
    return df


def parse_rul_file(path: Path | str) -> pd.DataFrame:
    """Parse C-MAPSS RUL_FD001.txt into a DataFrame indexed by 1-based engine_id."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"RUL file not found: {file_path}")

    rul = pd.read_csv(file_path, sep=r"\s+", header=None, names=["rul"])
    if rul.shape[1] != 1 or rul.isna().any().any():
        raise ValueError(f"Invalid RUL file format in {file_path}")
    rul["rul"] = rul["rul"].astype(int)
    rul.insert(0, "engine_id", np.arange(1, len(rul) + 1, dtype=int))
    return rul


def load_fd001_dataset(data_dir: Path | str = "data") -> dict[str, object]:
    """Ensure, parse, and summarize all three FD001 files."""
    files = ensure_fd001_data(data_dir)
    train_df = parse_trajectory_file(files["train_FD001.txt"])
    test_df = parse_trajectory_file(files["test_FD001.txt"])
    rul_df = parse_rul_file(files["RUL_FD001.txt"])

    if len(rul_df) != test_df["engine_id"].nunique():
        raise ValueError(
            f"RUL row count ({len(rul_df)}) does not match test engine count ({test_df['engine_id'].nunique()})"
        )

    summary = {
        "train_rows": int(len(train_df)),
        "train_engines": int(train_df["engine_id"].nunique()),
        "test_rows": int(len(test_df)),
        "test_engines": int(test_df["engine_id"].nunique()),
        "rul_rows": int(len(rul_df)),
    }
    return {
        "train_df": train_df,
        "test_df": test_df,
        "rul_df": rul_df,
        "summary": summary,
    }


def add_warning_labels(df: pd.DataFrame, horizon_cycles: int = 20) -> pd.DataFrame:
    """Label complete trajectories: positive when failure occurs in next 1..horizon cycles.

    Marks the failure cycle itself (cycles_to_failure == 0) via `is_failure_cycle`
    so training and evaluation exclude it while preserving full trajectory context
    for retrospective visualization.
    """
    out = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True).copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    out["failure_cycle"] = max_cycle.astype(int)
    out["cycles_to_failure"] = (max_cycle - out["cycle"]).astype(int)
    out["is_failure_cycle"] = out["cycles_to_failure"] == 0
    out["label"] = (
        (out["cycles_to_failure"] >= 1) & (out["cycles_to_failure"] <= horizon_cycles)
    ).astype(int)
    return out


def split_engines(
    engine_ids: np.ndarray | list[int],
    train_count: int = 60,
    val_count: int = 20,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Deterministically partition whole engine IDs into train, validation, and holdout."""
    unique_ids = np.sort(np.unique(np.asarray(engine_ids, dtype=int)))
    if train_count + val_count >= len(unique_ids):
        raise ValueError("Not enough engines for non-empty holdout split")

    rng = np.random.default_rng(seed)
    permuted = rng.permutation(unique_ids)

    splits = {
        "train": sorted(int(x) for x in permuted[:train_count]),
        "val": sorted(int(x) for x in permuted[train_count : train_count + val_count]),
        "holdout": sorted(int(x) for x in permuted[train_count + val_count :]),
    }

    s_train, s_val, s_hold = set(splits["train"]), set(splits["val"]), set(splits["holdout"])
    assert s_train.isdisjoint(s_val)
    assert s_train.isdisjoint(s_hold)
    assert s_val.isdisjoint(s_hold)
    return splits
