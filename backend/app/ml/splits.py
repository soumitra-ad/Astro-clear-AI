"""Strict target-disjoint 14/4/4 train/val/test split definitions and leakage guard."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

SplitName = Literal["train", "val", "test"]

CANONICAL_TARGET_MAP: dict[str, str] = {
    "Cocoon": "TARGET_IC5146_COCOON",
    "Cresent_Nebula": "TARGET_NGC6888_CRESCENT",
    "Dumbbell": "TARGET_M27_DUMBBELL",
    "M27_Dumbbell": "TARGET_M27_DUMBBELL",
    "Eagle_Nebula": "TARGET_M16_EAGLE",
    "Helix": "TARGET_NGC7293_HELIX",
    "Iris": "TARGET_NGC7023_IRIS",
    "Lagoon": "TARGET_M8_LAGOON",
    "M101": "TARGET_M101_PINWHEEL",
    "M12": "TARGET_M12_CLUSTER",
    "M13": "TARGET_M13_CLUSTER",
    "M28": "TARGET_M28_CLUSTER",
    "M31": "TARGET_M31_ANDROMEDA",
    "M33": "TARGET_M33_TRIANGULUM",
    "Traingulum": "TARGET_M33_TRIANGULUM",
    "M5": "TARGET_M5_CLUSTER",
    "M51": "TARGET_M51_WHIRLPOOL",
    "M63_Sunflower": "TARGET_M63_SUNFLOWER",
    "M71": "TARGET_M71_CLUSTER",
    "M82": "TARGET_M82_CIGAR",
    "NGC6823": "TARGET_NGC6823_CLUSTER",
    "Pacman": "TARGET_NGC281_PACMAN",
    "Trifid": "TARGET_M20_TRIFID",
    "Wizard_Nebula": "TARGET_NGC7380_WIZARD",
}

SPLIT_ASSIGNMENT: dict[str, SplitName] = {
    # Train: 14 distinct celestial targets (560 raw frames)
    "TARGET_IC5146_COCOON": "train",
    "TARGET_NGC6888_CRESCENT": "train",
    "TARGET_M16_EAGLE": "train",
    "TARGET_NGC7023_IRIS": "train",
    "TARGET_M8_LAGOON": "train",
    "TARGET_M5_CLUSTER": "train",
    "TARGET_M12_CLUSTER": "train",
    "TARGET_M28_CLUSTER": "train",
    "TARGET_M51_WHIRLPOOL": "train",
    "TARGET_M63_SUNFLOWER": "train",
    "TARGET_M71_CLUSTER": "train",
    "TARGET_M101_PINWHEEL": "train",
    "TARGET_NGC6823_CLUSTER": "train",
    "TARGET_NGC281_PACMAN": "train",
    # Val: 4 distinct targets (200 raw frames)
    "TARGET_M13_CLUSTER": "val",
    "TARGET_NGC7380_WIZARD": "val",
    "TARGET_M82_CIGAR": "val",
    "TARGET_M20_TRIFID": "val",
    # Test: 4 distinct targets (240 raw frames + M33 registered sequence)
    "TARGET_M31_ANDROMEDA": "test",
    "TARGET_M33_TRIANGULUM": "test",
    "TARGET_M27_DUMBBELL": "test",
    "TARGET_NGC7293_HELIX": "test",
}


def get_split_files(dataset_root: Path, split: SplitName) -> list[Path]:
    """Return sorted raw `.fits` light paths belonging strictly to `split`.

    Explicitly excludes Siril `.fit` duplicates in `M33/` and asserts zero
    target overlap across splits.
    """
    assert_target_disjoint()
    root = Path(dataset_root)
    files: list[Path] = []
    for folder, canon in sorted(CANONICAL_TARGET_MAP.items()):
        if SPLIT_ASSIGNMENT[canon] != split:
            continue
        fdir = root / folder
        if fdir.is_dir():
            files.extend(sorted(fdir.glob("*.fits")))
    return files


def assert_target_disjoint() -> None:
    """Verify train/val/test target sets are strictly pairwise disjoint."""
    by_split: dict[SplitName, set[str]] = {"train": set(), "val": set(), "test": set()}
    for canon, sp in SPLIT_ASSIGNMENT.items():
        by_split[sp].add(canon)
    assert len(by_split["train"] & by_split["val"]) == 0
    assert len(by_split["train"] & by_split["test"]) == 0
    assert len(by_split["val"] & by_split["test"]) == 0
    assert len(by_split["train"]) == 14
    assert len(by_split["val"]) == 4
    assert len(by_split["test"]) == 4
