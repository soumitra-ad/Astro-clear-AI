"""Level 2 verification tests for AstroClearAI dataset_analysis deliverables."""

import csv
import json
import re
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parents[2] / "dataset_analysis"


def test_all_required_deliverables_exist() -> None:
    expected = [
        "DATASET_OVERVIEW.md",
        "DATASET_VISUAL_GUIDE.html",
        "dataset_report.md",
        "dataset_inventory.csv",
        "metadata_summary.csv",
        "calibration_inventory.csv",
        "corrupted_files.csv",
        "duplicate_files.csv",
        "dataset_statistics.json",
    ]
    for name in expected:
        p = ANALYSIS_DIR / name
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty: {name}"

    sample_dir = ANALYSIS_DIR / "sample_images"
    assert sample_dir.is_dir()
    pngs = list(sample_dir.glob("*.png"))
    assert len(pngs) >= 10


def test_dataset_statistics_invariants() -> None:
    stats = json.loads((ANALYSIS_DIR / "dataset_statistics.json").read_text(encoding="utf-8"))
    totals = stats["totals"]
    assert totals["total_files"] == 1167
    assert totals["fits_image_files"] == 1124
    assert totals["corrupted_image_files"] == 0
    assert totals["unique_celestial_targets"] == 22
    assert totals["calibration_master_files"] == 3
    assert totals["raw_light_frames"] == 1000
    assert totals["pixel_identical_duplicate_groups"] == 40
    assert totals["exact_byte_duplicate_groups"] == 0

    cal = stats["calibration"]
    assert cal["master_dark_contains_bias_pedestal"] is True
    assert cal["master_flat_needs_bias_sub_and_norm"] is True
    assert cal["master_bias_temp_c"] > 20.0
    assert cal["warm_iris_frames_gt_3c_delta"] > 30

    m33 = stats["m33_noise2noise"]
    assert m33["total_registered_files"] == 40
    assert m33["valid_registered_count"] == 39
    assert m33["n2n_feasible"] is True
    assert m33["center_crop_inter_half_psnr_db"] > 50.0

    splits = stats["splits"]
    assert splits["target_disjoint_verified"] is True
    assert splits["target_overlap_count"] == 0
    assert splits["cross_split_pixel_hash_count"] == 0
    assert sum(splits["split_frame_counts"].values()) == 1000


def test_csv_row_counts() -> None:
    with open(ANALYSIS_DIR / "dataset_inventory.csv", encoding="utf-8") as f:
        inv_rows = list(csv.DictReader(f))
    with open(ANALYSIS_DIR / "metadata_summary.csv", encoding="utf-8") as f:
        meta_rows = list(csv.DictReader(f))
    with open(ANALYSIS_DIR / "duplicate_files.csv", encoding="utf-8") as f:
        dup_rows = list(csv.DictReader(f))

    assert len(inv_rows) == 1167
    assert len(meta_rows) == 1124
    assert len(dup_rows) == 80


def test_visual_guide_html_links_and_topics() -> None:
    html = (ANALYSIS_DIR / "DATASET_VISUAL_GUIDE.html").read_text(encoding="utf-8")
    for required_topic in [
        "FITS",
        "Light Frame",
        "Dark Frame",
        "Flat Frame",
        "Bias Frame",
        "RGGB",
        "22",
        "Satellite",
        "Background",
        "Noise2Noise",
    ]:
        assert required_topic.lower() in html.lower(), f"Missing topic in guide: {required_topic}"

    img_srcs = re.findall(r'<img\s+src="([^"]+)"', html)
    assert len(img_srcs) >= 10
    for rel in img_srcs:
        img_path = ANALYSIS_DIR / rel
        assert img_path.is_file() and img_path.stat().st_size > 0, f"Broken image link: {rel}"
