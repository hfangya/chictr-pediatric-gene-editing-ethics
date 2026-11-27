"""Compare a repeated clean run with the archived V3.1 reference."""

import argparse
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops

from run_chictr_reanalysis_v3_1 import CORE_FILES, MAIN_FILES


EARLIER = "Earlier registration period"
LATER = "Later registration period"
FLOW = {
    "Query-level search hits": 69,
    "Duplicate/overlapping appearances across search queries removed": 24,
    "Unique registry records independently assessed": 45,
    "Initial agreements": 42,
    "Initial disagreements": 3,
    "Excluded records": 32,
    "Included in strict direct-in-vivo analysis": 13,
}
PROVENANCE_REPORTS = {
    "README_v3_1.md", "v2_v3_v3_1_comparison.md",
    "validation_report_v3_1.md", "idempotence_check_v3_1.json",
}


def require(condition, description):
    if not condition:
        raise SystemExit(f"Verification failed: {description}")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_image(reference, generated):
    """Compare decoded RGB pixels and independently check submission metadata."""
    with (Image.open(BytesIO(reference.read_bytes())) as frozen,
          Image.open(BytesIO(generated.read_bytes())) as current):
        require(current.mode == frozen.mode == "RGB", f"{generated.name} RGB")
        require(current.width == 2126 and current.size == frozen.size, f"{generated.name} dimensions")
        require(len(current.info["dpi"]) == 2 and all(abs(dpi - 300) < 0.05 for dpi in current.info["dpi"]),
                f"{generated.name} 300 dpi")
        if generated.suffix == ".tiff":
            require(current.tag_v2.get(259) == 5 and current.tag_v2.get(296) == 2,
                    f"{generated.name} LZW and inch resolution")
        require(ImageChops.difference(frozen, current).getbbox() is None, f"{generated.name} frozen pixels")


def verify_metrics(out):
    counts = {row["stage"]: int(row["count"]) for row in read_rows(out / "screening_flow_counts_v3_1.csv")}
    require(all(counts.get(label) == expected for label, expected in FLOW.items()), "screening counts")
    analysis = read_rows(out / "analysis_ready_v3_1.csv")
    require(len(analysis) == len({row["registration_id"] for row in analysis}) == 13, "strict cohort IDs")
    tests = read_rows(out / "inferential_tests_v3_1.csv")
    require(len(tests) == 4, "inferential table row count")
    comparisons = (
        ("Prospective registration", "5.0", "7.0", 0.462),
        ("IPD-sharing commitment = yes", "3.0", "1.0", 0.266),
        ("DSMB clearly reported present", "5.0", "2.0", 0.103),
    )
    fisher = {}
    rates = {}
    for row, (label, earlier, later, p_value) in zip(tests[:3], comparisons):
        require(row["test"] == "Fisher exact" and row["comparison"] == label, f"{label} method")
        require((float(row["earlier_numerator"]), float(row["later_numerator"]),
                 int(row["earlier_denominator"]), int(row["later_denominator"]))
                == (float(earlier), float(later), 6, 7), f"{label} n/N")
        p = float(row["p_value"])
        require(round(p, 3) == p_value, f"{label} p-value")
        rates[label] = {"earlier": f"{int(float(earlier))}/6", "later": f"{int(float(later))}/7"}
        fisher[label] = p

    intervals = {row["group"]: float(row["median"]) for row in read_rows(out / "table2a_long_v3_1.csv")
                 if row["variable"] == "approval_to_registration_interval_days"}
    require(intervals == {"Total": 35, EARLIER: 67, LATER: 17}, "interval medians")
    bounds = next(row for row in read_rows(out / "dsmb_sensitivity_analysis_v3_1.csv")
                  if row["group"] == LATER and row["scenario"] == "Possible range")
    later_bounds = [int(bounds[k]) for k in ("lower_numerator", "upper_numerator", "denominator")]
    require(later_bounds == [2, 5, 7], "Later DSMB sensitivity range")
    mw = tests[3]
    require(mw["test"] == "Mann–Whitney U" and mw["status"] == "not performed"
            and float(mw["total_valid_interval_n"]) == 13 < 30 and mw["p_value"] == mw["statistic"] == "",
            "Mann–Whitney U decision rule")
    return {
        "screening": {key: counts[key] for key in FLOW},
        "cohort_by_period": {
            period: sum(row["registration_period"] == period for row in analysis) for period in (EARLIER, LATER)},
        "rates": rates, "interval_medians_days": intervals, "later_dsmb_bounds": later_bounds,
        "fisher_exact_p": fisher, "mann_whitney_u": {"status": mw["status"], "n": 13, "threshold": 30},
    }


def verify(reference, out):
    evidence = {"exact_files": [], "figures": {}, "provenance_reports": sorted(PROVENANCE_REPORTS)}
    for name in sorted(set(MAIN_FILES) - PROVENANCE_REPORTS):
        baseline = reference / name
        require(baseline.is_file(), f"missing frozen reference {name}")
        candidate = out / baseline.name
        require(candidate.is_file(), f"missing {candidate.name}")
        exact = sha(candidate) == sha(baseline)
        if candidate.suffix in (".tiff", ".png"):
            verify_image(baseline, candidate)
            evidence["figures"][candidate.name] = {"pixel_match": True, "file_sha256_match": exact}
        else:
            require(exact, f"frozen analytical file {candidate.name}")
            evidence["exact_files"].append(candidate.name)
    for label in ("screening_flow", "interval_by_registration_period", "dsmb_status"):
        for suffix in (".png", ".tiff"):
            require(f"figure_{label}_v3_1{suffix}" in evidence["figures"], f"reference {label}{suffix}")
    require(evidence["exact_files"], "frozen analytical files present")
    metrics = verify_metrics(out)
    require(metrics["cohort_by_period"] == {EARLIER: 6, LATER: 7}, "strict period sizes")

    report = (out / "validation_report_v3_1.md").read_text(encoding="utf-8")
    pass_count = report.count("| PASS |")
    require(pass_count > 0 and "| FAIL |" not in report, "all validation checks PASS")
    repeat = json.loads((out / "idempotence_check_v3_1.json").read_text(encoding="utf-8"))
    require(repeat["all_match"] is True and set(repeat["files"]) == set(CORE_FILES), "idempotence all_match")
    for name, check in repeat["files"].items():
        require(check["match"] is True and check["first_sha256"] == check["second_sha256"] == sha(out / name),
                f"idempotence evidence for {name}")
    return dict(evidence, metrics=metrics, passed_validation_rows=pass_count,
                repeat_files_matched=len(repeat["files"]), all_match=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = verify(args.reference_dir, args.output_dir)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.json_out:
        args.json_out.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
