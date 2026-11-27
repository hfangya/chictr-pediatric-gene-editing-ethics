"""Reproduce the ChiCTR V3.1 analysis from the frozen, manually screened records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import textwrap
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.proportion import proportion_confint
from PIL import Image


ROOT = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
RAW = Path("raw_search_hits.csv")
SCREEN = Path("unique_records_screened_C2_final.csv")
DATA = Path("data")
OUT = Path("clean_run")
NOTEBOOK = ROOT / "chictr_reanalysis_2026-11-19_v3_1.ipynb"
HOLDS = {
    name: Path(f"reanalysis_2026-11-19{suffix}")
    for name, suffix in (("V1", ""), ("V2", "_v2"), ("V3", "_v3"))
}
EARLIER = "Earlier registration period"
LATER = "Later registration period"
TOTAL = "Total"
OUTSIDE = "Outside window or missing"
WINDOWS = {
    EARLIER: ("2018-03-01", "2023-02-28"),
    LATER: ("2023-03-01", "2026-07-31"),
}
SYMMETRIC = {EARLIER: ("2019-10-01", WINDOWS[EARLIER][1]), LATER: WINDOWS[LATER]}
CUTOFF_NOTE = (
    "The cutoff was used solely to define two descriptive registration periods and "
    "does not establish the regulatory framework actually applicable to each study "
    "or a causal effect of the 2023 ethics-review measures."
)
SEARCH_TERMS = ("gene therapy", "gene editing", "base editing", "AAV", "CRISPR",
                "基因治疗", "基因编辑", "碱基编辑")
EXPECTED_HITS = dict(zip(SEARCH_TERMS, (12, 1, 0, 14, 17, 21, 4, 0)))
EXPECTED_REASONS = dict(zip(("E1", "E2", "E3", "E4", "E5", "E6"), (1, 4, 22, 1, 2, 2)))
CRITERIA = {
    "C0_date_eligible": "Registration date falls within the study window.",
    "C1_human_interventional": "Human interventional treatment study.",
    "C2_gene_intervention": "Gene therapy or editing is itself the intervention.",
    "C3_direct_in_vivo": "Direct in vivo gene intervention under the strict definition.",
    "C4_ex_vivo_or_xenograft": "Ex vivo genetically modified cell therapy or xenograft.",
}
REASONS = {
    "E1": "Duplicate registry record",
    "E2": "Outside the registration-date window",
    "E3": "Observational, diagnostic, basic-science, or otherwise non-interventional study",
    "E4": "Gene therapy/editing was not the intervention itself",
    "E5": "Ex vivo genetically modified cell therapy, including CAR-T/TCR-T",
    "E6": "Gene-edited organ or tissue xenotransplantation outside the strict definition",
}
E1_FLOW_LABEL = "Registry record withdrawn as a duplicate registration"
FLOW_REASONS = (
    E1_FLOW_LABEL, "Outside date window",
    "Non-interventional / observational / diagnostic / basic science",
    "Gene therapy/editing was not the intervention",
    "Ex vivo genetically modified cell therapy",
    "Gene-edited xenotransplantation boundary records",
)
SCENARIOS = {
    "A_strict_direct_in_vivo": "Final decision includes the record in strict direct-in-vivo analysis.",
    "B_add_both_E6_xenotransplantation_records": "A plus both E6 xenotransplantation records.",
    "C_add_E6_pigskin_only_exclude_ChiCTR2600127808": "A plus the E6 pigskin record only.",
    "D_exploratory_add_E5_and_E6": "A plus E5 and E6 records for exploratory comparison.",
}
EXPECTED_BOUNDARY = {
    "E5": {"CHICTR2300073795", "CHICTR2100052858"},
    "E6": {"CHICTR2600127808", "CHICTR2400090412"},
}
EXPECTED_DISAGREEMENTS = {
    "CHICTR2600120964": ("Include", "Exclude", "0", "E4"),
    "CHICTR2300073795": ("Include", "Exclude", "0", "E5"),
    "CHICTR2100052858": ("Include", "Exclude", "0", "E5"),
}
EXCLUDED_KIDNEY = "CHICTR2600127808"
RNG_SEED = 20261119
SEARCH_METADATA = {
    "original_search_date": "2026-08-11",
    "revalidation_search_date": "2026-11-18",
    "eligibility_cutoff": WINDOWS[LATER][1],
}
PACKAGES = ("pandas", "numpy", "scipy", "statsmodels", "matplotlib",
            "nbformat", "nbclient", "ipykernel", "ipython", "jupyter-core", "jupyter-client", "pillow")

FUNDING = {
    "industry": (
        "石家庄承纳生物科技有限公司", "上海信致医药科技有限公司", "北京锦篮基因科技股份有限公司",
        "成都金唯科生物科技有限公司", "广州瑞风生物科技有限公司", "天津瑞泰科生物科技有限公司", "辉瑞投资有限公司",
    ),
    "government/public": (
        "国家自然科学基金委", "蛋白质机器与生命过程调控;广东省基础与应用基础研究基金项目;深圳市科技创新局",
        "深圳市基础研究（重点项目）", "深圳市科技创新自由探索项目", "深圳市自然科学基金面上项目",
        "重庆市自然科学基金", "国家自然科学基金", "十四五国家重点研发计划",
        "国家自然科学基金;上海市科学技术委员会“科技创新行动计划”细胞与基因治疗专项",
        "国家自然科学基金杰出青年科学基金项目，上海市科委“科技创新行动计划”细胞与基因治疗专项项目",
    ),
    "academic/institutional": (
        "太和医院横向课题：2021 LC+JC014", "太和医院横向课题：2017GXL-014;太和医院院级项目：2019JJXN004",
        "浙江大学医学院附属第二医院 前沿创新 IIT项目", "苏州大学附属第一医院博习临床诊疗技术创新项目",
        "西京医院异种移植专项经费", "上海交通大学医学院附属仁济医院培育基金连续资助项目 （RJPY-10-005）",
        "复旦大学附属眼耳鼻喉科医院",
    ),
    "mixed": (
        "国家“十一五”重大专项课题；单位自筹经费等",
        "国家重点研发计划，广东省高水平医院建设资金，深圳市三名工程建设资金",
    ),
    "self-funded": ("自筹", "自选课题（自筹）"),
    "missing/unclear": (),
}
FUNDING_LOOKUP = {value: category for category, values in FUNDING.items() for value in values}
LEVELS = {
    "phase_clean": ("I期临床试验", "I期+II期", "探索性研究/预试验", "其它/Other", "Not applicable", "Missing/unclear"),
    "prospective_registration": ("prospective", "retrospective", "missing/unclear"),
    "funding_category": tuple(FUNDING),
    "ipd_category": ("yes", "no", "missing", "unclear"),
    "dsmb_category": ("present", "absent", "pending", "missing/unclear"),
}
CHARACTERISTICS = dict(zip(LEVELS, (
    "Registry-reported study phase", "Registration status", "Funding category",
    "IPD-sharing commitment", "Registry-reported DSMB status",
)))
DISPLAY = {
    "I期临床试验": "Phase I", "I期+II期": "Phase I/II", "探索性研究/预试验": "Exploratory study / pilot",
    "其它/Other": "Other", "prospective": "Prospective", "retrospective": "Retrospective",
    "yes": "Yes", "no": "No", "present": "Clearly reported present",
    "absent": "Reported absent", "pending": "Pending/not yet determined",
}
INTERVAL = "approval_to_registration_interval_days"
FIGURES = {
    "screening": "figure_screening_flow_v3_1",
    "interval": "figure_interval_by_registration_period_v3_1",
    "dsmb": "figure_dsmb_status_v3_1",
}
FIGURE_DPI = 300
FIGURE_WIDTH_MM = 180
FIGURE_WIDTH_PX = round(FIGURE_WIDTH_MM / 25.4 * FIGURE_DPI)
FIGURE_WIDTH_IN = FIGURE_WIDTH_PX / FIGURE_DPI
FIGURE_HEIGHTS = {"screening": 5.2, "interval": 4.2, "dsmb": 4.2}
FIGURE_FORMATS = ("png", "tiff")
FIGURE_FILES = tuple(f"{stem}.{ext}" for stem in FIGURES.values() for ext in FIGURE_FORMATS)
MIN_FIGURE_FONT_PT = 8
CSV_STEMS = (
    "analysis_ready", "search_term_counts", "screening_flow_counts", "source_html_manifest",
    "screening_discrepancies", "excluded_records_with_reasons", "funding_codebook", "funding_summary",
    "inferential_tests", "table2a_long", "table2b_long", "table2a_manuscript_ready",
    "table2b_manuscript_ready", "dsmb_sensitivity_analysis", "eligibility_sensitivity_analysis",
    "time_grouping_sensitivity_analysis", "sensitivity_scenario_membership",
    "sensitivity_scenario_codebook", "search_log",
)
MD_STEMS = (
    "reanalysis_results", "validation_report", "analysis_codebook", "figure_captions",
    "README", "manual_review_required",
)
CSV_NAMES = {stem: f"{stem}_v3_1.csv" for stem in CSV_STEMS}
DOC_NAMES = {stem: f"{stem}_v3_1.md" for stem in MD_STEMS}
COMPARISON = "v2_v3_v3_1_comparison.md"
REQUIREMENTS = "requirements_v3_1.txt"
MANIFEST = "analysis_manifest_v3_1.json"
IDEMPOTENCE = "idempotence_check_v3_1.json"
CORE_FILES = (*CSV_NAMES.values(), *DOC_NAMES.values(), COMPARISON)
MAIN_FILES = (*CORE_FILES, REQUIREMENTS, *FIGURE_FILES)
FIGURE_DOCS = (DOC_NAMES["README"], DOC_NAMES["figure_captions"], DOC_NAMES["validation_report"], COMPARISON)
FIGURE_REFRESH_FILES = (*FIGURE_FILES, *FIGURE_DOCS)
METADATA_REFRESH_FILES = (
    CSV_NAMES["search_log"], DOC_NAMES["README"], DOC_NAMES["validation_report"],
    DOC_NAMES["manual_review_required"],
)
FROZEN_ANALYSIS_FILES = tuple(name for name in (*CORE_FILES, REQUIREMENTS) if name not in FIGURE_DOCS)
KNOWN_FILES = {*MAIN_FILES, MANIFEST, IDEMPOTENCE}
BANNED_TEXT = re.compile(
    r"\b(?:pre|post)-(?:reform|period)\b|\b(?:pre[=]6|post[=]7)\b|\b59 months\b|"
    r"\breanalysis results\s+v[2]\b|\bv[2]\s+complete\b", re.I
)


def sha(path):
    """Return the SHA-256 of a local file without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_protected_files(data_dir, history_root=None):
    """Fingerprint inputs and any available, explicitly requested historical exports."""
    names = (RAW, SCREEN, Path(CSV_NAMES["source_html_manifest"]))
    paths = {f"data/{name.as_posix()}": data_dir / name for name in names}
    if history_root is not None:
        for label in ("V2", "V3"):
            relative = HOLDS[label] / f"analysis_ready_{label.lower()}.csv"
            paths[f"history/{relative.as_posix()}"] = history_root / relative
    return {key: {"sha256": sha(path)} for key, path in sorted(paths.items()) if path.is_file()}


def normalize_registration_id(value):
    """Normalize case and whitespace only, retaining historical ID punctuation."""
    return "".join(value.split()).upper()


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def load_inputs(data_dir):
    """Load local registry records with original text and screening decisions."""
    return read_csv(data_dir / RAW), read_csv(data_dir / SCREEN)


def check(results, label, actual, expected, *, detail="", critical=True):
    """Record every validation with its actual and expected value."""
    results["checks"].append(dict(
        label=label, actual=actual, expected=expected, passed=actual == expected,
        detail=detail, critical=critical,
    ))


def validate_input_files(results, raw, screened):
    required = {
        "注册号", "注册时间", "伦理委员会批准日期", "注册状态", "研究所处阶段", "经费来源",
        "IPD共享承诺", "DSMB存在", "FH_initial_decision", "JX_initial_decision",
        "agreement", "final_decision", "primary_exclusion_reason", "中文注册题目",
        "注册题目（英文）", "干预措施", *CRITERIA,
    }
    check(results, "Missing raw columns", sorted({"源文件名", "检索term", "注册号"} - set(raw)), [])
    check(results, "Missing screening columns", sorted(required - set(screened)), [])
    check(results, "Query-level hits", len(raw), 69)
    check(results, "Screening rows", len(screened), 45)


def stop_on_failure(results):
    return any(not item["passed"] and item["critical"] for item in results["checks"])


def recalculate_reviewer_agreement(results, screened):
    """Compare independent decisions and verify the adjudicated disagreements."""
    reviewers = ["FH_initial_decision", "JX_initial_decision"]
    for col in reviewers:
        check(results, f"Invalid values in {col}", screened.loc[
            ~screened[col].isin(["Include", "Exclude"]), "registration_id"].tolist(), [])
    screened["calculated_agreement"] = np.where(
        screened[reviewers[0]].eq(screened[reviewers[1]]), "Agree", "Disagree")
    disagreement = screened.loc[screened.calculated_agreement.eq("Disagree")]
    check(results, "Agreement column mismatches", screened.loc[
        screened.agreement.ne(screened.calculated_agreement), "registration_id"].tolist(), [])
    check(results, "Initial agreements", f"{len(screened) - len(disagreement)}/{len(screened)}", "42/45")
    check(results, "Initial disagreements", f"{len(disagreement)}/{len(screened)}", "3/45")
    observed = {row[0]: row[1:] for row in disagreement[
        ["registration_id", *reviewers, "final_decision", "primary_exclusion_reason"]
    ].itertuples(index=False, name=None)}
    check(results, "Disagreement IDs and adjudications", observed, EXPECTED_DISAGREEMENTS)
    return disagreement


def validate_screening_logic(results, screened, strict, excluded):
    """Validate coding consistency without assigning or changing eligibility."""
    check(results, "Included/excluded", [len(strict), len(excluded)], [13, 32])
    check(results, "Invalid final-decision values", screened.loc[
        ~screened.final_decision.isin(["0", "1"]), "registration_id"].tolist(), [])
    check(results, "Included records with exclusion code", strict.loc[
        strict.primary_exclusion_reason.ne(""), "registration_id"].tolist(), [])
    check(results, "Excluded records without exactly one E1–E6 code", excluded.loc[
        ~excluded.primary_exclusion_reason.isin(REASONS), "registration_id"].tolist(), [])
    for col in CRITERIA:
        check(results, f"Invalid binary values in {col}", screened.loc[
            ~screened[col].isin(["0", "1"]), "registration_id"].tolist(), [])
    rules = {
        "Strict sample": (strict, tuple("11110")),
        "E2": (excluded.loc[excluded.primary_exclusion_reason.eq("E2")], ("0",)),
        "E3": (excluded.loc[excluded.primary_exclusion_reason.eq("E3")], ("1", "0")),
        "E4": (excluded.loc[excluded.primary_exclusion_reason.eq("E4")], ("1", "1", "0")),
        "E5": (excluded.loc[excluded.primary_exclusion_reason.eq("E5")], tuple("11101")),
        "E6": (excluded.loc[excluded.primary_exclusion_reason.eq("E6")], tuple("11101")),
    }
    for name, (subset, expected) in rules.items():
        columns = list(CRITERIA)[:len(expected)]
        mask = subset[columns].ne(list(expected)).any(axis=1)
        check(results, f"{name} criterion inconsistencies", subset.loc[mask, "registration_id"].tolist(),
              [], detail=f"Checked {', '.join(columns)} against {'/'.join(expected)}.")
    for reason, ids in EXPECTED_BOUNDARY.items():
        actual = set(excluded.loc[excluded.primary_exclusion_reason.eq(reason), "registration_id"])
        check(results, f"{reason} manually coded records", sorted(actual), sorted(ids))
    check(results, "C0 versus parsed registration-date window", screened.loc[
        screened.registration_date.notna()
        & screened.registration_period.ne(OUTSIDE).ne(screened.C0_date_eligible.eq("1")),
        "registration_id"].tolist(), [], critical=False)


def group_date(date, windows=WINDOWS):
    """Assign a period using inclusive calendar dates."""
    if pd.notna(date):
        for group, (start, end) in windows.items():
            if pd.Timestamp(start) <= date <= pd.Timestamp(end):
                return group
    return OUTSIDE


def derive_analysis_variables(screened):
    """Copy original values and derive dates and registry-reported categories."""
    data = screened.copy()
    data["registration_date_raw"] = data["注册时间"]
    data["ethics_approval_date_raw"] = data["伦理委员会批准日期"]
    for col in ("registration_date", "ethics_approval_date"):
        original = data[f"{col}_raw"]
        data[col] = pd.to_datetime(original.str.strip(), format="mixed", errors="coerce").dt.normalize()
        data[f"{col}_parse_failed"] = data[col].isna() & original.str.strip().ne("")
    data["registration_period"] = data.registration_date.map(group_date)
    data[INTERVAL] = (data.registration_date - data.ethics_approval_date).dt.days.astype("Int64")
    data["interval_negative"] = (data[INTERVAL] < 0).fillna(False)
    raw_phase = data["研究所处阶段"].str.strip()
    phase_map = {phase: phase for phase in LEVELS["phase_clean"]}
    phase_map.update({"其它": "其它/Other", "Other": "其它/Other", "N/A": "Not applicable"})
    data["phase_raw"] = data["研究所处阶段"]
    data["phase_clean"] = raw_phase.map(phase_map).fillna("Missing/unclear")
    data["registration_status_raw"] = data["注册状态"]
    data["prospective_registration"] = data["注册状态"].str.strip().map(
        {"预注册": "prospective", "补注册": "retrospective"}).fillna("missing/unclear")
    data["ipd_raw"] = data["IPD共享承诺"]
    data["ipd_category"] = data.ipd_raw.str.strip().map({"是": "yes", "否": "no", "": "missing"}).fillna("unclear")
    data["dsmb_raw"] = data["DSMB存在"]
    data["dsmb_category"] = data.dsmb_raw.str.strip().map(
        {"有": "present", "无": "absent", "暂未确定": "pending"}).fillna("missing/unclear")
    data["funding_raw"] = data["经费来源"]
    data["funding_category"] = data.funding_raw.map(FUNDING_LOOKUP).fillna("missing/unclear")
    data["funding_codebook_rule"] = data.funding_category.map({
        "self-funded": "explicit self-funding wording",
        "missing/unclear": "unmatched/manual verification required",
    }).fillna("exact predefined mapping")
    data["manual_verification_required"] = data.funding_category.eq("missing/unclear")
    data["exclusion_reason_label"] = data.primary_exclusion_reason.map(REASONS).fillna("")
    return data


def build_analysis_sets(data):
    """Use only the adjudicated decision and exclusion codes to select records."""
    strict = data.loc[data.final_decision.eq("1")].copy()
    excluded = data.loc[data.final_decision.eq("0")].copy()
    e5 = excluded.loc[excluded.primary_exclusion_reason.eq("E5")]
    e6 = excluded.loc[excluded.primary_exclusion_reason.eq("E6")]
    subsets = (
        strict, pd.concat([strict, e6]),
        pd.concat([strict, e6.loc[e6.registration_id.ne(EXCLUDED_KIDNEY)]]),
        pd.concat([strict, e5, e6]),
    )
    return strict, excluded, dict(zip(SCENARIOS, subsets))


def groups(data, column="registration_period"):
    return {TOTAL: data, **{label: data.loc[data[column].eq(label)] for label in WINDOWS}}


def interval_stats(data):
    values = data[INTERVAL].dropna()
    q1, q3 = values.quantile([.25, .75])
    return dict(n=len(values), median=values.median(), q1=q1, q3=q3,
                iqr=q3 - q1, minimum=values.min(), maximum=values.max())


def calculate_descriptive_statistics(data, column="registration_period"):
    """Calculate distributions, Wilson CIs and interval summaries for each group."""
    summary = {}
    for label, records in groups(data, column).items():
        counts = {}
        for variable, levels in LEVELS.items():
            counts[variable] = {category: int(records[variable].eq(category).sum())
                                for category in levels}
        summary[label] = dict(n=len(records), counts=counts, interval=interval_stats(records))
    return summary


def validate_category_totals(results, summary, context):
    for variable in LEVELS:
        observed = {group: sum(stats["counts"][variable].values()) for group, stats in summary.items()}
        expected = {group: stats["n"] for group, stats in summary.items()}
        check(results, f"{context} category denominator: {CHARACTERISTICS[variable]}", observed, expected)


def core_metrics(data):
    return {
        group: {
            "n": len(records),
            "prospective": int(records.prospective_registration.eq("prospective").sum()),
            "ipd_yes": int(records.ipd_category.eq("yes").sum()),
            "dsmb": tuple(int(records.dsmb_category.eq(category).sum()) for category in LEVELS["dsmb_category"]),
            "interval": tuple(float(interval_stats(records)[key]) for key in ("median", "q1", "q3", "minimum", "maximum")),
            "funding": tuple(int(records.funding_category.eq(category).sum()) for category in FUNDING),
        }
        for group, records in groups(data).items()
    }


def compare_previous_versions(results, strict, history_root):
    """Check included IDs and analytical variables against both historical exports."""
    current = strict.set_index("registration_id")
    fields = ("registration_date", "ethics_approval_date", "registration_period", INTERVAL,
              "prospective_registration", "phase_clean", "ipd_category", "dsmb_category",
              "funding_category", "final_decision", *CRITERIA)
    changes = []
    for previous in ("V2", "V3"):
        previous_file = history_root / HOLDS[previous] / f"analysis_ready_{previous.lower()}.csv"
        if not previous_file.is_file():
            continue
        results["historical_versions_checked"].append(previous)
        old = read_csv(previous_file)
        old["registration_id"] = old.registration_id.map(normalize_registration_id)
        # Map historical labels via their period prefixes for this comparison only.
        old["registration_period"] = old.registration_period.map(
            lambda label: {"pre": EARLIER, "post": LATER}.get(label.split("-")[0].lower(), label))
        old["funding_category"] = old.funding_category.replace("self-funded/unclear", "self-funded")
        old = old.set_index("registration_id")
        check(results, f"{previous} baseline IDs are unique", old.index.is_unique, True)
        check(results, f"{previous} included registration IDs", sorted(current.index), sorted(old.index))
        differences = []
        if old.index.is_unique and current.index.is_unique:
            for identifier in sorted(set(old.index) & set(current.index)):
                for field in fields:
                    lhs = str(old.loc[identifier, field])
                    rhs = str(current.loc[identifier, field])
                    if field == INTERVAL and lhs and rhs and rhs != "<NA>":
                        lhs, rhs = float(lhs), float(rhs)
                    if field in ("registration_date", "ethics_approval_date") and lhs and rhs != "NaT":
                        lhs, rhs = pd.Timestamp(lhs).date(), pd.Timestamp(rhs).date()
                    if lhs != rhs:
                        differences.append(f"{identifier} | {field} | {lhs} → {rhs}")
        check(results, f"{previous} record-level analytical differences", differences, [])
        changes.extend(f"{previous}: {entry}" for entry in differences)
    results["comparison_changes"] = changes


def validate_core(results, strict):
    """Use fixed reference values only for validation, never for estimates."""
    expected = {
        TOTAL: (13, 12, 4, (7, 3, 3, 0), (35, 14, 68, -8, 325), (4, 2, 5, 0, 2, 0)),
        EARLIER: (6, 5, 3, (5, 1, 0, 0), (67, 28.5, 68.75), (1, 1, 3, 0, 1, 0)),
        LATER: (7, 7, 1, (2, 2, 3, 0), (17, 11.5, 47), (3, 1, 2, 0, 1, 0)),
    }
    for group, data in core_metrics(strict).items():
        for (key, value), target in zip(data.items(), expected[group]):
            actual = value[:3] if key == "interval" and group != TOTAL else value
            check(results, f"{group} — {key}", actual, target)
    for col, label in (("registration_date", "Registration dates"), ("ethics_approval_date", "Ethics dates")):
        check(results, f"{label} parsed", f"{strict[col].notna().sum()}/{len(strict)}", "13/13",
              detail="Unparsed IDs: " + ", ".join(strict.loc[strict[col].isna(), "registration_id"]))
    stats = interval_stats(strict)
    lower = stats["q1"] - 1.5 * stats["iqr"]
    upper = stats["q3"] + 1.5 * stats["iqr"]
    results["outlier_bounds"] = (lower, upper)
    strict["interval_outlier_iqr"] = (strict[INTERVAL].lt(lower) | strict[INTERVAL].gt(upper)).fillna(False)
    for col, key, expected_row in (
        ("interval_negative", "negative", {"CHICTR2000041574": -8}),
        ("interval_outlier_iqr", "outlier", {"CHICTR2200064515": 325}),
    ):
        subset = strict.loc[strict[col]]
        results[key] = dict(zip(subset.registration_id, map(int, subset[INTERVAL])))
        check(results, f"Retained {key} interval records (days)", results[key], expected_row)
    results["core"] = core_metrics(strict)


def inspect_html_sources(raw, html):
    """Inventory source HTML bytes for provenance without loading a browser."""
    rows = []
    for filename, term, identifier in raw[["源文件名", "检索term", "registration_id"]].itertuples(index=False, name=None):
        path = html / filename
        exists = bool(filename) and path.resolve().parent == html.resolve() and path.is_file()
        rows.append(dict(source_file=filename, search_term=term, registration_id=identifier,
                         exists=exists, size_bytes=path.stat().st_size if exists else "",
                         sha256=sha(path) if exists else ""))
    return pd.DataFrame(rows, columns=["source_file", "search_term", "registration_id", "exists", "size_bytes", "sha256"])


def load_source_provenance(results, raw, data_dir, html_dir):
    """Check the frozen HTML inventory against the raw query rows and optional local HTML."""
    path = data_dir / CSV_NAMES["source_html_manifest"]
    source = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False,
                         dtype={"source_file": str, "search_term": str, "registration_id": str, "sha256": str})
    expected = list(raw[["源文件名", "检索term", "registration_id"]].itertuples(index=False, name=None))
    observed = list(source[["source_file", "search_term", "registration_id"]].itertuples(index=False, name=None))
    check(results, "Frozen source HTML provenance matches all query rows", observed == expected, True)
    check(results, "Frozen HTML provenance entries with byte counts and valid SHA-256",
          int((source["exists"].eq(True) & source.size_bytes.gt(0)
               & source.sha256.str.fullmatch(r"[0-9a-f]{64}")).sum()), len(raw),
          detail="Availability was documented when the source inventory was frozen.")
    if html_dir is not None:
        local = inspect_html_sources(raw, html_dir)
        check(results, "Supplied HTML bytes match frozen provenance", local.equals(source), True)
    return source


def run_exploratory_tests(strict):
    """Run two-sided Fisher tests and the conditional two-sided rank test."""
    _, earlier, later = groups(strict).values()
    rows = []
    for comparison, variable, category in (
        ("Prospective registration", "prospective_registration", "prospective"),
        ("IPD-sharing commitment = yes", "ipd_category", "yes"),
        ("DSMB clearly reported present", "dsmb_category", "present"),
    ):
        num_e = int(earlier[variable].eq(category).sum())
        num_l = int(later[variable].eq(category).sum())
        table = [[num_e, len(earlier) - num_e], [num_l, len(later) - num_l]]
        odds, pvalue = fisher_exact(table, alternative="two-sided")
        zero = any(cell == 0 for row in table for cell in row)
        rows.append(dict(
            test="Fisher exact", comparison=comparison, table=json.dumps(table, separators=(",", ":")),
            earlier_numerator=num_e, earlier_denominator=len(earlier),
            later_numerator=num_l, later_denominator=len(later),
            odds_ratio="NA" if zero else odds, raw_scipy_odds_ratio=odds, p_value=pvalue,
            statistic="", zero_cell=zero, method="two-sided exact", status="performed",
            note=("Odds ratio not emphasized because the 2×2 table contains a zero cell and the sample is very small."
                  if zero else "Odds ratio compares Earlier versus Later. Columns are target category and all other records."),
        ))
    x = earlier[INTERVAL].dropna().to_numpy(dtype=float)
    y = later[INTERVAL].dropna().to_numpy(dtype=float)
    total = len(x) + len(y)
    rank = dict(test="Mann–Whitney U", comparison="Approval-to-registration interval",
                earlier_denominator=len(x), later_denominator=len(y),
                total_valid_interval_n=total, status="not performed", statistic="", p_value="", method="")
    if total >= 30 and min(len(x), len(y)) >= 2:
        pooled = np.concatenate([x, y])
        method = "exact" if min(len(x), len(y)) <= 8 and len(np.unique(pooled)) == total else "asymptotic"
        statistic, pvalue = mannwhitneyu(x, y, alternative="two-sided", method=method)
        rank.update(statistic=statistic, p_value=pvalue, status="performed",
                    method=f"two-sided {method}", note="U statistic for the Earlier group.")
    elif total < 30:
        rank["note"] = (f"Under the retained analytical decision rule, no between-period Mann–Whitney U test "
                        f"was performed because the total valid interval sample ({total}) was below 30.")
    else:
        rank["note"] = "Mann–Whitney U was not performed because each period requires two valid intervals."
    rows.append(rank)
    for row in rows:
        row.update(interpretation="exploratory", multiplicity="no multiplicity adjustment",
                   causal_interpretation="no causal interpretation")
    return rows


def run_sensitivity_analyses(results, strict, scenarios):
    """Return scenario summaries, DSMB bounds and alternative period assignments."""
    eligibility = {}
    sizes = dict(zip(SCENARIOS, (13, 15, 14, 17)))
    for name, frame in scenarios.items():
        duplicates = frame.loc[frame.registration_id.duplicated(keep=False), "registration_id"].tolist()
        check(results, f"{name} duplicated registration IDs", duplicates, [])
        check(results, f"{name} size", len(frame), sizes[name])
        eligibility[name] = calculate_descriptive_statistics(frame)
        validate_category_totals(results, eligibility[name], name)

    bounds = []
    for group, frame in groups(strict).items():
        present = int(frame.dsmb_category.eq("present").sum())
        pending = int(frame.dsmb_category.eq("pending").sum())
        for scenario, low, high, note in (
            ("Clearly reported present / Pending treated as not clearly present",
             present, present, "The same numerator applies to both definitions."),
            ("Pending treated as present", present + pending, present + pending,
             "Hypothetical upper scenario for pending records."),
            ("Possible range", present, present + pending,
             "Bounds vary pending status only. Neither bound identifies actual oversight."),
        ):
            bounds.append(dict(group=group, scenario=scenario, lower_numerator=low, upper_numerator=high,
                               denominator=len(frame), lower_percent=100 * low / len(frame),
                               upper_percent=100 * high / len(frame), note=note))

    time_groups = {}
    assignments = {}
    for name, column, windows in (
        ("Registration date", "registration_date", WINDOWS),
        ("Ethics approval date", "ethics_approval_date", WINDOWS),
        ("Symmetric 41-calendar-month registration window", "registration_date", SYMMETRIC),
    ):
        sample = strict.assign(period_for_sensitivity=strict[column].map(lambda value: group_date(value, windows)))
        assignments[name] = sample.set_index("registration_id").period_for_sensitivity
        time_groups[name] = calculate_descriptive_statistics(sample, "period_for_sensitivity")
        validate_category_totals(results, time_groups[name], name)
    results.update(eligibility=eligibility, bounds=bounds, time_groups=time_groups, assignments=assignments)


def collect_results(data_dir=DATA, *, history_root=None, html_dir=None):
    """Complete input and analytical validation before publishing outputs."""
    data_dir = Path(data_dir)
    results = {"checks": [], "comparison_changes": [], "historical_versions_checked": []}
    raw, screened = load_inputs(data_dir)
    validate_input_files(results, raw, screened)
    if stop_on_failure(results):
        return results
    for label, data in (("Raw", raw), ("Screening", screened)):
        data["registration_id"] = data["注册号"].map(normalize_registration_id)
        bad = data.loc[~data.registration_id.str.fullmatch(r"CHICTR(?:-[A-Z]+-)?\d+"), "注册号"]
        check(results, f"{label} invalid registration IDs", bad.tolist(), [])
    raw_ids, screened_ids = set(raw.registration_id), set(screened.registration_id)
    check(results, "Raw normalized unique registration IDs", len(raw_ids), 45)
    check(results, "Screening normalized unique registration IDs", len(screened_ids), 45)
    check(results, "Registry ID set differences", {"raw_only": sorted(raw_ids - screened_ids),
          "screening_only": sorted(screened_ids - raw_ids)}, {"raw_only": [], "screening_only": []})
    check(results, "Source-file names are unique", raw["源文件名"].nunique(), len(raw))
    raw["检索term"] = raw["检索term"].str.strip()
    term_counts = {term: int(raw["检索term"].eq(term).sum()) for term in SEARCH_TERMS}
    check(results, "Predefined query counts including zero hits", term_counts, EXPECTED_HITS)
    check(results, "Sum over the eight predefined queries", sum(term_counts.values()), len(raw))
    overlap = len(raw) - len(raw_ids)
    check(results, "Overlapping query appearances", overlap, 24)
    recalculate_reviewer_agreement(results, screened)
    data = derive_analysis_variables(screened)
    strict, excluded, scenarios = build_analysis_sets(data)
    disagreements = data.loc[data.calculated_agreement.eq("Disagree")]
    reasons = {reason: int(excluded.primary_exclusion_reason.eq(reason).sum()) for reason in REASONS}
    check(results, "Primary exclusion counts", reasons, EXPECTED_REASONS)
    validate_screening_logic(results, data, strict, excluded)
    if strict.empty:
        check(results, "Strict cohort is nonempty", False, True)
        return results
    validate_core(results, strict)
    if history_root is not None:
        compare_previous_versions(results, strict, Path(history_root))
    if stop_on_failure(results):
        return results
    manifest = load_source_provenance(results, raw, data_dir, None if html_dir is None else Path(html_dir))
    missing = manifest.loc[~manifest.exists, "source_file"].tolist()
    if stop_on_failure(results):
        return results
    strict_summary = calculate_descriptive_statistics(strict)
    validate_category_totals(results, strict_summary, "Strict sample")
    results.update(raw=raw, data=data, strict=strict, excluded=excluded, scenarios=scenarios,
                   disagreements=disagreements, terms=term_counts, overlap=overlap, reasons=reasons,
                   html=manifest, missing_html=missing, summary=strict_summary,
                   tests=run_exploratory_tests(strict))
    run_sensitivity_analyses(results, strict, scenarios)
    return results


def number(value):
    return f"{value:g}" if pd.notna(value) else "NA"


def proportion(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "NA"


def long_rows(summary, variables, *, intervals=False):
    """Flatten analytical group results with numerators, denominators and Wilson limits."""
    rows = []
    for group, stats in summary.items():
        for variable in variables:
            for level, count in stats["counts"][variable].items():
                n = stats["n"]
                lo, hi = proportion_confint(count, n, alpha=.05, method="wilson") if n else (None, None)
                rows.append(dict(
                    group=group, variable=variable, category=level, count=count, denominator=n,
                    percent=100 * count / n if n else None,
                    wilson_95ci_lower_percent=100 * lo if n else None,
                    wilson_95ci_upper_percent=100 * hi if n else None,
                ))
        if intervals:
            rows.append(dict(group=group, variable=INTERVAL, category="interval summary", **stats["interval"]))
    return rows


def manuscript_rows(summary, variables, *, intervals=False):
    rows = []
    for variable in variables:
        for level in LEVELS[variable]:
            if not summary[TOTAL]["counts"][variable][level]:
                continue
            row = {"Characteristic": CHARACTERISTICS[variable], "Category/statistic": DISPLAY.get(level, level)}
            for group, stats in summary.items():
                row[group] = proportion(stats["counts"][variable][level], stats["n"])
            rows.append(row)
    if intervals:
        for label, template, fields in (
            ("Median (IQR), days", "{} ({}–{})", ("median", "q1", "q3")),
            ("Range, days", "{} to {}", ("minimum", "maximum")),
        ):
            row = {"Characteristic": "Approval-to-registration interval", "Category/statistic": label}
            for group, stats in summary.items():
                row[group] = template.format(*(number(stats["interval"][field]) for field in fields))
            rows.append(row)
    return rows


def write_csv(out, stem, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(out / CSV_NAMES[stem], index=False, encoding="utf-8-sig")


def write_doc(out, stem, text):
    (out / DOC_NAMES[stem]).write_text(text.strip() + "\n", encoding="utf-8")


def write_record_level_outputs(out, results):
    """Export source records, reviewer audits, search counts and scenario membership."""
    strict, data = results["strict"], results["data"]
    write_csv(out, "analysis_ready", strict)
    audit_fields = ["注册号", "registration_id", "FH_initial_decision", "JX_initial_decision",
                    "agreement", "calculated_agreement", "final_decision", "primary_exclusion_reason",
                    "exclusion_reason_label", *CRITERIA, "中文注册题目", "注册题目（英文）", "干预措施"]
    write_csv(out, "screening_discrepancies", results["disagreements"][audit_fields])
    write_csv(out, "excluded_records_with_reasons", results["excluded"][audit_fields])
    write_csv(out, "source_html_manifest", results["html"])
    terms = [dict(search_term=term, query_level_hits=count) for term, count in results["terms"].items()]
    write_csv(out, "search_term_counts", terms)
    located = results["html"].groupby("search_term").exists.sum()
    write_csv(out, "search_log", [
        dict(database="ChiCTR", **row, source_html_count=int(located.get(row["search_term"], 0)),
             **SEARCH_METADATA, notes="Query-level appearances. Date eligibility evaluated at screening.")
        for row in terms
    ])
    flow = {
        "Query-level search hits": len(results["raw"]),
        "Duplicate/overlapping appearances across search queries removed": results["overlap"],
        "Unique registry records independently assessed": len(data),
        "Initial agreements": len(data) - len(results["disagreements"]),
        "Initial disagreements": len(results["disagreements"]),
        "Excluded records": len(results["excluded"]),
        "Included in strict direct-in-vivo analysis": len(strict),
        **{f"{key} {REASONS[key]}": count for key, count in results["reasons"].items()},
    }
    write_csv(out, "screening_flow_counts", [dict(stage=key, count=value) for key, value in flow.items()])
    members = data[["注册号", "registration_id", "final_decision", "primary_exclusion_reason"]].copy()
    for name, frame in results["scenarios"].items():
        members[name] = members.registration_id.isin(frame.registration_id)
    write_csv(out, "sensitivity_scenario_membership", members)
    write_csv(out, "sensitivity_scenario_codebook", [
        dict(scenario=name, definition=definition, count=len(results["scenarios"][name]))
        for name, definition in SCENARIOS.items()
    ])
    funding_columns = ["funding_raw", "funding_category", "funding_codebook_rule", "manual_verification_required"]
    funding = data.groupby(funding_columns, dropna=False, sort=True).registration_id.agg(
        record_count="size", registration_ids=lambda ids: "; ".join(sorted(ids))).reset_index()
    write_csv(out, "funding_codebook", funding)


def write_manuscript_tables(out, results):
    """Export descriptive and sensitivity tables from shared calculations."""
    summary = results["summary"]
    table_a = ("phase_clean", "prospective_registration", "funding_category")
    table_b = ("ipd_category", "dsmb_category")
    for name, fields, interval in (("table2a", table_a, True), ("table2b", table_b, False)):
        write_csv(out, f"{name}_long", long_rows(summary, fields, intervals=interval))
        write_csv(out, f"{name}_manuscript_ready", manuscript_rows(summary, fields, intervals=interval))
    write_csv(out, "funding_summary", long_rows(summary, ("funding_category",)))
    write_csv(out, "inferential_tests", results["tests"])
    write_csv(out, "dsmb_sensitivity_analysis", results["bounds"])
    write_csv(out, "eligibility_sensitivity_analysis", [
        dict(scenario=scenario, **row)
        for scenario, data in results["eligibility"].items()
        for row in long_rows(data, LEVELS, intervals=True)
    ])
    write_csv(out, "time_grouping_sensitivity_analysis", [
        dict(method=method, unassigned_count=int(results["assignments"][method].eq(OUTSIDE).sum()), **row)
        for method, data in results["time_groups"].items()
        for row in long_rows(data, LEVELS, intervals=True)
    ])


def save_figure(fig, out, name):
    """Render directly at the final size and encode identical RGB artwork twice."""
    try:
        fig.set_facecolor("white")
        fig.set_dpi(FIGURE_DPI)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for label in fig.findobj(Text):
            if not label.get_visible() or not label.get_text().strip():
                continue
            if label.get_fontsize() < MIN_FIGURE_FONT_PT:
                raise ValueError(f"{name}: text below {MIN_FIGURE_FONT_PT} pt: {label.get_text()}")
            box = label.get_window_extent(renderer)
            if not (fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)):
                raise ValueError(f"{name}: text outside the canvas: {label.get_text()}")
        dpi = (FIGURE_DPI, FIGURE_DPI)
        with Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB") as rgb:
            if rgb.width != FIGURE_WIDTH_PX:
                raise ValueError(f"{name}: unexpected rendered width {rgb.width}px")
            # In-memory encoding avoids passing a Windows file descriptor to libtiff.
            with BytesIO() as encoded:
                rgb.save(encoded, format="TIFF", dpi=dpi, compression="tiff_lzw")
                (out / f"{FIGURES[name]}.tiff").write_bytes(encoded.getvalue())
            rgb.save(out / f"{FIGURES[name]}.png", format="PNG", dpi=dpi)
    finally:
        plt.close(fig)


def draw_flow_box(ax, x, y, width, height, face, edge):
    box = FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.006,rounding_size=0.015",
        linewidth=1.0, facecolor=face, edgecolor=edge,
    )
    ax.add_patch(box)


def create_screening_flow_figure(out, results):
    """Draw a compact screening flow with a branch after adjudication."""
    n, disagreements = len(results["data"]), len(results["disagreements"])
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHTS["screening"]))
    fig.subplots_adjust(left=.035, right=.965, bottom=.035, top=.985)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    nodes = [
        (.935, f"{len(results['raw'])} query-level search hits"),
        (.802, f"{results['overlap']} duplicate/overlapping appearances\nacross search queries removed"),
        (.669, f"{n} unique registry records independently assessed by two reviewers"),
        (.536, f"{n - disagreements} initial agreements / {disagreements} disagreements resolved by consensus"),
    ]
    for y, label in nodes:
        draw_flow_box(ax, .08, y - .042, .84, .084, "#E9F3F9", "#0072B2")
        ax.text(.5, y, label, ha="center", va="center", weight="medium", fontsize=9)
    style = dict(arrowstyle="-|>", color="#446175", linewidth=1.05, shrinkA=0, shrinkB=0)
    for (start, _), (stop, _) in zip(nodes, nodes[1:]):
        ax.annotate("", (.5, stop + .051), (.5, start - .051), arrowprops=style)
    ax.plot([.5, .5], [.486, .442], color=style["color"], lw=1.05)
    ax.plot([.333, .836], [.442, .442], color=style["color"], lw=1.05)
    for x in (.333, .836):
        ax.annotate("", (x, .390), (x, .442), arrowprops=style)
    draw_flow_box(ax, .69, .237, .292, .147, "#E1F4EB", "#009E73")
    ax.text(.836, .342, f"{len(results['strict'])} included",
            ha="center", va="center", weight="semibold", fontsize=9)
    ax.text(.836, .291, "in the strict direct in vivo\nanalysis",
            ha="center", va="center", weight="normal", fontsize=9)
    reason_lines = [
        textwrap.fill(f"{label}, n={count}", width=61 if label == E1_FLOW_LABEL else 55,
                      subsequent_indent="   ")
        for label, count in zip(FLOW_REASONS, results["reasons"].values())
    ]
    draw_flow_box(ax, .022, .063, .622, .321, "#FAF2DE", "#A06600")
    ax.text(.043, .359, f"{len(results['excluded'])} excluded",
            ha="left", va="top", weight="semibold", fontsize=9)
    ax.text(.043, .307, "\n".join(reason_lines), ha="left", va="top", linespacing=1.31, fontsize=8.5)
    save_figure(fig, out, "screening")


def period_label(group, n):
    start, end = WINDOWS[group]
    wrapped_group = group.replace(" registration period", "\nregistration period")
    return f"{wrapped_group}\n{start} to\n{end}\nn={n}"


def create_interval_figure(out, results):
    """Plot all values and the same jittered coordinates in a zoomed panel."""
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHTS["interval"]))
    fig.subplots_adjust(left=.115, right=.98, top=.905, bottom=.32, wspace=.25)
    rng = np.random.default_rng(RNG_SEED)
    records = []
    for i, (group, frame) in enumerate(list(groups(results["strict"]).items())[1:]):
        frame = frame.sort_values("registration_id")
        # Use unique offsets so nearly equal intervals remain distinguishable at the full scale.
        x = i + rng.permutation(np.linspace(-.245, -.035, len(frame)))
        records.append((i, group, frame, x))
    for ax, title, ylim in zip(axes, ("A  Full observed range", "B  Zoomed view"), ((-27, 365), (-20, 110))):
        for i, group, frame, x in records:
            ax.scatter(x, frame[INTERVAL].astype(float), s=17, color="#0072B2", edgecolor="white",
                       linewidth=.35, zorder=3)
            stats = results["summary"][group]["interval"]
            ax.vlines(i + .1, stats["q1"], stats["q3"], color="#B34F00", lw=1.6, zorder=3)
            ax.scatter(i + .1, stats["median"], marker="s", s=25, color="#B34F00", zorder=4)
            for position, row in zip(x, frame.itertuples(index=False)):
                val = getattr(row, INTERVAL)
                if not ylim[0] <= val <= ylim[1] or not (row.interval_negative or row.interval_outlier_iqr):
                    continue
                if ax is axes[1]:
                    continue  # Both IDs are labelled in the full-range panel.
                label = f"ChiCTR{row.registration_id[6:]}\n({val} days)".replace("(-", "(−")
                label_position = (.43, .79) if val > 0 else (.31, .35)
                leader = {"arrowstyle": "-", "color": "#525C64", "lw": .85}
                if val < 0:
                    # Route through the gap between groups, away from the earlier IQR.
                    leader.update(connectionstyle="angle,angleA=90,angleB=0,rad=4")
                ax.annotate(
                    label, (position, val), xytext=label_position, textcoords="axes fraction",
                    ha="left", va="center", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .5},
                    arrowprops=leader,
                )
        ax.set(xlim=(-.48, 1.45), ylim=ylim)
        ax.set_title(title, fontsize=10, pad=7)
        ax.set_xticks((0, 1), [period_label(group, len(frame)) for _, group, frame, _ in records], fontsize=8)
        ax.grid(axis="y", color="#C7D2DB", alpha=.7, lw=.6)
        ax.axhline(0, color="#607484", lw=.8, linestyle="--")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Approval-to-registration interval (days)", fontsize=9, labelpad=6)
    handles = [
        Line2D([], [], marker="o", color="#0072B2", linestyle="None", label="Individual registry record"),
        Line2D([], [], marker="s", color="#B34F00", linestyle="None", label="Median"),
        Line2D([], [], marker="|", color="#B34F00", markeredgewidth=1.6, markersize=10,
               linestyle="None", label="IQR"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .038), ncol=3,
               frameon=False, fontsize=8.5)
    save_figure(fig, out, "interval")


def create_dsmb_figure(out, results):
    """Show percentage composition and original numerators and denominators."""
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHTS["dsmb"]))
    fig.subplots_adjust(left=.122, right=.975, top=.948, bottom=.231)
    labels = list(WINDOWS)
    bottom = np.zeros(len(labels))
    palette = ("#0072B2", "#F0E442", "#B6669D", "#757575")
    for category, color in zip(LEVELS["dsmb_category"], palette):
        counts = [results["summary"][group]["counts"]["dsmb_category"][category] for group in labels]
        if not any(counts):
            continue
        ns = [results["summary"][group]["n"] for group in labels]
        heights = np.array(counts) / np.array(ns)
        ax.bar(labels, heights, bottom=bottom, color=color, width=.53,
               label=DISPLAY.get(category, "Missing or unclear"), edgecolor="white", lw=.6)
        for i, (count, n, base, height) in enumerate(zip(counts, ns, bottom, heights)):
            if count:
                ax.text(i, base + height / 2, proportion(count, n), ha="center", va="center",
                        weight="medium", color="white" if category in ("present", "missing/unclear") else "#161616")
        bottom += heights
    ax.set_xticks(range(len(labels)), [f"{g}\nn={results['summary'][g]['n']}" for g in labels])
    ax.set(xlim=(-.55, 1.55), ylim=(0, 1))
    ax.set_ylabel("Percentage of records", fontsize=9.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="upper center", bbox_to_anchor=(.48, -.19), ncol=3, frameon=False, fontsize=8.5)
    save_figure(fig, out, "dsmb")


def markdown_table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def period_summary_rows(summary, variable):
    for level in LEVELS[variable]:
        yield [DISPLAY.get(level, level), *(
            proportion(group["counts"][variable][level], group["n"]) for group in summary.values())]


def contrast(summary, variable, level):
    early, late = summary[EARLIER], summary[LATER]
    if not early["n"] or not late["n"]:
        return float("nan")
    return 100 * (late["counts"][variable][level] / late["n"]
                  - early["counts"][variable][level] / early["n"])


def direction(value):
    if pd.isna(value):
        return "not evaluable"
    return "numerically higher" if value > 0 else "numerically lower" if value < 0 else "equal"


def sensitivity_summary(collection, label):
    """Express directions and changes using registry-reported estimates."""
    rows = []
    for scenario, summary in collection.items():
        earlier, later = summary[EARLIER], summary[LATER]
        contrasts = [contrast(summary, variable, level) for variable, level in (
            ("prospective_registration", "prospective"), ("ipd_category", "yes"), ("dsmb_category", "present"))]
        delta = later["interval"]["median"] - earlier["interval"]["median"]
        rows.append([scenario, summary[TOTAL]["n"], f"{earlier['n']} / {later['n']}",
                     *(f"{value:+.1f} pp" if pd.notna(value) else "NA" for value in contrasts),
                     f"{delta:+g} days ({number(earlier['interval']['median'])} → "
                     f"{number(later['interval']['median'])})"])
    return markdown_table([label, "Total", "Earlier / Later", "Prospective", "IPD yes",
                           "DSMB clearly present", "Median interval"], rows)


def direction_summary(collection):
    """Compare signs against the first scenario for the four main metrics."""
    first, *others = collection
    base = collection[first]
    notes = []
    for label, variable, level in (
        ("Prospective registration", "prospective_registration", "prospective"),
        ("IPD yes", "ipd_category", "yes"), ("DSMB clearly present", "dsmb_category", "present"),
        ("Median interval", None, None),
    ):
        def delta(summary):
            if variable:
                return contrast(summary, variable, level)
            return summary[LATER]["interval"]["median"] - summary[EARLIER]["interval"]["median"]
        original = direction(delta(base))
        changed = [f"{name} ({direction(delta(collection[name]))})" for name in others
                   if direction(delta(collection[name])) != original]
        notes.append(f"{label} was {original} in {first}. "
                     + (f"Direction differed in {', '.join(changed)}." if changed
                        else "The compared scenarios retained this direction."))
    return " ".join(notes)


def write_results_report(out, results):
    """Write the full results from analytical objects and row-level assignments."""
    summary, data, strict = results["summary"], results["data"], results["strict"]
    headers = ["Category", *summary]
    summaries = {
        variable: markdown_table(headers, period_summary_rows(summary, variable))
        for variable in LEVELS
    }
    interval_table = markdown_table(
        ["Group", "n", "Median", "Q1", "Q3", "IQR width", "Minimum", "Maximum"],
        [[group, *(number(value) for value in stats["interval"].values())] for group, stats in summary.items()],
    )
    *fisher, rank = results["tests"]
    fisher_table = markdown_table(["Comparison", "2×2 table", "Odds ratio", "Two-sided exact p"], [
        [row["comparison"], row["table"], row["odds_ratio"], f"{row['p_value']:.6f}"] for row in fisher
    ])
    threshold = ("No exploratory comparison reached the conventional 0.05 significance threshold."
                 if all(row["p_value"] >= .05 for row in fisher)
                 else "At least one unadjusted exploratory comparison was below 0.05.")
    rank_text = rank["note"] if rank["status"] != "performed" else (
        f"Mann–Whitney U = {number(rank['statistic'])}, p = {rank['p_value']:.6f} ({rank['method']}).")
    bounds = {row["group"]: row for row in results["bounds"] if row["scenario"] == "Possible range"}
    early, late = bounds[EARLIER], bounds[LATER]
    scenario_bound = lambda row, key: proportion(row[f"{key}_numerator"], row["denominator"])
    early_lower, early_upper = (scenario_bound(early, key) for key in ("lower", "upper"))
    late_lower, late_upper = (scenario_bound(late, key) for key in ("lower", "upper"))
    reversal = (late["upper_percent"] >= early["lower_percent"]
                if late["lower_percent"] < early["lower_percent"]
                else late["lower_percent"] <= early["upper_percent"])
    dsmb_direction = (
        "The direction did not reverse in the revalidated strict sample, although the estimates remain highly "
        "uncertain because of the small sample and unresolved registry entries."
        if not reversal else "The sensitivity bounds permit a tie or a change in descriptive direction."
    )
    assign = results["assignments"]
    baseline, ethics, symmetric = assign.values()
    switches = [f"{ident}: {baseline[ident]} by registration date → {ethics[ident]} by ethics approval date"
                for ident in baseline.index if baseline[ident] != ethics[ident]]
    unchanged_window = baseline.equals(symmetric)
    earliest = strict.registration_date.min().date()
    symmetric_text = (
        f"The earliest strict-sample registration date was {earliest}. The symmetric window starts on "
        f"{SYMMETRIC[EARLIER][0]}. It removed no strict-sample records and preserved period assignments. "
        "Identical membership accounts for identical estimates, so these estimates do not provide independent robustness evidence."
        if unchanged_window else
        f"The earliest strict-sample registration date was {earliest}. The symmetric window changed "
        f"{int(baseline.ne(symmetric).sum())} assignments."
    )
    text = f"""
# ChiCTR reanalysis results V3.1

## Search and screening

The {len(results['raw'])} query-level search hits represented {len(data)} normalized registry IDs after removing
{results['overlap']} duplicate/overlapping appearances across search queries. The reviewers initially
agreed on {len(data) - len(results['disagreements'])} records and disagreed on {len(results['disagreements'])}.
The final screening table assigns {len(results['excluded'])} exclusions. Primary reasons are
{', '.join(f'{reason} {count}' for reason, count in results['reasons'].items())}.

## Strict analysis sample

The adjudicated strict direct-in-vivo cohort contained {len(strict)} records.
{EARLIER} ({' to '.join(WINDOWS[EARLIER])}) had {summary[EARLIER]['n']} records.
{LATER} ({' to '.join(WINDOWS[LATER])}) had {summary[LATER]['n']} records.
{CUTOFF_NOTE}

## Study phase and funding

{summaries['phase_clean']}

{summaries['funding_category']}

Long-format estimates for proportions include 95% Wilson confidence intervals.

## Prospective registration

{summaries['prospective_registration']}

## IPD-sharing commitment

{summaries['ipd_category']}

IPD records express registry-reported sharing commitments. Actual data access requires separate verification.

## Registry-reported DSMB status

{summaries['dsmb_category']}

Pending records remain a separate category in the main analysis.

## Approval-to-registration interval

{interval_table}

Intervals are in days. All flagged values remained in the main analysis. Negative interval records were
{', '.join(f'{ident} ({value} days)' for ident, value in results['negative'].items())}.
IQR outliers were {', '.join(f'{ident} ({value} days)' for ident, value in results['outlier'].items())}.
{rank_text}

## Exploratory Fisher tests

{fisher_table}

Rows of each 2×2 table are Earlier then Later. Columns are the target category and the other records.
{fisher[0]['note']} {threshold} These are exploratory comparisons with no multiplicity adjustment and no causal interpretation.

## DSMB sensitivity analysis

Clearly reported present and treating pending as not clearly present use the same numerator.
The Earlier group spans {early_lower} to {early_upper}. The Later group spans {late_lower} to {late_upper}.
The upper bound counts the pending reports as present. {dsmb_direction}

## Eligibility sensitivity analysis

Scenario A is the strict analysis. B adds both E6 records. C adds only the E6 pigskin record.
D adds E5 and E6 records as an exploratory broadened cohort. Differences below are Later minus Earlier.

{sensitivity_summary(results['eligibility'], 'Scenario')}

{direction_summary(results['eligibility'])}

## Time-grouping sensitivity analysis

{sensitivity_summary(results['time_groups'], 'Grouping method')}

{direction_summary(results['time_groups'])}

Changes in ethics-date grouping: {', '.join(switches) if switches else 'none'}.
{symmetric_text}
Study start or first enrolment grouping was not performed because the variable was unavailable in the reconstructed dataset.

## Interpretation constraints

Small samples, unresolved DSMB entries and the selected eligibility and date windows limit this
descriptive, exploratory, hypothesis-generating registration-period comparison.
This is an all-age ChiCTR cohort. Clinical oversight and actual IPD access require sources beyond the
registry fields. An IIT/IND comparison was omitted because direct verification of regulatory status was unavailable.
"""
    write_doc(out, "reanalysis_results", text)


def write_validation_report(out, results):
    """Record actual values and results of every executed validation."""
    table = markdown_table(["Validation", "Status", "Actual", "Expected", "Details"], [
        (item["label"], "PASS" if item["passed"] else "FAIL",
         item["actual"], item["expected"], item["detail"])
        for item in results["checks"]
    ])
    title = "VALIDATION FAILED" if stop_on_failure(results) else "Analytical validation"
    write_doc(out, "validation_report", f"""
# V3.1 {title}

{table}

Author-confirmed search metadata is recorded in `{CSV_NAMES['search_log']}`.
IIT/IND analysis was omitted because direct verification of regulatory status was unavailable.
""")


def write_manual_review(out, results, delivery_issues=()):
    """Itemize every unresolved funding string and any genuine validation issues."""
    lines = ["# V3.1 manual review", ""]
    if "data" in results:
        data = results["data"]
        for value, rows in data.loc[data.manual_verification_required].groupby("funding_raw", sort=True):
            label = f"`{value}`" if value else "(blank)"
            lines.append(f"- Funding {label} requires manual verification. IDs: "
                         + ", ".join(sorted(rows.registration_id)) + ".")
    for item in results["checks"]:
        if not item["passed"]:
            lines.append(f"- {item['label']}. Actual: {item['actual']}. Expected: {item['expected']}. {item['detail']}")
    lines.extend(f"- {issue}" for issue in delivery_issues)
    write_doc(out, "manual_review_required", "\n".join(lines))


def write_codebook(out):
    criteria = "\n".join(f"- `{key}` — {value}" for key, value in CRITERIA.items())
    reasons = "\n".join(f"- {key} — {value}" for key, value in REASONS.items())
    scenarios = "\n".join(f"- `{key}` — {value}" for key, value in SCENARIOS.items())
    write_doc(out, "analysis_codebook", f"""
# V3.1 analysis codebook

All original screening columns remain in the analysis-ready table. `registration_id` strips whitespace
and standardizes case while preserving historic punctuation. Original dates, titles, status, phase,
funding, IPD and DSMB values remain traceable to the screening input.

## Screening

Each C flag encodes yes as 1 and no as 0.

{criteria}

`final_decision` is the original adjudicated decision. A value of 1 denotes inclusion and 0 denotes
exclusion. The strict cohort uses this decision directly. Each excluded record retains its primary reason.

{reasons}

E1 refers to a separately screened registry record. Search-query overlap measures repeated appearances of normalized IDs.

## Derived variables

- Registration periods use inclusive parsed calendar dates. {EARLIER} spans {' to '.join(WINDOWS[EARLIER])}.
  {LATER} spans {' to '.join(WINDOWS[LATER])}. {CUTOFF_NOTE}
- Registration status uses registry values 预注册 for prospective and 补注册 for retrospective.
  An empty or unrecognized entry is missing/unclear.
- Phase uses minimally standardized registry text. Unsupported values are Missing/unclear.
- IPD uses 是 for yes, 否 for no, a blank for missing, and other responses for unclear.
  The variable captures a sharing commitment.
- DSMB uses 有 for present, 无 for absent, 暂未确定 for pending, and other or blank responses for missing/unclear.
  The variable captures the registry response.
- Funding uses exact matches of the complete registry text. Categories are {', '.join(FUNDING)}.
  Explicit self-funding requires the designated self-funding wording. Unmatched entries require manual verification.
  Direct regulatory evidence is required for any IIT/IND classification.
- Interval is the registration calendar date minus the ethics approval calendar date, in days.
  A negative interval indicates registration before ethics approval.
- IQR outliers lie strictly below Q1 − 1.5×IQR or above Q3 + 1.5×IQR, calculated from the strict cohort.
  All negative values and outliers remain in the analysis.
- Proportions use each displayed group's registry records as the denominator and 95% Wilson intervals in long tables.

## Eligibility sensitivity scenarios

{scenarios}
""")


def write_captions(out, results):
    caption_reasons = {**REASONS, "E1": E1_FLOW_LABEL}
    reasons = "\n".join(f"- {reason} ({count}): {caption_reasons[reason]}"
                        for reason, count in results["reasons"].items())
    summary = results["summary"]
    write_doc(out, "figure_captions", f"""
# Figure captions V3.1

Submission figures are 180 mm wide at 300 dpi and encoded as LZW-compressed RGB TIFF.
PNG files provide internal previews of the same artwork.

## Registry screening flow

The flow follows {len(results['raw'])} query-level hits through de-duplication by normalized registration
ID, independent reviewer assessment and final adjudication. The {results['overlap']} removed appearances
represent repeated occurrences of normalized registration IDs across search queries. Among the
{len(results['data'])} unique registration IDs assessed, E1 applied to a separate ChiCTR record whose
title indicated withdrawal because of duplicate registration. E1 was therefore distinct from query-level overlap.
Primary reasons for the excluded records were:

{reasons}

## Approval-to-registration interval by registration period

Panel A displays all {summary[TOTAL]['n']} intervals, including the negative and IQR-flagged long intervals.
Panel B zooms to −20 to 110 days using the same coordinates and summaries. A dot is one registry record,
with fixed horizontal jitter. The square is the median and the vertical line is the interquartile range.
The dashed horizontal line marks a zero-day interval. The registration date defines period assignment.

## Registry-reported DSMB status

The 100% stacked columns summarize registry status by period.
{EARLIER} has {summary[EARLIER]['n']} records and {LATER} has {summary[LATER]['n']}.
Labels give the original count, period denominator and percentage. Pending entries remain distinct from
reported absence. Registry-reported status cannot independently establish actual oversight.
""")


def write_comparison(out, results):
    verified = all(item["passed"] for item in results["checks"]
                   if item["label"].startswith(("V2 ", "V3 ")))
    unchanged = verified and not stop_on_failure(results)
    checked = results.get("historical_versions_checked", [])
    status = ("Yes" if unchanged else "No") if checked else "Historical audit not run"
    baseline_exp = ("Registration IDs and record-level analytical values were checked against "
                    + ", ".join(checked) + " after canonicalizing the two display labels."
                    if checked else "Optional historical exports were unavailable or not requested. "
                    "Use verify_release.py to compare with the frozen V3.1 reference.")
    issues = [f"- {item['label']}. Actual: {item['actual']}. Expected: {item['expected']}."
              for item in results["checks"] if not item["passed"] and item["critical"]]
    text = f"""# V2 / V3 / V3.1 comparison

Core analytical results unchanged: {status}

{baseline_exp if 'core' in results else 'Analytical validation ended before all historical comparisons could be run.'}

- Period labels now use Earlier registration period and Later registration period throughout V3.1.
- The self-funding display label is `self-funded`. The two explicitly named industry strings have exact codebook entries.
- Zero-cell odds ratios are suppressed in manuscript-facing results. The raw SciPy odds ratio and exact p-value remain available.
- The Mann–Whitney branch evaluates sample size and calculates a two-sided test when eligible.
- Table 2a includes registry phase, registration, funding and interval summaries. Table 2b contains descriptive IPD and DSMB rows.
  A separate file holds exploratory tests.
- The figures use a reviewer-adjudication flow, a full-range and zoomed interval pair, and 100% DSMB composition.
  Submission exports are LZW-compressed RGB TIFF at 180 mm and 300 dpi, with PNG previews.
- The unified script generates HTML provenance, screening discrepancies, exclusions, scenario membership,
  per-check validation, exact package versions and file hashes.

## Unexpected differences or failed checks

{chr(10).join(issues) if issues else 'None identified in the validated cohort and core results.'}
"""
    (out / COMPARISON).write_text(text, encoding="utf-8")


def package_versions():
    return {name: version(name) for name in PACKAGES}


def write_readme(out):
    descriptions = {
        "analysis_ready": "Strict cohort with original screening and derived variables",
        "search_term_counts": "Counts for the eight predefined search terms",
        "screening_flow_counts": "Screening and reason counts",
        "source_html_manifest": "Source HTML availability, size and SHA-256",
        "screening_discrepancies": "Record-level reviewer differences and final decisions",
        "excluded_records_with_reasons": "Excluded records and adjudicated reason codes",
        "funding_codebook": "Exact-string funding assignments and unmatched values",
        "funding_summary": "Funding distributions and Wilson limits",
        "inferential_tests": "Separate exploratory tests, zero-cell handling and conditional rank test",
        "table2a_long": "Registry phase, status, funding and interval statistics in long format",
        "table2b_long": "IPD and DSMB distributions in long format",
        "table2a_manuscript_ready": "Formatted baseline characteristics table",
        "table2b_manuscript_ready": "Formatted descriptive transparency indicators",
        "dsmb_sensitivity_analysis": "Pending-status bounds",
        "eligibility_sensitivity_analysis": "Statistics by eligibility scenario",
        "time_grouping_sensitivity_analysis": "Statistics under alternative period definitions",
        "sensitivity_scenario_membership": "Registration IDs and scenario flags",
        "sensitivity_scenario_codebook": "Scenario definitions and cohort counts",
        "search_log": "Query hits, source-page counts and search-date provenance",
    }
    outputs = "\n".join(f"- `{CSV_NAMES[key]}` — {description}" for key, description in descriptions.items())
    figures = "\n".join(f"- `{stem}.tiff` and `{stem}.png` — {label} submission figure and preview"
                        for label, stem in FIGURES.items())
    write_doc(out, "README", f"""
# ChiCTR V3.1 reproducibility

Run from the directory that contains `{SCRIPT.name}`.
The primary inputs are `data/{RAW.name}`, `data/{SCREEN.name}` and the frozen source HTML manifest in `data/`.
The source manifest documents the author-side HTML inventory. An optional `--html-dir` checks source bytes.
The `--history-root` option checks available V2/V3 exports for an optional audit.

```powershell
python -m pip install -r {OUT.name}/{REQUIREMENTS}
python -B {SCRIPT.name} --data-dir data --output-dir clean_run
python -B {SCRIPT.name} --data-dir data --output-dir clean_run --overwrite-generated
```

Open `{NOTEBOOK.name}` and run all cells in a Python kernel with the listed dependencies.
The notebook imports the V3.1 script. Keep both files together when sharing.
The script package list pins the versions used for this analysis and notebook.

The default output directory is `{OUT.name}`. Use a separate directory for clean-run output.
`--overwrite-generated` or `main(overwrite_generated=True)` replaces only enumerated V3.1 outputs.
For an existing analysis, run `python -B {SCRIPT.name} --refresh-figures` to update the figures,
their documentation and the manifest without writing to the frozen analytical files.
Use `--refresh-metadata` for a metadata-only update of an existing analysis.
The notebook uses figure refresh when the completed analytical files are already available.
Submission TIFFs are RGB, LZW compressed and rendered directly at 180 mm wide and 300 dpi.
The PNG previews have matching dimensions.
The two-run comparison checks reported CSV and Markdown content and excludes the timestamped manifest.
Use `python -B {SCRIPT.name} --execute-notebook` to execute and save the notebook after a first run,
then `python -B {SCRIPT.name} --finalize` to verify the saved notebook and mark the delivery.

{CUTOFF_NOTE}
IIT/IND status requires direct regulatory evidence. This analysis does not infer status from funding or phase.

## Search metadata

- Original search date — {SEARCH_METADATA['original_search_date']}
- Revalidation search date — {SEARCH_METADATA['revalidation_search_date']}
- Eligibility cutoff — {SEARCH_METADATA['eligibility_cutoff']}

These author-confirmed dates are also recorded in `{CSV_NAMES['search_log']}`.
The eligibility cutoff is the end of the existing registration window.

## Output guide

{outputs}
{figures}
- `{DOC_NAMES['reanalysis_results']}` — main estimates, tests and sensitivity results
- `{DOC_NAMES['validation_report']}` — actual and expected values for each executed check
- `{DOC_NAMES['analysis_codebook']}` — variables, coding and scenario definitions
- `{DOC_NAMES['figure_captions']}` — captions for the three figures
- `{DOC_NAMES['manual_review_required']}` — record-specific manual verification items
- `{DOC_NAMES['README']}` — these run instructions
- `{COMPARISON}` — reconciliation with V2 and V3
- `{REQUIREMENTS}` — exact package versions
- `{MANIFEST}` — environment, provenance, validation status and file hashes
- `{IDEMPOTENCE}` — first and repeat hashes with per-file match flags, generated on explicit repeat
""")
    content = "\n".join(f"{name}=={value}" for name, value in package_versions().items())
    (out / REQUIREMENTS).write_text(content + "\n", encoding="utf-8")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def generated_hashes(out, names):
    return {name: sha(out / name) for name in sorted(names) if (out / name).is_file()}


def inspect_figure(path):
    """Read submission metadata from the encoded pixels and TIFF tags."""
    with Image.open(BytesIO(path.read_bytes())) as image:
        metadata = {
            "format": image.format,
            "mode": image.mode,
            "width_px": image.width,
            "height_px": image.height,
            "dpi": tuple(float(value) for value in image.info.get("dpi", ())),
        }
        if image.format == "TIFF":
            metadata.update(
                compression_tag=image.tag_v2.get(259),
                resolution_unit=image.tag_v2.get(296),
            )
        image.load()
    return metadata


def check_figure_formats(out, labels=FIGURES):
    """Validate file type, 300 dpi dimensions, color mode and lossless compression."""
    issues = []
    for label in labels:
        stem = FIGURES[label]
        before = len(issues)
        height = round(FIGURE_HEIGHTS[label] * FIGURE_DPI)
        tiff_path = out / f"{stem}.tiff"
        png_path = out / f"{stem}.png"
        for path, file_format in ((tiff_path, "TIFF"), (png_path, "PNG")):
            try:
                image = inspect_figure(path)
            except (OSError, ValueError) as error:
                issues.append(f"{path.name}: cannot decode with Pillow ({error}).")
                continue
            if image["format"] != file_format or image["mode"] != "RGB":
                issues.append(f"{path.name}: expected RGB {file_format}.")
            if (image["width_px"], image["height_px"]) != (FIGURE_WIDTH_PX, height):
                issues.append(f"{path.name}: expected {FIGURE_WIDTH_PX} × {height} px.")
            if len(image["dpi"]) != 2 or any(abs(value - FIGURE_DPI) >= .05 for value in image["dpi"]):
                issues.append(f"{path.name}: expected {FIGURE_DPI} dpi on both axes.")
            if file_format == "TIFF" and (image["compression_tag"], image["resolution_unit"]) != (5, 2):
                issues.append(f"{path.name}: expected LZW (tag 259=5) and inch units (tag 296=2).")
        if len(issues) != before:
            continue
        with Image.open(BytesIO(tiff_path.read_bytes())) as tiff, Image.open(png_path) as png:
            if tiff.tobytes() != png.tobytes():
                issues.append(f"{stem}: submission and preview pixels differ.")
    return issues


def check_generated_files(out, *, all_reports=True, figures_dir=None, rendered_figures=()):
    """Check output encodings, image specifications and absence of obsolete labels."""

    required = MAIN_FILES if all_reports else tuple(name for name in MAIN_FILES if name != DOC_NAMES["validation_report"])
    reused = tuple(name for name in FIGURES if name not in rendered_figures) if figures_dir is not None else ()
    reused_files = {f"{FIGURES[name]}.{ext}" for name in reused for ext in FIGURE_FORMATS}
    issues = []
    for name in required:
        path = (figures_dir if name in reused_files else out) / name
        if not path.is_file() or path.stat().st_size == 0:
            issues.append(f"{name} is missing or empty.")
            continue
        if path.suffix == ".csv":
            with path.open("rb") as handle:
                if handle.read(3) != b"\xef\xbb\xbf":
                    issues.append(f"{name} lacks a UTF-8 BOM.")
            read_csv(path)
        if path.suffix in (".csv", ".md", ".txt"):
            if BANNED_TEXT.search(path.read_text(encoding="utf-8-sig")):
                issues.append(f"{name} contains a superseded label.")
    if reused:
        return issues + check_figure_formats(out, rendered_figures) + check_figure_formats(figures_dir, reused)
    return issues + check_figure_formats(out)


def write_manifest(out, protected_start, validation_status, status, delivery=None, *, data_dir=DATA):
    """Record provenance and outputs, excluding the manifest's own hash."""
    now = datetime.now(timezone(timedelta(hours=8), "Asia/Shanghai"))
    payload = {
        "run_timestamp": now.isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai",
        "python_version": platform.python_version(),
        "package_versions": package_versions(),
        "inputs": [{"path": f"data/{name}", "size_bytes": (data_dir / name).stat().st_size,
                    "sha256": sha(data_dir / name)}
                   for name in (RAW.name, SCREEN.name, CSV_NAMES["source_html_manifest"])],
        "script": {"path": SCRIPT.name, "sha256": sha(SCRIPT)},
        "date_windows": WINDOWS,
        "search_metadata": SEARCH_METADATA,
        "symmetric_window": SYMMETRIC,
        "random_seed": RNG_SEED,
        "outputs_sha256": generated_hashes(out, KNOWN_FILES - {MANIFEST}),
        "figures": {
            "nominal_width_mm": FIGURE_WIDTH_MM,
            "minimum_font_pt": MIN_FIGURE_FONT_PT,
            "file_metadata": {name: inspect_figure(out / name) for name in FIGURE_FILES
                              if validation_status == "passed" and (out / name).is_file()},
        },
        "protected_baseline": protected_start,
        "validation_status": validation_status,
        "status": status,
    }
    if delivery:
        payload["delivery_verification"] = delivery
    write_json(out / MANIFEST, payload)


def prepare_output(output_dir, overwrite_generated, data_dir):
    """Keep generated output separate from code, data and frozen references."""
    path = Path(output_dir).resolve()
    protected = (ROOT, data_dir.resolve())
    if any(source == path or source.is_relative_to(path) for source in protected):
        raise ValueError("Choose an output directory separate from the code and data trees.")
    if path.is_relative_to(data_dir.resolve()) or "reference" in (part.casefold() for part in path.parts):
        raise ValueError("Choose a clean-run output directory outside the input and reference trees.")
    if path.exists() and not overwrite_generated:
        raise FileExistsError("Output already exists. Use --overwrite-generated for a deliberate repeat.")
    if path.exists() and not (path / MANIFEST).is_file():
        raise FileExistsError("An existing output directory must contain a V3.1 run manifest.")
    for name in KNOWN_FILES:
        target = path / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Refusing a redirected or non-file V3.1 output: {target}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def publish(stage, out, names, *, skip_unchanged=False):
    """Replace only explicitly listed files using same-filesystem moves."""
    for name in names:
        source, target = stage / name, out / name
        if skip_unchanged and target.is_file() and sha(source) == sha(target):
            continue
        source.replace(target)


@contextmanager
def staging_directory(out):
    """Use inherited workspace permissions and clean only our staged file names."""
    stage = out / f".v3_1-stage-{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    finally:
        for name in KNOWN_FILES:
            (stage / name).unlink(missing_ok=True)
        stage.rmdir()


def verification_summary(results):
    """Summarize cohort facts and validation outcomes for the notebook and CLI."""
    core = results["core"]
    phrases = [
        f"ChiCTR V3.1 core: {len(results['raw'])} query hits / {len(results['data'])} unique records",
        f"{core[TOTAL]['n']} strict records ({core[EARLIER]['n']} Earlier, {core[LATER]['n']} Later)",
        f"prospective {core[TOTAL]['prospective']}/{core[TOTAL]['n']}",
        f"IPD yes {core[TOTAL]['ipd_yes']}/{core[TOTAL]['n']}",
        f"DSMB present/absent/pending {core[TOTAL]['dsmb'][:3]}",
        f"interval median and quartiles {core[TOTAL]['interval'][:3]} days",
    ]
    return " | ".join(phrases)


def main(output_dir=OUT, overwrite_generated=False, *, figures_only=False, metadata_only=False,
         data_dir=DATA, history_root=None, html_dir=None):
    """Generate and return one structured V3.1 analytical result."""
    if figures_only and metadata_only:
        raise ValueError("Choose either figure refresh or metadata refresh.")
    target = os.environ.get("CHICTR_V31_FIGURE_TARGET") if figures_only else None
    if target is not None and target not in FIGURES:
        raise ValueError(f"Unknown figure refresh target: {target}")
    figures_to_render = () if metadata_only else (target,) if target else tuple(FIGURES)
    retained_figures = set(FIGURES) - set(figures_to_render)
    retained_figure_files = {f"{FIGURES[name]}.{ext}" for name in retained_figures for ext in FIGURE_FORMATS}
    scoped_refresh = figures_only or metadata_only
    data_dir = Path(data_dir)
    history_root = None if history_root is None else Path(history_root)
    out = prepare_output(output_dir, overwrite_generated, data_dir)
    old_manifest = out / MANIFEST
    prior = json.loads(old_manifest.read_text(encoding="utf-8")) if old_manifest.is_file() else {}
    if scoped_refresh and not prior:
        raise ValueError("A scoped refresh requires an existing V3.1 manifest and analytical outputs.")
    protected_start = prior.get("protected_baseline", snapshot_protected_files(data_dir, history_root))
    previous_hashes = generated_hashes(out, CORE_FILES) if overwrite_generated else {}
    results = collect_results(data_dir, history_root=history_root, html_dir=html_dir)
    with staging_directory(out) as stage:
        current_protected = snapshot_protected_files(data_dir, history_root)
        changed = sorted(path for path in protected_start.keys() | current_protected.keys()
                         if protected_start.get(path) != current_protected.get(path))
        check(results, "Protected input and historical file changes (SHA-256 or mtime)", changed, [])
        if stop_on_failure(results):
            write_validation_report(stage, results)
            write_manual_review(stage, results)
            write_comparison(stage, results)
            if not scoped_refresh:
                publish(stage, out, (DOC_NAMES["validation_report"], DOC_NAMES["manual_review_required"], COMPARISON))
            write_manifest(out, protected_start, "failed", "VALIDATION FAILED", data_dir=data_dir)
            for item in results["checks"]:
                if not item["passed"]:
                    print(f"VALIDATION FAILED | {item['label']} | {item['actual']} | expected {item['expected']}")
            raise RuntimeError("VALIDATION FAILED. Consult the V3.1 validation and manual review reports.")
        write_record_level_outputs(stage, results)
        write_manuscript_tables(stage, results)
        write_results_report(stage, results)
        write_codebook(stage)
        write_captions(stage, results)
        write_readme(stage)
        write_comparison(stage, results)
        write_manual_review(stage, results)
        if scoped_refresh:
            baseline_hashes = prior["outputs_sha256"]
            frozen = (set(MAIN_FILES) - set(METADATA_REFRESH_FILES) if metadata_only
                      else {*FROZEN_ANALYSIS_FILES, *retained_figure_files})
            current = generated_hashes(out, frozen)
            recomputed = generated_hashes(stage, frozen)
            recomputed.update({name: current[name] for name in retained_figure_files if name in current})
            changed = sorted(name for name in frozen
                             if baseline_hashes.get(name) != current.get(name)
                             or current.get(name) != recomputed.get(name) or name not in current)
            if changed:
                write_manifest(out, protected_start, "failed", "VALIDATION FAILED", data_dir=data_dir)
                raise RuntimeError("VALIDATION FAILED. Frozen analysis differs: " + ", ".join(changed))
        if figures_to_render:
            render = {
                "screening": create_screening_flow_figure,
                "interval": create_interval_figure,
                "dsmb": create_dsmb_figure,
            }
            with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                                 "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
                                 "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False}):
                for name in figures_to_render:
                    render[name](stage, results)
        write_validation_report(stage, results)
        problems = check_generated_files(stage, figures_dir=out if retained_figures else None,
                                         rendered_figures=figures_to_render)
        detail = (f"RGB TIFF and PNG pairs at {FIGURE_DPI} dpi and {FIGURE_WIDTH_PX} px wide. "
                  f"TIFF compression tag 259=5 (LZW). Rendered text is at least {MIN_FIGURE_FONT_PT} pt "
                  "and inside the canvas.")
        check(results, "Generated CSV encoding/readability and submission image checks", problems, [], detail=detail)
        write_validation_report(stage, results)
        if problems:
            write_manual_review(stage, results)
            if not scoped_refresh:
                publish(stage, out, (DOC_NAMES["validation_report"], DOC_NAMES["manual_review_required"]))
            write_manifest(out, protected_start, "failed", "VALIDATION FAILED", data_dir=data_dir)
            raise RuntimeError("VALIDATION FAILED. Generated-file issues are recorded in the validation report.")
        hashes = generated_hashes(stage, CORE_FILES)
        if previous_hashes:
            differences = {
                name: {"first_sha256": previous_hashes.get(name), "second_sha256": hashes[name],
                       "match": previous_hashes.get(name) == hashes[name]}
                for name in sorted(CORE_FILES)
            }
            repeated = {"all_match": all(row["match"] for row in differences.values()), "files": differences}
            write_json(stage / IDEMPOTENCE, repeated)
            results["idempotence"] = repeated
            if not repeated["all_match"] and not scoped_refresh:
                issues = [f"Repeat-run SHA-256 mismatch: {name}" for name, row in differences.items() if not row["match"]]
                write_manual_review(stage, results, issues)
        if metadata_only:
            generated = METADATA_REFRESH_FILES
        elif figures_only:
            generated = tuple(name for name in FIGURE_REFRESH_FILES if name not in retained_figure_files)
        else:
            generated = MAIN_FILES
        names = [*generated, *([IDEMPOTENCE] if previous_hashes else [])]
        publish(stage, out, names, skip_unchanged=figures_only)
    pending = "analytical validation passed; execution evidence pending"
    if any(not item["passed"] for item in results["checks"]):
        pending = "manual verification pending for validation exceptions"
    if previous_hashes and not results["idempotence"]["all_match"]:
        pending = "repeat-run differences require review"
    write_manifest(out, protected_start, "passed", pending, data_dir=data_dir)
    print(verification_summary(results))
    if scoped_refresh:
        print(f"Frozen output files unchanged: {len(frozen)}")
    if previous_hashes:
        print(f"Repeat-run hashes identical: {results['idempotence']['all_match']} ({len(CORE_FILES)} files)")
    return results


def execute_notebook(*, data_dir=DATA, output_dir=OUT, notebook_output=None):
    """Execute the self-contained notebook and save only on successful execution."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(nb, timeout=180, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    kernel_env = dict(os.environ, CHICTR_V31_DATA_DIR=str(Path(data_dir).resolve()),
                      CHICTR_V31_OUTPUT_DIR=str(Path(output_dir).resolve()))
    client.execute(env=kernel_env)
    if notebook_output is not None:
        nbformat.write(nb, notebook_output)
    print("Notebook executed successfully.")


def finalize(output_dir=OUT, *, data_dir=DATA, history_root=None, executed_notebook=None):
    """Verify the saved notebook, repeat hashes and preserved files before completion."""
    import nbformat

    out = Path(output_dir)
    data_dir = Path(data_dir)
    manifest = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    issues = check_generated_files(out)
    current_outputs = generated_hashes(out, KNOWN_FILES - {MANIFEST})
    if manifest.get("outputs_sha256") != current_outputs:
        issues.append("Current output hashes differ from the analysis manifest.")
    repeat_file = out / IDEMPOTENCE
    repeat = json.loads(repeat_file.read_text(encoding="utf-8")) if repeat_file.exists() else {}
    if not repeat.get("all_match") or set(repeat.get("files", {})) != set(CORE_FILES):
        issues.append("Repeat-run comparison is missing, incomplete or unequal.")
    else:
        for name, item in repeat["files"].items():
            if not item["match"] or not item["first_sha256"] == item["second_sha256"] == sha(out / name):
                issues.append(f"Saved output differs from the repeat-run proof: {name}")
    old = manifest["protected_baseline"]
    if old != snapshot_protected_files(data_dir, history_root):
        issues.append("A protected input or historical file changed after the first run.")
    executed_notebook = Path(executed_notebook) if executed_notebook else NOTEBOOK
    nb = nbformat.read(executed_notebook, as_version=4)
    cells = [cell for cell in nb.cells if cell.cell_type == "code"]
    outputs = [output for cell in cells for output in cell.outputs]
    notebook_stream = "\n".join(output.get("text", "") for output in outputs if output.output_type == "stream")
    images = sum("image/png" in output.get("data", {}) for output in outputs)
    if (not cells or not all(cell.execution_count for cell in cells)
            or any(output.output_type == "error" for output in outputs)
            or f"V3.1 script SHA-256: {sha(SCRIPT)}" not in notebook_stream
            or "Repeat-run hashes identical: True" not in notebook_stream
            or images != len(FIGURES)):
        issues.append("Saved notebook lacks current-script execution, matching repeat evidence or all three figures.")
    if BANNED_TEXT.search(NOTEBOOK.read_text(encoding="utf-8")) or BANNED_TEXT.search(SCRIPT.read_text(encoding="utf-8")):
        issues.append("The notebook or script contains a superseded label.")
    if manifest["validation_status"] != "passed":
        issues.append("Analytical validation failed.")
    if manifest["status"] == "manual verification pending for validation exceptions":
        issues.append("A validation exception requires manual review.")
    if issues:
        results = collect_results(data_dir, history_root=history_root)
        write_manual_review(out, results, issues)
        write_manifest(out, old, manifest["validation_status"], "delivery verification failed", data_dir=data_dir)
        raise RuntimeError("\n".join(issues))
    delivery = {
        "notebook_path": executed_notebook.name, "notebook_sha256": sha(executed_notebook),
        "executed_code_cells": len(cells), "embedded_pngs": images,
        "identical_repeat_files": len(repeat["files"]), "protected_files_unchanged": len(old),
    }
    write_manifest(out, old, "passed", "completed", delivery, data_dir=data_dir)
    print(f"V3.1 verified: {len(KNOWN_FILES)} files in {out}")
    print(f"Protected files unchanged: {len(old)}")
    print(f"Manual review: {out / DOC_NAMES['manual_review_required']}")
    for figure in FIGURES.values():
        print(f"{out / figure}.tiff | {out / figure}.png")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--overwrite-generated", action="store_true")
    actions.add_argument(
        "--refresh-figures", action="store_true",
        help="Refresh figures. Set CHICTR_V31_FIGURE_TARGET to screening, interval or dsmb for one figure.",
    )
    actions.add_argument("--refresh-metadata", action="store_true")
    actions.add_argument("--execute-notebook", action="store_true")
    actions.add_argument("--finalize", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--history-root", type=Path)
    parser.add_argument("--html-dir", type=Path)
    parser.add_argument("--executed-notebook", type=Path)
    args = parser.parse_args()
    if args.execute_notebook:
        execute_notebook(data_dir=args.data_dir, output_dir=args.output_dir,
                         notebook_output=args.executed_notebook)
    elif args.finalize:
        finalize(args.output_dir, data_dir=args.data_dir, history_root=args.history_root,
                 executed_notebook=args.executed_notebook)
    elif args.refresh_figures:
        main(args.output_dir, True, figures_only=True, data_dir=args.data_dir,
             history_root=args.history_root, html_dir=args.html_dir)
    elif args.refresh_metadata:
        main(args.output_dir, True, metadata_only=True, data_dir=args.data_dir,
             history_root=args.history_root, html_dir=args.html_dir)
    else:
        main(args.output_dir, args.overwrite_generated, data_dir=args.data_dir,
             history_root=args.history_root, html_dir=args.html_dir)


if __name__ == "__main__":
    cli()
