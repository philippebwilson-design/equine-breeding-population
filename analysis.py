#!/usr/bin/env python3
"""Analysis for the UK native-equine ten-year breeding-population study.

Code authors: Philippe B. Wilson and Samuel White. Version 1.0.0.
ChatGPT/Codex assisted code drafting, refactoring and reproducibility checks.

Tested with Python 3.12.16 and the following dependencies:
    pandas==2.2.3, numpy==2.3.5, scipy==1.17.0, matplotlib==3.10.8

Install the dependencies, then run from the directory containing the inputs:
    python -m pip install pandas==2.2.3 numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
    python analysis.py --source fangr_timeseries_2024-15may25i.csv \
        --later-source fangr_timeseries_20260514.csv --output-dir results

The primary input is the author's retained original Defra CSV, supplied
alongside this script. It is associated with the 2024 inventory, released in
2025. The later extract is used only to check overlapping values; it does not
supply primary analysis data. Both exact inputs are required to reproduce the
reported cross-release checks. Missing observations are not treated as zero.

Primary source collection:
    https://www.gov.uk/government/statistics/uk-farm-animal-genetic-resources-fangr-breed-inventory-results
Primary filename: fangr_timeseries_2024-15may25i.csv
Primary SHA-256:
    1652bdeddeadba4f2be9508c1f917bb0d49aea51af6ad49fa856365e246fe055
The historical direct-download URL has not been recovered, so the retained
file has not been independently matched to a historical Defra server download.
The current Defra download must not be substituted for it; a newer release has
different bytes. The filename does not establish whether the retained snapshot
includes the category correction announced by Defra on 28 May 2025.

QA-only filename: fangr_timeseries_20260514.csv
QA-only direct Defra download (verified 9 December 2026):
    https://assets.publishing.service.gov.uk/media/6a5a206e5ca06bf11ccb43d7/fangr_timeseries_20260514.csv
QA-only SHA-256:
    08a3e6aac3e7a86d9abc25fd7cd810d3be64f53c0820c78f7173b9e3968fda1e

The supplied revised male counts are used as reported. Their administrative
retention and death-recording rules have not been independently established
from public documentation. The retained output label ten_year_living_males
does not establish equivalence to the documented female ten-year rule.

This script writes nine analytical CSVs, a JSON summary and three figures
in PNG and PDF format. Source data are not embedded in this code file.

The MIT licence below applies to the code. The accompanying Defra CSV retains
its separate source terms: contains public sector information licensed under
the Open Government Licence v3.0, except where otherwise stated by the source.
    https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
"""

# MIT License
#
# Copyright (c) 2026 The contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
from scipy import stats


VARIABLE_MAP = {
    "females": "female_registrations",
    "males": "male_registrations",
    "dams": "annual_dams",
    "sires": "annual_sires",
    "flocks": "breeding_herds",
    "effpop": "official_annual_parent_ne",
    "equine bfemales": "ten_year_living_females",
    "equine bmales": "ten_year_living_males",
}

COLOURS = {
    "ten_year_living_females": "#0072B2",  # Okabe-Ito blue
    "annual_dams": "#D55E00",  # Okabe-Ito vermillion
    "female_registrations": "#009E73",  # Okabe-Ito bluish green
    "annual_ne": "#D55E00",
    "ten_year_ne": "#0072B2",
    "threshold": "#222222",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


SOURCE_HASHES = {
    "primary": "1652bdeddeadba4f2be9508c1f917bb0d49aea51af6ad49fa856365e246fe055",
    "later": "08a3e6aac3e7a86d9abc25fd7cd810d3be64f53c0820c78f7173b9e3968fda1e",
}


def validate_source_frame(frame: pd.DataFrame, role: str) -> None:
    """Check source structure before selecting or reshaping records."""
    keys = ["species", "breed_name", "year", "population_variable"]
    required = set(keys + ["native", "values"])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{role} source is missing columns: {sorted(missing)}")
    if frame[keys].isna().any().any():
        raise ValueError(f"{role} source contains missing record keys")
    if frame.duplicated(keys).any():
        raise ValueError(f"{role} source contains duplicate record keys")
    years = pd.to_numeric(frame["year"], errors="raise")
    if not np.isfinite(years).all() or not (years % 1 == 0).all():
        raise ValueError(f"{role} source contains invalid years")
    values = pd.to_numeric(frame["values"].dropna(), errors="raise")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{role} source contains invalid counts")


def read_source(path: Path, role: str) -> pd.DataFrame:
    """Require the archived bytes used for this manuscript."""
    if not path.is_file():
        raise ValueError(f"{role} source file does not exist: {path}")
    if sha256(path) != SOURCE_HASHES[role]:
        raise ValueError(
            f"{role} source checksum does not match the archived study input. "
            "Use the exact study inputs identified by the SHA-256 values in this script."
        )
    frame = pd.read_csv(path, low_memory=False)
    validate_source_frame(frame, role)
    return frame


def positive_denominator_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Leave ratios undefined when the denominator is missing or non-positive."""
    return numerator / denominator.where(denominator > 0)


def absolute_annual_changes(series: pd.Series) -> pd.Series:
    """Use consecutive calendar years with observed counts and a positive base."""
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("Annual series must have unique years in ascending order")
    previous = series.shift(1)
    consecutive = series.index.to_series().diff().eq(1)
    valid = series.notna() & previous.notna() & previous.gt(0) & consecutive
    return ((series / previous - 1.0).abs() * 100.0).loc[valid]


def year_range(values: pd.Series, years: pd.Series) -> tuple[str, int, int]:
    mask = values.notna()
    observed = sorted(years.loc[mask].astype(int).unique().tolist())
    if not observed:
        return "None", 0, 0
    expected = set(range(observed[0], observed[-1] + 1))
    missing_internal = len(expected.difference(observed))
    return f"{observed[0]}-{observed[-1]}", len(observed), missing_internal


def effective_size(males: pd.Series, females: pd.Series) -> pd.Series:
    valid = males.notna() & females.notna() & (males > 0) & (females > 0)
    result = pd.Series(np.nan, index=males.index, dtype=float)
    result.loc[valid] = (
        4.0
        * males.loc[valid]
        * females.loc[valid]
        / (males.loc[valid] + females.loc[valid])
    )
    return result


def rank_biserial_positive_difference(difference: pd.Series) -> float:
    nonzero = difference.dropna()
    nonzero = nonzero[nonzero != 0]
    if nonzero.empty:
        raise ValueError("Rank-biserial effect requires a nonzero paired difference")
    ranks = stats.rankdata(np.abs(nonzero.to_numpy()))
    positive = float(ranks[nonzero.to_numpy() > 0].sum())
    negative = float(ranks[nonzero.to_numpy() < 0].sum())
    return (positive - negative) / (positive + negative)


def wilcoxon_record(
    table: pd.DataFrame,
    comparator: str,
    revised: str = "ten_year_living_females_median_abs_change_pct",
) -> dict[str, float | int | str]:
    paired = table[[revised, comparator]].dropna()
    # Difference is comparator minus revised, so positive values favour lower
    # volatility under the ten-year method.
    difference = paired[comparator] - paired[revised]
    if difference.empty or not np.isfinite(difference).all():
        raise ValueError("Wilcoxon comparison requires finite paired differences")
    if difference.eq(0).any() or difference.abs().duplicated().any():
        raise ValueError(
            "The study's exact Wilcoxon calculation requires no zero differences "
            "or tied absolute differences; review the statistical method for these data."
        )
    test = stats.wilcoxon(
        paired[revised], paired[comparator], alternative="two-sided", method="exact"
    )
    return {
        "comparison": f"{comparator} versus {revised}",
        "n_breeds": int(len(paired)),
        "wilcoxon_w": float(test.statistic),
        "p_two_sided_exact": float(test.pvalue),
        "rank_biserial_effect": float(rank_biserial_positive_difference(difference)),
        "breeds_with_lower_revised_volatility": int((difference > 0).sum()),
        "median_paired_difference_percentage_points": float(difference.median()),
    }


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def figure_trajectories(data: pd.DataFrame, output_dir: Path) -> None:
    breeds = sorted(
        data.loc[data["ten_year_living_females"].notna(), "breed_name"].unique()
    )
    ncols, nrows = 3, 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.69, 8.55), sharex=True)
    axes = axes.ravel()
    for axis, breed in zip(axes, breeds):
        values = data.loc[data["breed_name"].eq(breed)].sort_values("year")
        axis.plot(
            values["year"],
            values["ten_year_living_females"],
            color=COLOURS["ten_year_living_females"],
            marker="o",
            markersize=2.3,
            markeredgewidth=0,
        )
        axis.set_title(breed, loc="left", fontsize=7.6, pad=2.5)
        axis.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        axis.set_xlim(2009.7, 2024.3)
        axis.set_xticks([2010, 2014, 2018, 2024])
        axis.tick_params(length=2.2, width=0.6, pad=1.5)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.45)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for axis in axes[len(breeds) :]:
        axis.axis("off")
    fig.supxlabel("Reporting year", y=0.006, fontsize=8.5)
    fig.supylabel("Ten-year living breeding-female population (count)", x=0.005, fontsize=8.5)
    fig.subplots_adjust(left=0.095, right=0.995, bottom=0.045, top=0.995, hspace=0.65, wspace=0.34)
    save_figure(fig, output_dir / "Figure_1_native_equine_trajectories")


def figure_volatility(volatility: pd.DataFrame, output_dir: Path) -> None:
    order = volatility.sort_values(
        "ten_year_living_females_median_abs_change_pct", ascending=True
    )["breed_name"].tolist()
    y = np.arange(len(order))
    fig, axis = plt.subplots(figsize=(6.69, 6.9))
    for position, breed in enumerate(order):
        row = volatility.loc[volatility["breed_name"].eq(breed)].iloc[0]
        values = [
            row["ten_year_living_females_median_abs_change_pct"],
            row["annual_dams_median_abs_change_pct"],
            row["female_registrations_median_abs_change_pct"],
        ]
        axis.plot([min(values), max(values)], [position, position], color="#B8B8B8", lw=0.8, zorder=1)
    for column, marker, label in [
        ("ten_year_living_females_median_abs_change_pct", "o", "Ten-year living females"),
        ("annual_dams_median_abs_change_pct", "s", "Annual dams"),
        ("female_registrations_median_abs_change_pct", "^", "Female registrations"),
    ]:
        series = volatility.set_index("breed_name").loc[order, column]
        base_key = column.replace("_median_abs_change_pct", "")
        axis.scatter(
            series,
            y,
            s=28,
            marker=marker,
            color=COLOURS[base_key],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
            label=f"{label} (median {series.median():.1f}%)",
        )
    axis.set_yticks(y, order)
    axis.set_xscale("log")
    axis.set_xlim(0.8, 120)
    axis.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel("Median absolute annual change, 2010-2024 (%)")
    axis.grid(axis="x", which="major", color="#D9D9D9", linewidth=0.55)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.invert_yaxis()
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        frameon=False,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.39, right=0.995, bottom=0.10, top=0.995)
    save_figure(fig, output_dir / "Figure_2_indicator_volatility")


def figure_ne(ne_table: pd.DataFrame, output_dir: Path) -> None:
    order = ne_table.sort_values("ten_year_population_ne", ascending=True)["breed_name"].tolist()
    y = np.arange(len(order))
    table = ne_table.set_index("breed_name").loc[order]
    fig, axis = plt.subplots(figsize=(6.69, 6.9))
    for position, breed in enumerate(order):
        row = table.loc[breed]
        axis.plot(
            [row["annual_parent_ne"], row["ten_year_population_ne"]],
            [position, position],
            color="#B8B8B8",
            lw=0.9,
            zorder=1,
        )
    axis.scatter(
        table["annual_parent_ne"],
        y,
        s=31,
        marker="s",
        color=COLOURS["annual_ne"],
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label=f"Annual parents (median {table['annual_parent_ne'].median():.0f})",
    )
    axis.scatter(
        table["ten_year_population_ne"],
        y,
        s=31,
        marker="o",
        color=COLOURS["ten_year_ne"],
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label=f"Ten-year living population (median {table['ten_year_population_ne'].median():.0f})",
    )
    axis.axvline(50, color=COLOURS["threshold"], linestyle="--", linewidth=1.0, label="Reference level 50")
    axis.set_yticks(y, order)
    axis.set_xscale("log")
    axis.set_xlim(5, 8000)
    axis.set_xlabel(r"Census-based $N_e$ screening value (log scale)")
    axis.grid(axis="x", which="major", color="#D9D9D9", linewidth=0.55)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.invert_yaxis()
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        frameon=False,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.39, right=0.995, bottom=0.10, top=0.995)
    save_figure(fig, output_dir / "Figure_3_effective_population_size")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Frozen primary CSV")
    parser.add_argument(
        "--later-source", type=Path,
        help="Frozen QA CSV; include this to reproduce the reported cross-release checks",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for results")
    args = parser.parse_args()
    try:
        raw = read_source(args.source, "primary")
        later = read_source(args.later_source, "later") if args.later_source else None
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_column_count = len(raw.columns)
    duplicate_keys = int(
        raw.duplicated(["species", "breed_name", "year", "population_variable"]).sum()
    )
    singular_horse = raw.loc[raw["species"].eq("Horse")].copy()

    native = raw.loc[raw["species"].eq("Horses") & raw["native"].eq("Y")].copy()
    native["breed_name"] = native["breed_name"].str.strip()
    native["population_variable"] = native["population_variable"].str.strip()
    native_duplicate_keys = int(
        native.duplicated(["breed_name", "year", "population_variable"]).sum()
    )
    if native_duplicate_keys:
        raise ValueError("Trimming native-equine labels produced duplicate record keys")

    wide = (
        native.pivot(index=["breed_name", "year"], columns="population_variable", values="values")
        .reset_index()
        .rename(columns=VARIABLE_MAP)
    )
    for column in VARIABLE_MAP.values():
        if column not in wide.columns:
            wide[column] = np.nan
    wide = wide.sort_values(["breed_name", "year"]).reset_index(drop=True)
    eligible_breeds = sorted(
        wide.groupby("breed_name")["ten_year_living_females"]
        .apply(lambda series: series.notna().any())
        .loc[lambda series: series]
        .index.tolist()
    )
    all_native_breeds = sorted(wide["breed_name"].unique().tolist())
    excluded_breeds = sorted(set(all_native_breeds).difference(eligible_breeds))

    if len(all_native_breeds) != 19 or len(eligible_breeds) != 17:
        raise ValueError("Native-equine coverage differs from the archived study dataset")

    # Check rounding of the published annual-parent indicator.
    wide["calculated_annual_parent_ne"] = effective_size(
        wide["annual_sires"], wide["annual_dams"]
    )
    ne_validation = wide.loc[
        wide["official_annual_parent_ne"].notna()
        & wide["calculated_annual_parent_ne"].notna()
    ].copy()
    ne_validation["absolute_difference"] = (
        ne_validation["official_annual_parent_ne"]
        - ne_validation["calculated_annual_parent_ne"]
    ).abs()

    # Coverage audit retains all 19 native breeds.
    coverage_rows: list[dict[str, object]] = []
    coverage_fields = [
        "female_registrations",
        "annual_dams",
        "annual_sires",
        "ten_year_living_females",
        "ten_year_living_males",
    ]
    for breed, group in wide.groupby("breed_name", sort=True):
        record: dict[str, object] = {"breed_name": breed}
        for field in coverage_fields:
            span, observed, internal_missing = year_range(group[field], group["year"])
            record[f"{field}_years"] = span
            record[f"{field}_n"] = observed
            record[f"{field}_internal_missing_years"] = internal_missing
        record["revised_method_eligible"] = "Yes" if breed in eligible_breeds else "No"
        limitations: list[str] = []
        if breed in excluded_breeds:
            limitations.append("No ten-year female or male series")
        if int(record["female_registrations_internal_missing_years"]) > 0:
            limitations.append("Gap in female registrations")
        if int(record["annual_dams_internal_missing_years"]) > 0:
            limitations.append("Gap in annual dams")
        if int(record["annual_sires_internal_missing_years"]) > 0:
            limitations.append("Gap in annual sires")
        record["data_note"] = "; ".join(limitations) if limitations else "No internal gaps in the reported span"
        coverage_rows.append(record)
    coverage = pd.DataFrame(coverage_rows)

    # The female comparison uses 2024; both sexes are compared in 2023 below.
    current = wide.loc[
        wide["year"].eq(2024) & wide["breed_name"].isin(eligible_breeds)
    ].copy()
    current["female_minus_annual_dams"] = (
        current["ten_year_living_females"] - current["annual_dams"]
    )
    current["female_to_dams_ratio"] = (
        positive_denominator_ratio(current["ten_year_living_females"], current["annual_dams"])
    )
    current["female_minus_female_registrations"] = (
        current["ten_year_living_females"] - current["female_registrations"]
    )
    current["female_to_registration_ratio"] = (
        positive_denominator_ratio(current["ten_year_living_females"], current["female_registrations"])
    )
    current["numerical_bar_screen_le_3000"] = np.where(
        current["ten_year_living_females"] <= 3000, "Yes", "No"
    )
    current["numerical_nbs_screen_le_6000"] = np.where(
        current["ten_year_living_females"] <= 6000, "Yes", "No"
    )

    # Historical stability over the declared common analysis period.
    common = wide.loc[
        wide["breed_name"].isin(eligible_breeds) & wide["year"].between(2010, 2024)
    ].copy()
    volatility_rows: list[dict[str, object]] = []
    for breed, group in common.groupby("breed_name", sort=True):
        group = group.sort_values("year").set_index("year")
        record = {"breed_name": breed}
        for field in [
            "ten_year_living_females",
            "annual_dams",
            "female_registrations",
        ]:
            series = group[field]
            valid = absolute_annual_changes(series)
            record[f"{field}_median_abs_change_pct"] = float(valid.median())
            record[f"{field}_mean_abs_change_pct"] = float(valid.mean())
            record[f"{field}_n_adjacent_changes"] = int(valid.count())
        volatility_rows.append(record)
    volatility = pd.DataFrame(volatility_rows)
    for _, row in volatility.iterrows():
        for field in ("ten_year_living_females", "annual_dams", "female_registrations"):
            expected = 12 if row["breed_name"] == "Dartmoor Pony" and field != "ten_year_living_females" else 14
            if row[f"{field}_n_adjacent_changes"] != expected:
                raise ValueError(f"Unexpected annual-change coverage: {row['breed_name']}, {field}")
    volatility_tests = [
        wilcoxon_record(volatility, "annual_dams_median_abs_change_pct"),
        wilcoxon_record(volatility, "female_registrations_median_abs_change_pct"),
    ]

    # Long-term endpoint trajectories, plus a recent 2021-2024 comparison.
    trends = (
        common.loc[common["year"].isin([2010, 2021, 2024]), ["breed_name", "year", "ten_year_living_females"]]
        .pivot(index="breed_name", columns="year", values="ten_year_living_females")
        .reset_index()
        .rename(columns={2010: "female_2010", 2021: "female_2021", 2024: "female_2024"})
    )
    trends["change_2010_2024"] = trends["female_2024"] - trends["female_2010"]
    trends["pct_change_2010_2024"] = 100.0 * trends["change_2010_2024"] / trends["female_2010"]
    trends["change_2021_2024"] = trends["female_2024"] - trends["female_2021"]
    trends["pct_change_2021_2024"] = 100.0 * trends["change_2021_2024"] / trends["female_2021"]
    trends["recent_change_category"] = np.select(
        [trends["pct_change_2021_2024"] > 5, trends["pct_change_2021_2024"] < -5],
        ["Increase >5%", "Decrease >5%"],
        default="Within +/-5%",
    )
    total_by_year = (
        common.groupby("year", as_index=False)["ten_year_living_females"].sum(min_count=len(eligible_breeds))
    )
    total_by_year["annual_pct_change"] = (
        total_by_year["ten_year_living_females"].pct_change(fill_method=None) * 100.0
    )

    # Latest common sex-specific comparison: 2023.
    ne_table = wide.loc[
        wide["year"].eq(2023) & wide["breed_name"].isin(eligible_breeds)
    ].copy()
    sex_fields = ["annual_sires", "annual_dams", "ten_year_living_males", "ten_year_living_females"]
    if len(ne_table) != 17 or ne_table[sex_fields].isna().any().any():
        raise ValueError("The 2023 sex-specific comparison is incomplete")
    ne_table["annual_parent_ne"] = effective_size(
        ne_table["annual_sires"], ne_table["annual_dams"]
    )
    ne_table["ten_year_population_ne"] = effective_size(
        ne_table["ten_year_living_males"], ne_table["ten_year_living_females"]
    )
    ne_table["absolute_ne_difference"] = (
        ne_table["ten_year_population_ne"] - ne_table["annual_parent_ne"]
    )
    ne_table["ne_fold_difference"] = (
        positive_denominator_ratio(ne_table["ten_year_population_ne"], ne_table["annual_parent_ne"])
    )
    ne_table["annual_sex_balance_efficiency"] = ne_table["annual_parent_ne"] / (
        ne_table["annual_sires"] + ne_table["annual_dams"]
    )
    ne_table["ten_year_sex_balance_efficiency"] = ne_table["ten_year_population_ne"] / (
        ne_table["ten_year_living_males"] + ne_table["ten_year_living_females"]
    )
    effective_half_males = 0.5 * ne_table["ten_year_living_males"]
    ne_table["ten_year_ne_if_effective_males_halved"] = effective_size(
        effective_half_males, ne_table["ten_year_living_females"]
    )
    ne_table["annual_parent_ne_le_50"] = np.where(ne_table["annual_parent_ne"] <= 50, "Yes", "No")
    ne_table["ten_year_population_ne_le_50"] = np.where(ne_table["ten_year_population_ne"] <= 50, "Yes", "No")

    # A cross-release check validates field mapping without importing later data.
    later_check: dict[str, object] = {"performed": False}
    if later is not None:
        old_female = raw.loc[
            raw["species"].isin(["Horse", "Horses"])
            & raw["population_variable"].eq("equine bfemales"),
            ["breed_name", "year", "values"],
        ].rename(columns={"values": "old_value"})
        later_female = later.loc[
            later["species"].isin(["Horse", "Horses"])
            & later["population_variable"].eq("fempop")
            & (later["year"] <= 2024),
            ["breed_name", "year", "values"],
        ].rename(columns={"values": "later_value"})
        matched_female = old_female.merge(
            later_female, on=["breed_name", "year"], how="inner", validate="one_to_one"
        )
        matched_female = matched_female.loc[
            matched_female["old_value"].notna() & matched_female["later_value"].notna()
        ].copy()
        annual_fields = ["females", "males", "dams", "sires", "effpop"]
        old_annual = raw.loc[
            raw["species"].eq("Horses")
            & raw["native"].eq("Y")
            & raw["population_variable"].isin(annual_fields),
            ["breed_name", "year", "population_variable", "values"],
        ].rename(columns={"values": "old_value"})
        later_annual = later.loc[
            later["species"].eq("Horses")
            & later["native"].eq("Y")
            & later["population_variable"].isin(annual_fields)
            & (later["year"] <= 2024),
            ["breed_name", "year", "population_variable", "values"],
        ].rename(columns={"values": "later_value"})
        matched_annual = old_annual.merge(
            later_annual, on=["breed_name", "year", "population_variable"], how="inner", validate="one_to_one"
        )
        matched_annual = matched_annual.loc[
            matched_annual["old_value"].notna() & matched_annual["later_value"].notna()
        ].copy()
        later_check = {
            "performed": True,
            "later_source_file": args.later_source.name,
            "later_source_sha256": sha256(args.later_source),
            "matched_nonmissing_female_values": int(len(matched_female)),
            "exact_female_matches": int(
                (matched_female["old_value"] == matched_female["later_value"]).sum()
            ),
            "matched_nonmissing_annual_values": int(len(matched_annual)),
            "exact_annual_matches": int(
                (matched_annual["old_value"] == matched_annual["later_value"]).sum()
            ),
        }

        if later_check["matched_nonmissing_female_values"] != 622 or later_check["exact_female_matches"] != 622:
            raise ValueError("The cross-release female comparison did not reproduce")
        if later_check["matched_nonmissing_annual_values"] != 2194 or later_check["exact_annual_matches"] != 2194:
            raise ValueError("The cross-release annual comparison did not reproduce")

    if len(ne_validation) != 438 or not ne_validation["absolute_difference"].le(0.5).all():
        raise ValueError("Published annual-parent values failed the rounding check")

    summary = {
        "source_file": args.source.name,
        "source_sha256": sha256(args.source),
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw_column_count),
        "raw_year_min": int(raw["year"].min()),
        "raw_year_max": int(raw["year"].max()),
        "raw_nonmissing_values": int(raw["values"].notna().sum()),
        "raw_species_labels": sorted(raw["species"].unique().tolist()),
        "raw_population_variables": sorted(raw["population_variable"].unique().tolist()),
        "duplicate_keys": duplicate_keys,
        "native_equine_duplicate_keys": native_duplicate_keys,
        "singular_horse_rows": int(len(singular_horse)),
        "singular_horse_nonmissing_values": int(singular_horse["values"].notna().sum()),
        "singular_horse_breeds": sorted(singular_horse["breed_name"].unique().tolist()),
        "native_equine_breeds": len(all_native_breeds),
        "revised_method_breeds": len(eligible_breeds),
        "revised_method_breed_names": eligible_breeds,
        "excluded_breed_names": excluded_breeds,
        "ne_validation_rows": int(len(ne_validation)),
        "ne_validation_rows_within_half_unit": int((ne_validation["absolute_difference"] <= 0.5).sum()),
        "ne_validation_max_absolute_difference": float(ne_validation["absolute_difference"].max()),
        "current_year": 2024,
        "current_n": int(current["ten_year_living_females"].notna().sum()),
        "current_total_females": float(current["ten_year_living_females"].sum()),
        "current_median_females": float(current["ten_year_living_females"].median()),
        "current_min_females": float(current["ten_year_living_females"].min()),
        "current_max_females": float(current["ten_year_living_females"].max()),
        "current_median_female_to_dams_ratio": float(current["female_to_dams_ratio"].median()),
        "current_median_female_to_registration_ratio": float(current["female_to_registration_ratio"].median()),
        "current_at_or_below_bar_numeric_threshold": int((current["ten_year_living_females"] <= 3000).sum()),
        "current_at_or_below_nbs_numeric_threshold": int((current["ten_year_living_females"] <= 6000).sum()),
        "volatility_period": "2010-2024",
        "volatility_median_ten_year_females": float(volatility["ten_year_living_females_median_abs_change_pct"].median()),
        "volatility_median_annual_dams": float(volatility["annual_dams_median_abs_change_pct"].median()),
        "volatility_median_female_registrations": float(volatility["female_registrations_median_abs_change_pct"].median()),
        "volatility_tests": volatility_tests,
        "trend_total_2010": float(trends["female_2010"].sum()),
        "trend_total_2024": float(trends["female_2024"].sum()),
        "trend_total_pct_change_2010_2024": float(
            100.0 * (trends["female_2024"].sum() - trends["female_2010"].sum()) / trends["female_2010"].sum()
        ),
        "trend_median_breed_pct_change_2010_2024": float(trends["pct_change_2010_2024"].median()),
        "trend_breeds_declining_more_than_5pct_2010_2024": int((trends["pct_change_2010_2024"] < -5).sum()),
        "recent_breeds_increase_gt5pct_2021_2024": int((trends["pct_change_2021_2024"] > 5).sum()),
        "recent_breeds_within_5pct_2021_2024": int(trends["pct_change_2021_2024"].between(-5, 5).sum()),
        "recent_breeds_decrease_gt5pct_2021_2024": int((trends["pct_change_2021_2024"] < -5).sum()),
        "ne_comparison_year": 2023,
        "ne_n": int(ne_table["ten_year_population_ne"].notna().sum()),
        "annual_parent_ne_median": float(ne_table["annual_parent_ne"].median()),
        "ten_year_population_ne_median": float(ne_table["ten_year_population_ne"].median()),
        "ne_median_fold_difference": float(ne_table["ne_fold_difference"].median()),
        "annual_parent_ne_le_50_n": int((ne_table["annual_parent_ne"] <= 50).sum()),
        "annual_parent_ne_le_50_breeds": ne_table.loc[
            ne_table["annual_parent_ne"] <= 50, "breed_name"
        ].sort_values().tolist(),
        "ten_year_population_ne_le_50_n": int((ne_table["ten_year_population_ne"] <= 50).sum()),
        "ten_year_population_ne_le_50_breeds": ne_table.loc[
            ne_table["ten_year_population_ne"] <= 50, "breed_name"
        ].sort_values().tolist(),
        "breeds_moving_above_50": ne_table.loc[
            (ne_table["annual_parent_ne"] <= 50) & (ne_table["ten_year_population_ne"] > 50),
            "breed_name",
        ].sort_values().tolist(),
        "later_release_crosscheck": later_check,
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": mpl.__version__,
        },
    }

    # CSV files are the machine-readable analytical outputs.
    wide.to_csv(args.output_dir / "native_equine_breed_year.csv", index=False)
    coverage.to_csv(args.output_dir / "data_coverage.csv", index=False)
    current.to_csv(args.output_dir / "current_results_2024.csv", index=False)
    volatility.to_csv(args.output_dir / "volatility_2010_2024.csv", index=False)
    pd.DataFrame(volatility_tests).to_csv(args.output_dir / "volatility_tests.csv", index=False)
    trends.to_csv(args.output_dir / "long_term_trends.csv", index=False)
    total_by_year.to_csv(args.output_dir / "combined_trajectory.csv", index=False)
    ne_table.to_csv(args.output_dir / "ne_comparison_2023.csv", index=False)
    ne_validation.to_csv(args.output_dir / "annual_ne_arithmetic_validation.csv", index=False)
    (args.output_dir / "results_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    configure_matplotlib()
    figure_trajectories(common, args.output_dir)
    figure_volatility(volatility, args.output_dir)
    figure_ne(ne_table, args.output_dir)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
