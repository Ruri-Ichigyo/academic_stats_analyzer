"""Self-contained HTML visual report.

The report embeds matplotlib PNGs as base64 so it can be opened offline and
shared without a plotting backend.  It remains descriptive: no detector score
or authorship probability is produced.
"""

from __future__ import annotations

import base64
import html
import io
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .compare import (
    build_feature_shortlist,
    data_quality,
    length_sensitivity,
    redundancy_analysis,
    section_comparison,
)
from .data import available_feature_columns, load_features


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _boxplot(axis, groups, labels) -> None:
    """matplotlib renamed ``labels`` to ``tick_labels`` in recent versions."""

    try:
        axis.boxplot(groups, tick_labels=labels, showfliers=False)
    except TypeError:
        axis.boxplot(groups, labels=labels, showfliers=False)


def _figure_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt = _pyplot()
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return "—"
        if numeric != 0 and (abs(numeric) >= 1e5 or abs(numeric) < 1e-3):
            return f"{numeric:.3e}"
        return f"{numeric:.4g}"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    text = str(value)
    return text[:100] + "…" if len(text) > 100 else text


def _html_table(
    frame: pd.DataFrame | None,
    columns: Iterable[str] | None = None,
    max_rows: int = 15,
    empty_message: str = "No eligible data.",
) -> str:
    if frame is None or frame.empty:
        return f'<p class="muted">{html.escape(empty_message)}</p>'
    selected = list(columns) if columns is not None else list(frame.columns)
    selected = [column for column in selected if column in frame.columns]
    if not selected:
        return f'<p class="muted">{html.escape(empty_message)}</p>'
    header = "".join(f"<th>{html.escape(str(column))}</th>" for column in selected)
    rows: list[str] = []
    for _, row in frame.head(max_rows).iterrows():
        cells = "".join(
            f"<td>{html.escape(_fmt(row[column]))}</td>" for column in selected
        )
        rows.append(f"<tr>{cells}</tr>")
    more = (
        f'<p class="muted">… {len(frame) - max_rows} more row(s) in the CSV output.</p>'
        if len(frame) > max_rows
        else ""
    )
    return (
        f'<table><thead><tr>{header}</tr></thead><tbody>'
        + "".join(rows)
        + f"</tbody></table>{more}"
    )


def _section_heatmap(df: pd.DataFrame, features: list[str]):
    if "section" not in df.columns:
        return None
    medians = df.groupby("section")[features].median()
    if len(medians) < 2:
        return None
    medians = medians.dropna(axis=1, how="any")
    if medians.shape[1] < 2:
        return None
    spread = (medians.max() - medians.min()) / (medians.abs().mean() + 1e-12)
    top = spread.sort_values(ascending=False).head(15).index
    if not len(top):
        return None
    matrix = medians[top].T.astype(float)
    row_means = matrix.mean(axis=1)
    row_sds = matrix.std(axis=1).replace(0, 1.0)
    z = matrix.sub(row_means, axis=0).div(row_sds, axis=0)

    plt = _pyplot()
    fig, axis = plt.subplots(
        figsize=(max(7, 0.55 * len(medians) + 3), max(4, 0.32 * len(top) + 2))
    )
    image = axis.imshow(z.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-2.2, vmax=2.2)
    axis.set_xticks(range(len(medians)))
    axis.set_xticklabels(medians.index, rotation=35, ha="right", fontsize=9)
    axis.set_yticks(range(len(top)))
    axis.set_yticklabels(top, fontsize=7)
    axis.set_title("Section medians (row-standardised)", fontsize=11)
    fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    fig.tight_layout()
    return _figure_base64(fig)


def _feature_boxplots(df: pd.DataFrame, features: list[str], max_features: int = 6):
    if "section" not in df.columns:
        return None
    medians = df.groupby("section")[features].median()
    if len(medians) < 2:
        return None
    medians = medians.dropna(axis=1, how="any")
    if medians.empty:
        return None
    spread = (medians.max() - medians.min()) / (medians.abs().mean() + 1e-12)
    chosen = list(spread.sort_values(ascending=False).head(max_features).index)
    if not chosen:
        return None
    sections = list(medians.index)
    plt = _pyplot()
    rows = math.ceil(len(chosen) / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.8 * rows), squeeze=False)
    for index, feature in enumerate(chosen):
        axis = axes[index // 2][index % 2]
        groups = [
            pd.to_numeric(df.loc[df["section"] == section, feature], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
            for section in sections
        ]
        _boxplot(axis, groups, sections)
        axis.set_title(feature, fontsize=9)
        axis.tick_params(axis="x", labelrotation=25, labelsize=7)
        axis.grid(axis="y", alpha=0.2)
    for index in range(len(chosen), rows * 2):
        axes[index // 2][index % 2].axis("off")
    fig.suptitle("Feature distributions by section", fontsize=11)
    fig.tight_layout()
    return _figure_base64(fig)


def _length_scatter(df: pd.DataFrame, length_table: pd.DataFrame):
    if length_table.empty or "word_count" not in df.columns:
        return None
    top = length_table.dropna(subset=["spearman_rho"]).head(6)
    if top.empty:
        return None
    plt = _pyplot()
    rows = math.ceil(len(top) / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.8 * rows), squeeze=False)
    sections = sorted(df["section"].astype(str).unique()) if "section" in df else ["all"]
    palette = plt.get_cmap("tab10")
    colors = {section: palette(i % 10) for i, section in enumerate(sections)}
    for index, row in enumerate(top.itertuples()):
        axis = axes[index // 2][index % 2]
        section_values = (
            df["section"].astype(str) if "section" in df else pd.Series(["all"] * len(df))
        )
        for section in sections:
            subset = df.loc[section_values == section]
            axis.scatter(
                pd.to_numeric(subset["word_count"], errors="coerce"),
                pd.to_numeric(subset[row.feature], errors="coerce"),
                s=18,
                alpha=0.75,
                color=colors[section],
                label=section,
            )
        axis.set_title(
            f"{row.feature} (rho={row.spearman_rho:+.2f})", fontsize=9
        )
        axis.set_xlabel("word_count", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.2)
    for index in range(len(top), rows * 2):
        axes[index // 2][index % 2].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), fontsize=7)
    fig.suptitle("Length sensitivity (E4)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return _figure_base64(fig)


def _length_bars(length_table: pd.DataFrame):
    if length_table.empty:
        return None
    top = length_table.dropna(subset=["spearman_rho"]).head(20).iloc[::-1]
    if top.empty:
        return None
    plt = _pyplot()
    colors = [
        "#b94a48" if label == "high" else "#d99a5b" if label == "moderate" else "#6b8e6b"
        for label in top.get("length_sensitivity", ["unknown"] * len(top))
    ]
    fig, axis = plt.subplots(figsize=(8.5, max(3.0, 0.32 * len(top))))
    axis.barh(top["feature"], top["spearman_rho"], color=colors)
    axis.axvline(0, color="#333", linewidth=0.8)
    for threshold in (-0.5, 0.5):
        axis.axvline(threshold, color="#777", linewidth=0.6, linestyle="--")
    axis.set_xlim(-1.05, 1.05)
    axis.set_xlabel("Spearman rho with word_count")
    axis.set_title("Feature-length association", fontsize=11)
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _figure_base64(fig)


def _correlation_heatmap(df: pd.DataFrame, features: list[str]):
    numeric = df[features].apply(pd.to_numeric, errors="coerce")
    correlation = numeric.corr(method="spearman", min_periods=5)
    if correlation.empty:
        return None
    matrix = correlation.to_numpy(dtype=float)
    if matrix.size == 0:
        return None
    plt = _pyplot()
    size = max(6.0, min(13.0, 0.18 * len(correlation) + 3))
    fig, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(
        np.ma.masked_invalid(matrix),
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )
    labels = list(correlation.columns)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=90, fontsize=5)
    axis.set_yticklabels(labels, fontsize=5)
    axis.set_title("Feature redundancy (Spearman)", fontsize=11)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return _figure_base64(fig)


def _ppl_figure(ppl: pd.DataFrame):
    if ppl.empty or "ppl" not in ppl.columns:
        return None
    work = ppl.copy()
    work["ppl"] = pd.to_numeric(work["ppl"], errors="coerce")
    work = work[np.isfinite(work["ppl"]) & (work["ppl"] > 0)]
    if work.empty:
        return None
    plt = _pyplot()
    has_section = "section" in work.columns and work["section"].nunique() >= 2
    fig, axes = plt.subplots(1, 2 if has_section else 1, figsize=(11, 4), squeeze=False)
    axis = axes[0][0]
    if has_section:
        sections = sorted(work["section"].astype(str).unique())
        groups = [
            np.log10(
                work.loc[work["section"].astype(str) == section, "ppl"].to_numpy()
            )
            for section in sections
        ]
        _boxplot(axis, groups, sections)
        axis.set_ylabel("log10 PPL")
        axis.set_title("PPL by section", fontsize=10)
        axis.tick_params(axis="x", labelrotation=25, labelsize=7)
    else:
        axis.hist(np.log10(work["ppl"].to_numpy()), bins=20, color="#6b8e6b")
        axis.set_xlabel("log10 PPL")
        axis.set_title("PPL distribution", fontsize=10)
    axis.grid(axis="y", alpha=0.2)

    if has_section and "word_count" in work.columns:
        axis2 = axes[0][1]
        axis2.scatter(
            pd.to_numeric(work["word_count"], errors="coerce"),
            work["ppl"],
            s=18,
            alpha=0.75,
        )
        axis2.set_yscale("log")
        axis2.set_xlabel("word_count")
        axis2.set_ylabel("PPL (log scale)")
        axis2.set_title("PPL and sample length", fontsize=10)
        axis2.grid(alpha=0.2)
    fig.suptitle("Language-model probability (fixed causal LM)", fontsize=11)
    fig.tight_layout()
    return _figure_base64(fig)


def _missingness_plot(quality: pd.DataFrame):
    if quality.empty:
        return None
    grouped = quality.groupby("feature_group")["missing_pct"].mean().sort_values()
    if grouped.empty:
        return None
    plt = _pyplot()
    fig, axis = plt.subplots(figsize=(6, 3.2))
    axis.barh(grouped.index, grouped.values, color="#8a6d3b")
    axis.set_xlabel("mean missing fraction")
    axis.set_title("Feature coverage by group", fontsize=10)
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _figure_base64(fig)


def _load_optional_table(path: Path, filename: str) -> pd.DataFrame:
    target = path / filename if path.is_dir() else path
    if target.exists():
        return pd.read_csv(target)
    return pd.DataFrame()


def _ppl_path(ppl: str | Path | None) -> Path | None:
    if not ppl:
        return None
    path = Path(ppl)
    if path.is_dir():
        path = path / "ppl_samples.csv"
    return path if path.exists() else None


def build_visual_report(
    features_path: str | Path,
    output_path: str | Path,
    experiments_dir: str | Path | None = None,
    ppl_path: str | Path | None = None,
    title: str = "Academic Statistical Report",
) -> Path:
    """Build a self-contained HTML report from a feature table."""

    df = load_features(features_path)
    features = available_feature_columns(df)
    quality_summary, quality_features = data_quality(df, features)

    exp_dir = Path(experiments_dir) if experiments_dir else None
    section_tests = (
        _load_optional_table(exp_dir, "e3_section_tests.csv")
        if exp_dir
        else pd.DataFrame()
    )
    length_table = (
        _load_optional_table(exp_dir, "e4_length_sensitivity.csv")
        if exp_dir
        else pd.DataFrame()
    )
    clusters = (
        _load_optional_table(exp_dir, "e5_redundancy_clusters.csv")
        if exp_dir
        else pd.DataFrame()
    )
    shortlist = (
        _load_optional_table(exp_dir, "feature_shortlist.csv")
        if exp_dir
        else pd.DataFrame()
    )

    if section_tests.empty and "section" in df.columns:
        _, section_tests = section_comparison(df, min_n=2, n_boot=0)
    if length_table.empty:
        length_table = length_sensitivity(df, n_boot=0)
    if shortlist.empty and not length_table.empty:
        quality = quality_features
        _, _, inferred_clusters = redundancy_analysis(df, threshold=0.9, min_n=5)
        if clusters.empty:
            clusters = inferred_clusters
        shortlist, _ = build_feature_shortlist(quality, length_table, clusters)

    ppl_file = _ppl_path(ppl_path)
    ppl = pd.read_csv(ppl_file) if ppl_file else pd.DataFrame()

    figures: dict[str, str | None] = {
        "section_heatmap": _section_heatmap(df, features),
        "boxplots": _feature_boxplots(df, features),
        "length_bars": _length_bars(length_table),
        "length_scatter": _length_scatter(df, length_table),
        "correlation": _correlation_heatmap(df, features),
        "missingness": _missingness_plot(quality_features),
        "ppl": _ppl_figure(ppl),
    }

    def image(key: str, caption: str) -> str:
        encoded = figures.get(key)
        if not encoded:
            return ""
        return (
            f'<figure><img src="data:image/png;base64,{encoded}" alt="{html.escape(caption)}"/>'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )

    cards = [
        ("Samples", quality_summary.get("n_samples")),
        ("Documents", quality_summary.get("n_documents")),
        ("Authors", quality_summary.get("n_authors")),
        ("Sections", quality_summary.get("n_sections")),
        ("Words", quality_summary.get("total_words")),
        ("Features", quality_summary.get("n_features_present")),
    ]
    card_html = "".join(
        f'<div class="card"><div class="card-label">{html.escape(label)}</div>'
        f'<div class="card-value">{html.escape(_fmt(value))}</div></div>'
        for label, value in cards
    )

    parser_warning = (
        '<p class="warning">POS/dependency features are missing. Install '
        "<code>en_core_web_sm</code> for the full syntax set.</p>"
        if quality_summary.get("parser_features_missing")
        else ""
    )
    ppl_note = ""
    if not ppl.empty:
        ppl_note = (
            '<p class="note">PPL is produced by one fixed causal language model. '
            "Values are not comparable across models, tokenisers, windows, or "
            "strides, and are not an AI-origin probability.</p>"
        )
        ppl_sections = (
            ppl.groupby("section", as_index=False)["ppl"]
            .median()
            .rename(columns={"ppl": "median_ppl"})
            if "section" in ppl.columns
            else pd.DataFrame()
        )
    else:
        ppl_sections = pd.DataFrame()

    ppl_metadata = {}
    if ppl_file:
        metadata_file = ppl_file.parent / "ppl_metadata.json"
        if metadata_file.exists():
            import json

            ppl_metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    document_tests = (
        _load_optional_table(exp_dir, "e2_document_variance.csv")
        if exp_dir
        else pd.DataFrame()
    )

    css = """
    :root { color-scheme: light; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #f4f6f8; color: #1f2933;
           font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
    .wrap { max-width: 1220px; margin: 0 auto; padding: 32px 22px 60px; }
    header { padding: 8px 0 18px; border-bottom: 3px solid #1f2933; margin-bottom: 22px; }
    h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }
    h2 { margin: 30px 0 10px; font-size: 20px; }
    h3 { margin: 20px 0 8px; font-size: 15px; }
    p { line-height: 1.55; }
    .sub { color: #52606d; font-size: 14px; }
    .banner { background: #fff8e1; border: 1px solid #f0d58c; padding: 10px 14px;
              border-radius: 10px; margin: 14px 0; font-size: 13px; }
    .warning { background: #fdecea; border: 1px solid #f3b7b1; padding: 10px 14px;
               border-radius: 10px; font-size: 13px; }
    .note { color: #52606d; font-size: 13px; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
             gap: 12px; margin: 18px 0; }
    .card { background: #fff; border: 1px solid #d9e2ec; border-radius: 12px; padding: 14px; }
    .card-label { color: #627d98; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }
    .card-value { font-size: 22px; font-weight: 650; margin-top: 4px; }
    .panel { background: #fff; border: 1px solid #d9e2ec; border-radius: 14px;
             padding: 18px; margin: 14px 0; overflow: auto; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 16px; }
    figure { margin: 10px 0; }
    img { max-width: 100%; height: auto; display: block; }
    figcaption { color: #627d98; font-size: 12px; margin-top: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; margin: 8px 0; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #e4e7eb; vertical-align: top; }
    th { color: #334e68; background: #f0f4f8; position: sticky; top: 0; }
    .muted { color: #7b8794; font-size: 12px; }
    footer { margin-top: 34px; color: #7b8794; font-size: 12px; }
    code { background: #eef2f6; padding: 1px 5px; border-radius: 4px; }
    """

    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title><style>{css}</style></head>
<body><div class="wrap">
<header>
  <h1>{html.escape(title)}</h1>
  <div class="sub">Descriptive statistical linguistics · Academic Statistical Analyzer v0.6</div>
</header>
<div class="banner"><strong>Descriptive only.</strong> This report does not
classify text as AI- or human-written and does not produce an AI-origin probability.</div>
{parser_warning}
<div class="cards">{card_html}</div>

<h2>1. Dataset overview</h2>
<div class="panel">
<p class="muted">Mean cell missingness: {html.escape(_fmt(quality_summary.get('missing_cells_pct')))}.
Parser features missing: {html.escape(_fmt(quality_summary.get('parser_features_missing')))}.</p>
{_html_table(quality_features.sort_values('missing_pct', ascending=False),
             ['feature', 'feature_group', 'n_present', 'missing_pct'], max_rows=12)}
</div>

<h2>2. Feature distributions by section</h2>
<div class="panel">
{image('section_heatmap', 'Section medians after row standardisation')}
{image('boxplots', 'Within-section feature distributions')}
</div>

<h2>3. Length sensitivity (E4)</h2>
<div class="panel">
<p class="muted">Features with |rho| ≥ 0.5 require length matching or
stratification before cross-document comparison.</p>
{image('length_bars', 'Feature-length association')}
{_html_table(length_table, ['feature', 'feature_group', 'spearman_rho', 'ci_low', 'ci_high', 'q_value', 'length_sensitivity'], max_rows=15)}
</div>
<div class="panel">{image('length_scatter', 'Length-sensitivity scatters')}</div>

<h2>4. Redundancy and coverage</h2>
<div class="grid2">
<div class="panel">{image('correlation', 'Spearman feature correlation')}</div>
<div class="panel">{image('missingness', 'Missingness by feature group')}</div>
</div>
<div class="panel">
{_html_table(clusters, ['cluster_id', 'size', 'representative', 'members', 'mean_abs_rho_to_members'], max_rows=10)}
</div>

<h2>5. Between-document variation (E2)</h2>
<div class="panel">
<p class="muted">ICC(1) is the share of variance attributable to document identity,
with sections nested inside documents.</p>
{_html_table(document_tests, ['feature', 'feature_group', 'n_documents', 'icc', 'icc_ci_low', 'icc_ci_high', 'between_document_heterogeneity'], max_rows=15)}
</div>

<h2>6. Section differences (E3)</h2>
<div class="panel">
{_html_table(section_tests, ['feature', 'feature_group', 'n_total', 'epsilon_squared', 'q_value', 'effect_size'], max_rows=15)}
<p class="muted">Section-level samples from one document are not independent;
treat q-values as exploratory.</p>
</div>

<h2>7. Language-model probability (PPL)</h2>
<div class="panel">
{ppl_note}
{image('ppl', 'Perplexity by section and length') if not ppl.empty else '<p class="muted">No PPL table supplied. Run <code>academic-stats ppl</code> and pass <code>--ppl</code>.</p>'}
{f'<p class="muted">PPL–length Spearman rho: {_fmt(ppl_metadata.get("length_relationship", {}).get("spearman_rho_ppl_vs_tokens"))} (n={_fmt(ppl_metadata.get("length_relationship", {}).get("n"))}).</p>' if ppl_metadata.get('length_relationship') else ''}
{_html_table(ppl_sections, ['section', 'median_ppl'], max_rows=12)}
{_html_table(pd.DataFrame([ppl_metadata.get('scorer', {})]) if ppl_metadata else pd.DataFrame(), ['model', 'revision', 'device', 'window', 'stride', 'n_parameters'], max_rows=1)}
</div>

<h2>8. Descriptive feature shortlist</h2>
<div class="panel">
<p class="muted">Heuristic subset: no major missingness, no high mechanical
length dependence, and not redundant with a cluster representative. Not a
validated scale.</p>
{_html_table(shortlist, ['feature', 'feature_group', 'missing_pct', 'length_rho'], max_rows=25)}
</div>

<h2>9. Interpretation guardrails</h2>
<div class="panel">
<ol class="muted">
<li>All statistics are descriptive; none is an authorship or AI-origin probability.</li>
<li>Sections from the same document are not independent observations.</li>
<li>PPL is model-relative and not comparable across models or tokenisers.</li>
<li>Length-sensitive features require matched or stratified comparisons.</li>
<li>Small author samples should be reported with uncertainty, not as stable traits.</li>
</ol>
</div>
<footer>Generated by academic-stats v0.6 · {html.escape(str(Path(features_path).name))}</footer>
</div></body></html>"""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_text, encoding="utf-8")
    return output
