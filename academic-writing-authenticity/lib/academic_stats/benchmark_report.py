"""Markdown report for Phase 3 benchmark experiments."""

from __future__ import annotations

import base64
import html
import io
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .report import md_table


def write_benchmark_report(
    path: str | Path,
    metadata: Mapping[str, Any],
    descriptives: pd.DataFrame,
    separability: pd.DataFrame,
    model_metrics: pd.DataFrame,
    length_bands: pd.DataFrame,
    domain_transfer: pd.DataFrame,
    section_transfer: pd.DataFrame,
    language_transfer: pd.DataFrame,
    attacks: pd.DataFrame,
    ablations: pd.DataFrame,
) -> Path:
    path = Path(path)
    counts = metadata.get("counts", {})
    warnings = metadata.get("warnings", [])
    lines = [
        "# Benchmark & Experimental Results",
        "",
        f"Generated: `{metadata.get('created_utc', 'NA')}`  ",
        f"Package: `{metadata.get('package_version', 'NA')}`  ",
        f"Seed: `{metadata.get('parameters', {}).get('seed', 'NA')}`",
        "",
        f"- Samples: **{counts.get('n_samples', 'NA')}**; documents: "
        f"**{counts.get('n_documents', 'NA')}**; features: "
        f"**{counts.get('n_features', 'NA')}**.",
        f"- Human / AI: **{counts.get('n_human', 'NA')} / {counts.get('n_ai', 'NA')}**.",
        f"- Domains / sections / languages: **{counts.get('n_domains', 'NA')} / "
        f"{counts.get('n_sections', 'NA')} / {counts.get('n_languages', 'NA')}**.",
        "",
        "> This is a descriptive benchmark of statistical features. It does not "
        "certify a detector, an authorship decision, or an AI-origin probability.",
        "",
    ]
    if warnings:
        lines += ["**Warnings**", ""]
        lines += [f"- {warning}" for warning in warnings]
        lines.append("")

    lines += [
        "## 1. Dataset overview",
        "",
        md_table(descriptives, max_rows=40),
        "",
        "## 2. Experiment 1 — Univariate separability",
        "",
        "AUC is oriented so higher values mean the feature is higher in AI text. "
        "Cliff's delta = 2·AUC−1. q-values are BH-adjusted within this table.",
        "",
        md_table(
            separability,
            columns=[
                "feature", "feature_group", "n_human", "n_ai", "median_human",
                "median_ai", "auc", "auc_ci_low", "auc_ci_high", "q_value",
                "direction",
            ],
            max_rows=25,
        ),
        "",
        "## 3. Experiment 2 — Grouped cross-validation",
        "",
        "Documents are held out as groups; a paper never appears in both train and test.",
        "",
        md_table(
            model_metrics,
            columns=[
                "model", "n", "n_human", "n_ai", "auc", "auc_ci_low",
                "auc_ci_high", "balanced_accuracy", "f1_ai", "brier",
            ],
            max_rows=10,
        ),
        "",
        "## 4. Experiment 3 — Length-controlled bands",
        "",
        md_table(
            length_bands,
            columns=[
                "length_band", "model", "n", "n_human", "n_ai", "auc",
                "balanced_accuracy",
            ],
            max_rows=20,
        ),
        "",
        "## 5. Experiment 4 — Domain and section transfer",
        "",
        "Train on the remaining domains/sections and test on the held-out group.",
        "",
        "### Domain held out",
        "",
        md_table(
            domain_transfer,
            columns=["held_out", "n", "n_human", "n_ai", "auc", "balanced_accuracy"],
            max_rows=20,
        ),
        "",
        "### Section held out",
        "",
        md_table(
            section_transfer,
            columns=["held_out", "n", "n_human", "n_ai", "auc", "balanced_accuracy"],
            max_rows=20,
        ),
        "",
        "### Language held out",
        "",
        md_table(
            language_transfer,
            columns=["held_out", "n", "n_human", "n_ai", "auc", "balanced_accuracy"],
            max_rows=20,
        ),
        "",
        "## 6. Experiment 5 — Attack / perturbation slices",
        "",
        "Attack slices may contain only AI texts. Detection rate and the score "
        "shift relative to clean AI are reported; AUC is shown only when both "
        "classes are present.",
        "",
        md_table(
            attacks,
            columns=[
                "attack", "model", "n_ai", "detection_rate_ai", "mean_score_ai",
                "mean_score_clean_ai", "score_shift_vs_clean_ai", "auc",
            ],
            max_rows=20,
        ),
        "",
        "## 7. Ablation analysis",
        "",
        "Feature subsets are evaluated with the same grouped folds. `all` is the "
        "full core set; `style_only` excludes mechanical length features.",
        "",
        md_table(
            ablations.sort_values(["model", "auc"], ascending=[True, False])
            if not ablations.empty
            else ablations,
            columns=[
                "feature_set", "n_features", "model", "n", "auc",
                "balanced_accuracy", "f1_ai",
            ],
            max_rows=30,
        ),
        "",
        "## 8. Interpretation guardrails",
        "",
        "1. AUC and accuracy are benchmark-specific; they are not universal detector quality.",
        "2. Grouped folds protect against paper-level leakage but not against dataset-level shift.",
        "3. Length, domain, section, model, and attack slices must be reported together.",
        "4. Synthetic fixtures validate the pipeline only; they are not empirical evidence.",
        "5. A feature's univariate AUC does not establish that it is style rather than topic or length.",
        "",
        "## 9. Output files",
        "",
    ]
    for name, filename in metadata.get("outputs", {}).items():
        lines.append(f"- `{filename}` — {name.replace('_', ' ')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fig_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _html_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return f"{numeric:.4g}" if math.isfinite(numeric) else "—"
    return html.escape(str(value))


def _html_table(frame: pd.DataFrame, columns: list[str], max_rows: int = 15) -> str:
    if frame is None or frame.empty:
        return '<p class="muted">No eligible data.</p>'
    selected = [column for column in columns if column in frame.columns]
    if not selected:
        return '<p class="muted">No eligible data.</p>'
    header = "".join(f"<th>{html.escape(column)}</th>" for column in selected)
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{_html_value(row[column])}</td>" for column in selected)
        + "</tr>"
        for _, row in frame.head(max_rows).iterrows()
    )
    more = (
        f'<p class="muted">… {len(frame) - max_rows} more row(s) in the CSV.</p>'
        if len(frame) > max_rows
        else ""
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>{more}"


def _bar_chart(labels, values, title: str, xlabel: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8.5, max(3.0, 0.3 * len(labels) + 1.5)))
    axis.barh(list(labels)[::-1], list(values)[::-1], color="#6b8e6b")
    axis.axvline(0.5, color="#b94a48", linewidth=0.8, linestyle="--")
    axis.set_xlabel(xlabel)
    axis.set_title(title, fontsize=11)
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return _fig_base64(fig)


def write_benchmark_html(
    path: str | Path,
    metadata: Mapping[str, Any],
    descriptives: pd.DataFrame,
    separability: pd.DataFrame,
    model_metrics: pd.DataFrame,
    length_bands: pd.DataFrame,
    domain_transfer: pd.DataFrame,
    section_transfer: pd.DataFrame,
    attacks: pd.DataFrame,
    ablations: pd.DataFrame,
) -> Path:
    path = Path(path)
    counts = metadata.get("counts", {})
    warnings = metadata.get("warnings", [])
    figures: dict[str, str] = {}
    if not separability.empty:
        top = separability.dropna(subset=["auc"]).head(15)
        if not top.empty:
            figures["separability"] = _bar_chart(
                top["feature"], top["auc"], "Univariate separability (AUC)", "AUC"
            )
    if not ablations.empty:
        plot = ablations.loc[ablations["model"] == "logistic"].copy()
        if plot.empty:
            plot = ablations.copy()
        plot = plot.sort_values("auc", ascending=False).head(15)
        figures["ablation"] = _bar_chart(
            plot["feature_set"], plot["auc"], "Ablation AUC (grouped CV)", "AUC"
        )
    cards = [
        ("Samples", counts.get("n_samples")),
        ("Documents", counts.get("n_documents")),
        ("Human", counts.get("n_human")),
        ("AI", counts.get("n_ai")),
        ("Features", counts.get("n_features")),
        ("Languages", counts.get("n_languages")),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{_html_value(value)}</div></div>'
        for label, value in cards
    )
    warning_html = (
        "<ul>" + "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings) + "</ul>"
        if warnings
        else ""
    )
    css = """
    body{margin:0;background:#f4f6f8;color:#1f2933;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
    .wrap{max-width:1180px;margin:0 auto;padding:32px 22px 60px}
    header{border-bottom:3px solid #1f2933;padding-bottom:16px;margin-bottom:20px}
    h1{margin:0 0 6px;font-size:26px} h2{margin:28px 0 10px;font-size:19px}
    .sub{color:#52606d;font-size:13px}
    .banner{background:#e8f4f8;border:1px solid #b8d8e3;padding:10px 14px;border-radius:10px;margin:14px 0;font-size:13px}
    .warning{background:#fff8e1;border:1px solid #f0d58c;padding:10px 14px;border-radius:10px;font-size:13px}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:18px 0}
    .card{background:#fff;border:1px solid #d9e2ec;border-radius:12px;padding:14px}
    .label{color:#627d98;font-size:11px;text-transform:uppercase;letter-spacing:.06em}
    .value{font-size:21px;font-weight:650;margin-top:4px}
    .panel{background:#fff;border:1px solid #d9e2ec;border-radius:14px;padding:18px;margin:14px 0;overflow:auto}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
    img{max-width:100%;height:auto;display:block}
    figure{margin:10px 0} figcaption{color:#627d98;font-size:12px;margin-top:5px}
    table{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0}
    th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #e4e7eb;vertical-align:top}
    th{background:#f0f4f8;color:#334e68}
    .muted{color:#7b8794;font-size:12px}
    """
    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Benchmark Results</title><style>{css}</style></head><body><div class="wrap">
<header><h1>Benchmark &amp; Experimental Results</h1>
<div class="sub">Grouped validation of statistical features · academic-stats v0.6</div></header>
<div class="banner"><strong>Research validation, not a detector product.</strong> AUC and accuracy describe feature signal on this benchmark; they are not an AI-origin probability.</div>
{warning_html}
<div class="cards">{cards_html}</div>
<h2>1. Univariate separability</h2><div class="panel">
{figures.get('separability') and f'<figure><img src="data:image/png;base64,{figures["separability"]}" alt="separability"/><figcaption>Top univariate feature AUC</figcaption></figure>' or ''}
{_html_table(separability, ['feature','feature_group','n_human','n_ai','auc','q_value','direction'], 20)}
</div>
<h2>2. Grouped model metrics</h2><div class="panel">
{_html_table(model_metrics, ['model','n','n_human','n_ai','auc','auc_ci_low','auc_ci_high','balanced_accuracy','f1_ai','brier'], 10)}
</div>
<h2>3. Length, domain, and language slices</h2><div class="panel">
<h3>Length bands</h3>{_html_table(length_bands, ['length_band','model','n','n_human','n_ai','auc','balanced_accuracy'], 20)}
<h3>Domain held out</h3>{_html_table(domain_transfer, ['held_out','n','n_human','n_ai','auc','balanced_accuracy'], 20)}
<h3>Section held out</h3>{_html_table(section_transfer, ['held_out','n','n_human','n_ai','auc','balanced_accuracy'], 20)}
</div>
<h2>4. Attack slices</h2><div class="panel">
{_html_table(attacks, ['attack','model','n_ai','detection_rate_ai','mean_score_ai','score_shift_vs_clean_ai','auc'], 20)}
</div>
<h2>5. Ablations</h2><div class="panel">
{figures.get('ablation') and f'<figure><img src="data:image/png;base64,{figures["ablation"]}" alt="ablation"/><figcaption>Feature-set ablation AUC</figcaption></figure>' or ''}
{_html_table(ablations.sort_values(['model','auc'], ascending=[True,False]) if not ablations.empty else ablations, ['feature_set','n_features','model','n','auc','balanced_accuracy','f1_ai'], 30)}
</div>
<h2>6. Guardrails</h2><div class="panel"><ol class="muted">
<li>Grouped folds reduce paper-level leakage; they do not remove dataset shift.</li>
<li>Report length, domain, section, language, and attack slices together.</li>
<li>Synthetic fixture results validate the pipeline only.</li>
<li>AUC is not a detector certification or an AI-origin probability.</li>
</ol></div>
<footer class="muted">Generated by academic-stats · {html.escape(str(metadata.get('created_utc','')))}</footer>
</div></body></html>"""
    path.write_text(html_text, encoding="utf-8")
    return path
