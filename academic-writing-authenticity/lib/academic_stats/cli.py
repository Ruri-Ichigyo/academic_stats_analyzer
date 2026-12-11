"""Command-line interface for the academic statistical analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .benchmark import prepare_benchmark, synth_benchmark
from .benchmark_eval import run_benchmark
from .compare import section_comparison
from .corpus import parse_corpus
from .data import (
    DataValidationError,
    load_features,
    load_manifest,
    read_text_file,
    resolve_text_path,
)
from .definitions import FEATURE_NAMES, feature_table
from .experiments import run_experiments
from .features import extract_features, load_nlp
from .ppl import PPLConfig, analyze_manifest
from .profile import build_profile, compute_deviations, lodo_stability
from .report import md_table, write_profile_report
from .review import (
    compare_documents,
    record_revision,
    review_paper,
    write_fact_diff_report,
)
from .stylometry import (
    build_stylometric_profile,
    compare_manifest,
    compare_text,
    internal_consistency,
    load_stylometric_profile,
    profile_summary_frame,
    save_stylometric_profile,
    write_stylometry_html,
    write_stylometry_report,
)
from .visual import build_visual_report


def _dump_json(value: Any, path: Path) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _fail(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


def _cmd_parse(args: argparse.Namespace) -> int:
    section_map = None
    if args.section_map:
        raw_map = json.loads(Path(args.section_map).read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            return _fail("--section-map must contain a JSON object.")
        section_map = {str(key): str(value) for key, value in raw_map.items()}

    manifest, summary = parse_corpus(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        author_id=args.author_id,
        source=args.source,
        domain=args.domain,
        license_name=args.license,
        min_words=args.min_words,
        keep_excluded=args.keep_excluded,
        strip_markdown=not args.no_strip_markdown,
        drop_tables=not args.keep_tables,
        section_map=section_map,
        preset=args.preset,
    )
    print(
        f"Parsed {summary['n_files']} file(s) into {summary['n_samples']} section "
        f"sample(s), {summary['total_words']} words."
    )
    print(f"Manifest: {summary['manifest']}")
    if summary["skipped"]:
        print(f"Skipped items: {len(summary['skipped'])} (see parse_summary.json)")
    return 0


def _extract_manifest_frame(
    manifest_path: Path, nlp, limit: int = 0
) -> tuple[pd.DataFrame, list[dict[str, str]], int]:
    """Extract features for a manifest and return frame, errors, requested rows."""

    manifest = load_manifest(manifest_path)
    if limit:
        manifest = manifest.head(limit)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for row in manifest.to_dict("records"):
        try:
            text = read_text_file(
                resolve_text_path(manifest_path, row["text_path"])
            )
            features = extract_features(text, nlp)
            rows.append({**row, **features})
        except Exception as exc:
            errors.append(
                {
                    "doc_id": str(row.get("doc_id", "")),
                    "text_path": str(row.get("text_path", "")),
                    "error": str(exc),
                }
            )
    if rows:
        frame = pd.DataFrame(rows)
    else:
        frame = pd.DataFrame(columns=list(manifest.columns) + list(FEATURE_NAMES))
    return frame, errors, len(manifest)


def _cmd_extract(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    nlp = load_nlp(args.spacy_model)
    if "parser" not in getattr(nlp, "pipe_names", []):
        print(
            "Warning: spaCy parser is unavailable; syntax features will be NaN.",
            file=sys.stderr,
        )
    frame, errors, requested = _extract_manifest_frame(
        manifest_path, nlp, limit=args.limit
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    if errors:
        error_path = output.with_name(output.stem + "_errors.csv")
        pd.DataFrame(errors).to_csv(error_path, index=False)
        print(f"Errors: {len(errors)} (see {error_path.name})", file=sys.stderr)

    print(f"Extracted {len(frame)}/{requested} samples.")
    print(f"Saved: {output}")
    return 0 if len(frame) else 1


def _cmd_profile(args: argparse.Namespace) -> int:
    features = load_features(args.features)
    mask = (
        features["author_id"].fillna("").astype(str).str.strip()
        == str(args.author_id).strip()
    )
    author = features.loc[mask].copy()
    if author.empty:
        return _fail(f"No rows for author_id={args.author_id!r}.")

    group_by = None if args.group_by == "none" else args.group_by
    summary, metadata = build_profile(
        features,
        args.author_id,
        group_by=group_by,
        min_group_n=args.min_group_n,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    deviations = compute_deviations(
        author,
        summary,
        group_by=group_by,
        min_group_n=args.min_group_n,
        leave_one_document_out=not args.full_profile_deviations,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "profile_summary.csv", index=False)
    deviations.to_csv(output_dir / "document_deviations.csv", index=False)

    stability = None
    z_consistency = None
    if args.stability and metadata["n_documents"] >= 2:
        stability, z_consistency = lodo_stability(
            features,
            args.author_id,
            group_by=group_by,
            min_values=3,
        )
        if not stability.empty:
            stability.to_csv(output_dir / "lodo_stability.csv", index=False)
        if not z_consistency.empty:
            z_consistency.to_csv(
                output_dir / "lodo_z_consistency.csv", index=False
            )

    metadata["deviation_mode"] = (
        "full-profile"
        if args.full_profile_deviations
        else "leave-one-document-out"
    )
    metadata["outputs"] = [
        "profile_summary.csv",
        "document_deviations.csv",
        "profile_metadata.json",
        "profile_report.md",
    ]
    if stability is not None and not stability.empty:
        metadata["outputs"].append("lodo_stability.csv")
    if z_consistency is not None and not z_consistency.empty:
        metadata["outputs"].append("lodo_z_consistency.csv")
    _dump_json(metadata, output_dir / "profile_metadata.json")
    write_profile_report(
        output_dir / "profile_report.md",
        metadata,
        summary,
        deviations,
        stability=stability,
        z_consistency=z_consistency,
    )
    print(
        f"Profile for {args.author_id}: {metadata['n_samples']} samples, "
        f"{metadata['n_documents']} documents."
    )
    print(f"Saved: {output_dir}")
    return 0


def _cmd_sections(args: argparse.Namespace) -> int:
    features = load_features(args.features)
    descriptives, tests = section_comparison(
        features,
        min_n=args.min_docs_per_section,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptives.to_csv(output_dir / "section_descriptives.csv", index=False)
    tests.to_csv(output_dir / "section_kruskal_tests.csv", index=False)

    lines = [
        "# Section Comparison",
        "",
        f"- Samples: **{len(features)}**; minimum per section: "
        f"**{args.min_docs_per_section}**.",
        "- Section-level samples from one document are not independent; "
        "q-values are exploratory.",
        "",
    ]
    if tests.empty:
        lines.append("_No eligible section comparison._")
    else:
        significant = int(tests["significant_fdr_0_05"].sum())
        lines += [
            f"- Features tested: **{len(tests)}**; FDR-significant: "
            f"**{significant}**.",
            "",
            md_table(
                tests,
                columns=[
                    "feature", "feature_group", "n_groups", "n_total",
                    "epsilon_squared", "q_value", "effect_size",
                ],
                max_rows=25,
            ),
        ]
    (output_dir / "section_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Saved section report to: {output_dir}")
    if not tests.empty:
        print(f"Features tested: {len(tests)}")
    return 0


def _cmd_experiments(args: argparse.Namespace) -> int:
    metadata = run_experiments(
        features_path=args.features,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        n_boot=args.bootstrap,
        seed=args.seed,
        min_section_n=args.min_section_n,
        min_document_n=args.min_document_n,
        redundancy_threshold=args.redundancy_threshold,
        redundancy_min_n=args.redundancy_min_n,
        e1_sample=args.e1_sample,
        skip_e1=args.skip_e1,
        spacy_model=args.spacy_model,
        make_plots=not args.no_plots,
        max_missing=args.max_missing,
        max_length_rho=args.max_length_rho,
    )
    print(f"Experiments complete: {Path(args.output_dir) / 'report.md'}")
    print(
        f"Rows: {metadata['counts']['n_rows']}; features: "
        f"{metadata['counts']['n_features']}; E3 tests: "
        f"{metadata['counts']['e3_tests']}; E4 tested: "
        f"{metadata['counts']['e4_tested_features']}; shortlist: "
        f"{metadata['counts']['shortlist_features']}."
    )
    for warning in metadata.get("warnings", []):
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


def _cmd_ppl(args: argparse.Namespace) -> int:
    config = PPLConfig(
        model=args.model,
        revision=args.revision,
        device=args.device,
        window=args.window,
        stride=args.stride,
        add_bos=args.add_bos,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    try:
        metadata = analyze_manifest(
            args.manifest, args.output_dir, config, limit=args.limit
        )
    except RuntimeError as exc:
        return _fail(str(exc))
    overall = metadata["overall"]
    print(
        f"PPL samples: {metadata['counts']['n_samples']}; "
        f"documents: {metadata['counts']['n_documents']}; "
        f"errors: {metadata['counts']['n_errors']}."
    )
    print(
        f"Overall PPL: {overall['ppl']:.4f}; "
        f"mean log-prob: {overall['mean_logprob']:.4f}; "
        f"bits/token: {overall['bits_per_token']:.4f}."
    )
    print(f"Saved: {Path(args.output_dir)}")
    return 0


def _cmd_visual(args: argparse.Namespace) -> int:
    output = build_visual_report(
        features_path=args.features,
        output_path=args.output,
        experiments_dir=args.experiments_dir,
        ppl_path=args.ppl,
        title=args.title,
    )
    print(f"Visual report saved: {output}")
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = output_dir / "corpus"
    features_path = output_dir / "features.csv"
    experiments_dir = output_dir / "experiments"

    section_map = None
    if args.section_map:
        raw_map = json.loads(Path(args.section_map).read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            return _fail("--section-map must contain a JSON object.")
        section_map = {str(key): str(value) for key, value in raw_map.items()}

    domain = args.domain or ("medicine" if args.preset == "medical" else "general")
    manifest, summary = parse_corpus(
        input_dir=args.input_dir,
        output_dir=corpus_dir,
        author_id=args.author_id,
        source=args.source,
        domain=domain,
        license_name=args.license,
        min_words=args.min_words,
        strip_markdown=not args.no_strip_markdown,
        drop_tables=not args.keep_tables,
        section_map=section_map,
        preset=args.preset,
    )
    manifest_path = corpus_dir / "manifest.csv"
    print(
        f"Parsed {summary['n_samples']} section sample(s) from "
        f"{summary['n_files']} file(s)."
    )

    nlp = load_nlp(args.spacy_model)
    if "parser" not in getattr(nlp, "pipe_names", []):
        print(
            "Warning: spaCy parser is unavailable; syntax features will be NaN.",
            file=sys.stderr,
        )
    features, errors, requested = _extract_manifest_frame(manifest_path, nlp)
    features.to_csv(features_path, index=False)
    if errors:
        error_path = output_dir / "feature_errors.csv"
        pd.DataFrame(errors).to_csv(error_path, index=False)
        print(f"Feature errors: {len(errors)} (see {error_path.name})", file=sys.stderr)
    print(f"Extracted {len(features)}/{requested} samples.")

    metadata = run_experiments(
        features_path=features_path,
        output_dir=experiments_dir,
        manifest_path=manifest_path,
        n_boot=args.bootstrap,
        seed=args.seed,
        min_section_n=args.min_section_n,
        min_document_n=args.min_document_n,
        skip_e1=args.skip_e1,
        spacy_model=args.spacy_model,
        make_plots=False,
    )
    print(f"Experiments: {experiments_dir / 'report.md'}")

    ppl_path = None
    if args.with_ppl:
        ppl_dir = output_dir / "ppl"
        ppl_config = PPLConfig(
            model=args.ppl_model,
            revision=args.ppl_revision,
            device=args.ppl_device,
            window=args.ppl_window,
            stride=args.ppl_stride,
            local_files_only=args.ppl_local_files_only,
        )
        try:
            ppl_metadata = analyze_manifest(
                manifest_path, ppl_dir, ppl_config, limit=args.ppl_limit
            )
        except RuntimeError as exc:
            return _fail(str(exc))
        ppl_path = ppl_dir / "ppl_samples.csv"
        print(
            f"PPL: {ppl_metadata['counts']['n_samples']} samples; "
            f"overall {ppl_metadata['overall']['ppl']:.3f}."
        )

    visual_path = output_dir / "visual_report.html"
    build_visual_report(
        features_path=features_path,
        output_path=visual_path,
        experiments_dir=experiments_dir,
        ppl_path=ppl_path,
        title=args.title
        or (
            "Medical Academic Writing Report"
            if args.preset == "medical"
            else "Academic Statistical Report"
        ),
    )
    print(f"Visual report: {visual_path}")
    print(
        f"Done. {metadata['counts']['n_rows']} samples, "
        f"{metadata['counts']['n_features']} features."
    )
    return 0


def _filter_stylometry_rows(
    frame: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    filtered = frame
    if args.source and "source" in filtered.columns:
        filtered = filtered.loc[
            filtered["source"].fillna("").astype(str) == str(args.source)
        ]
    if args.domain and "domain" in filtered.columns:
        filtered = filtered.loc[
            filtered["domain"].fillna("").astype(str) == str(args.domain)
        ]
    return filtered.copy()


def _cmd_stylometry(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    features = None
    if args.profile:
        profile = load_stylometric_profile(args.profile)
        if args.author_id and str(args.author_id) != str(profile["author_id"]):
            return _fail(
                f"Profile author_id={profile['author_id']!r} does not match "
                f"--author-id={args.author_id!r}."
            )
        profile_source = str(Path(args.profile).resolve())
        if args.features:
            features = load_features(args.features)
            features = _filter_stylometry_rows(features, args)
            if features.empty:
                return _fail("No feature rows remain after --source/--domain filtering.")
    else:
        if not args.features or not args.author_id:
            return _fail(
                "Provide --profile, or both --features and --author-id, to "
                "build a stylometry profile."
            )
        features = load_features(args.features)
        features = _filter_stylometry_rows(features, args)
        if features.empty:
            return _fail("No feature rows remain after --source/--domain filtering.")
        group_by = None if args.group_by == "none" else args.group_by
        profile = build_stylometric_profile(
            features,
            args.author_id,
            group_by=group_by,
            min_group_n=args.min_group_n,
            n_boot=args.bootstrap,
            seed=args.seed,
        )
        profile_source = "built from --features"

    profile_path = output_dir / "stylometry_profile.json"
    save_stylometric_profile(profile, profile_path)
    profile_summary_frame(profile).to_csv(
        output_dir / "stylometry_summary.csv", index=False
    )

    distances = pd.DataFrame()
    matrix = pd.DataFrame()
    medians = pd.DataFrame()
    reference_distances: list[float] = list(
        profile.get("reference_distances", [])
    )
    if not args.skip_consistency:
        if features is None:
            warnings.append(
                "Internal consistency skipped: no --features table was supplied."
            )
        else:
            distances, matrix, medians = internal_consistency(
                features, profile, min_group_n=args.min_group_n
            )
            if not distances.empty:
                distances.to_csv(
                    output_dir / "document_distances.csv", index=False
                )
                reference_distances = (
                    distances["median_abs_z"].dropna().astype(float).tolist()
                )
            if not matrix.empty:
                matrix.to_csv(output_dir / "consistency_matrix.csv")
            if not medians.empty:
                medians.to_csv(output_dir / "document_medians.csv")

    target_summaries = pd.DataFrame()
    explanations = pd.DataFrame()
    target_errors = pd.DataFrame()
    if args.text and args.target_manifest:
        return _fail("Use either --text or --target-manifest, not both.")
    if args.text:
        nlp = load_nlp(args.spacy_model)
        text = read_text_file(args.text)
        comparison, summary = compare_text(
            text,
            profile,
            nlp,
            section=args.section,
            min_group_n=args.min_group_n,
            reference_distances=reference_distances,
            target_id=Path(args.text).stem,
            target_path=str(Path(args.text)),
        )
        target_summaries = pd.DataFrame([summary])
        explanations = comparison
    elif args.target_manifest:
        nlp = load_nlp(args.spacy_model)
        target_summaries, explanations, target_errors = compare_manifest(
            args.target_manifest,
            profile,
            nlp,
            min_group_n=args.min_group_n,
            reference_distances=reference_distances,
        )
        if not target_errors.empty:
            target_errors.to_csv(output_dir / "target_errors.csv", index=False)
            warnings.append(
                f"{len(target_errors)} target sample(s) failed feature extraction."
            )

    if not target_summaries.empty:
        target_summaries.to_csv(
            output_dir / "target_comparisons.csv", index=False
        )
    if not explanations.empty:
        explanations.to_csv(
            output_dir / "target_feature_explanations.csv", index=False
        )

    outputs = {
        "profile": "stylometry_profile.json",
        "summary": "stylometry_summary.csv",
        "metadata": "stylometry_metadata.json",
        "report": "stylometry_report.md",
        "report_html": "stylometry_report.html",
    }
    if not distances.empty:
        outputs["document_distances"] = "document_distances.csv"
        outputs["consistency_matrix"] = "consistency_matrix.csv"
        outputs["document_medians"] = "document_medians.csv"
    if not target_summaries.empty:
        outputs["target_comparisons"] = "target_comparisons.csv"
    if not explanations.empty:
        outputs["target_feature_explanations"] = "target_feature_explanations.csv"
    if not target_errors.empty:
        outputs["target_errors"] = "target_errors.csv"

    profile_metadata = profile.get("metadata", {})
    metadata = {
        "schema": "academic-stats-stylometry-run/v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "author_id": profile.get("author_id"),
        "profile_source": profile_source,
        "profile_schema": profile.get("schema"),
        "profile_group_by": profile.get("group_by"),
        "n_profile_documents": profile_metadata.get("n_documents"),
        "n_profile_samples": profile_metadata.get("n_samples"),
        "n_features": len(profile.get("feature_names", [])),
        "n_style_features": len(profile.get("style_feature_names", [])),
        "n_consistency_documents": int(len(distances)),
        "n_targets": int(len(target_summaries)),
        "warnings": warnings,
        "outputs": outputs,
    }
    _dump_json(metadata, output_dir / "stylometry_metadata.json")
    write_stylometry_report(
        output_dir / "stylometry_report.md",
        profile=profile,
        distances=distances,
        matrix=matrix,
        target_summaries=target_summaries,
        explanations=explanations,
        metadata=metadata,
    )
    write_stylometry_html(
        output_dir / "stylometry_report.html",
        profile=profile,
        distances=distances,
        matrix=matrix,
        target_summaries=target_summaries,
        explanations=explanations,
        metadata=metadata,
    )
    print(
        f"Stylometry profile: {profile.get('author_id')} | "
        f"documents: {profile_metadata.get('n_documents')} | "
        f"features: {len(profile.get('feature_names', []))}."
    )
    if not distances.empty:
        print(f"Internal consistency: {len(distances)} document(s).")
    if not target_summaries.empty:
        print(f"Target checks: {len(target_summaries)} sample(s).")
    print(f"Saved: {output_dir}")
    return 0


def _load_json_map(value: str | None, label: str) -> dict[str, str] | None:
    if not value:
        return None
    raw = json.loads(Path(value).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DataValidationError(f"{label} must contain a JSON object.")
    return {str(key): str(item) for key, item in raw.items()}


def _cmd_benchmark_prepare(args: argparse.Namespace) -> int:
    manifest, metadata = prepare_benchmark(
        input_path=args.input,
        output_dir=args.output_dir,
        preset_name=args.preset,
        column_map=_load_json_map(args.column_map, "--column-map"),
        label_map=_load_json_map(args.label_map, "--label-map"),
        default_label=args.default_label,
        min_words=args.min_words,
        sample_size=args.sample,
        seed=args.seed,
    )
    counts = metadata["counts"]
    print(
        f"Benchmark manifest: {counts['n_samples']} samples, "
        f"{counts['n_documents']} documents, labels={counts['labels']}."
    )
    print(f"Manifest: {args.output_dir}/benchmark_manifest.csv")
    for warning in metadata.get("warnings", []):
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


def _cmd_benchmark_synth(args: argparse.Namespace) -> int:
    manifest, metadata = synth_benchmark(
        output_dir=args.output_dir,
        n_human=args.n_human,
        n_ai=args.n_ai,
        seed=args.seed,
    )
    print(
        f"Synthetic benchmark: {metadata['counts']['n_samples']} samples, "
        f"{metadata['counts']['n_documents']} documents."
    )
    print(f"Manifest: {args.output_dir}/benchmark_manifest.csv")
    print("Warning: synthetic fixture; results are not empirical benchmark evidence.")
    return 0


def _cmd_benchmark_evaluate(args: argparse.Namespace) -> int:
    metadata = run_benchmark(
        features_path=args.features,
        output_dir=args.output_dir,
        group_column=args.group_column,
        n_splits=args.n_splits,
        n_boot=args.bootstrap,
        seed=args.seed,
        ppl_path=args.ppl,
        run_ablations=not args.skip_ablations,
        language=args.language,
    )
    metrics_path = Path(args.output_dir) / "benchmark_model_metrics.csv"
    print(
        f"Benchmark: {metadata['counts']['n_samples']} samples, "
        f"{metadata['counts']['n_features']} features."
    )
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        for _, row in metrics.iterrows():
            print(
                f"{row['model']}: AUC={row['auc']:.3f} "
                f"(95% CI {row['auc_ci_low']:.3f}–{row['auc_ci_high']:.3f}), "
                f"balanced accuracy={row['balanced_accuracy']:.3f}"
            )
    print(f"Report: {Path(args.output_dir) / 'benchmark_report.md'}")
    for warning in metadata.get("warnings", []):
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    if args.profile and (args.features or args.author_id):
        return _fail("Use --profile or --features/--author-id, not both.")
    if args.features and not args.author_id:
        return _fail("--features requires --author-id.")
    profile = None
    if args.profile:
        profile = load_stylometric_profile(args.profile)
    metadata = review_paper(
        paper_path=args.paper,
        output_dir=args.output_dir,
        profile=profile,
        features_path=args.features,
        author_id=args.author_id,
        preset=args.preset,
        min_words=args.min_words,
        max_suggestions=args.max_suggestions,
        spacy_model=args.spacy_model,
    )
    counts = metadata["counts"]
    print(
        f"Reviewed {counts['n_paragraphs']} paragraph(s), "
        f"{counts['n_sections']} section(s), {counts['n_words']} words."
    )
    print(
        f"Suggestions: {counts['n_suggestions']} | "
        f"fact-sensitive paragraphs: {counts['n_fact_sensitive_paragraphs']}."
    )
    print(f"Report: {Path(args.output_dir) / 'review_report.html'}")
    for warning in metadata.get("warnings", []):
        print(f"Warning: {warning}", file=sys.stderr)
    print(
        "Reminder: suggestions are descriptive proposals, not detector-evasion "
        "or authorship guidance.",
        file=sys.stderr,
    )
    return 0


def _cmd_verify_revision(args: argparse.Namespace) -> int:
    original_path = Path(args.original)
    revised_path = Path(args.revised)
    original = read_text_file(original_path)
    revised = read_text_file(revised_path)
    result = compare_documents(original, revised, preset=args.preset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _dump_json(result, output_dir / "fact_check.json")
    write_fact_diff_report(
        output_dir / "fact_check.md",
        result,
        original_path,
        revised_path,
    )
    print(
        f"Fact check: critical={'yes' if result['critical'] else 'no'}, "
        f"warning={'yes' if result['warning'] else 'no'}, "
        f"paragraph alignment={'yes' if result['aligned_by_index'] else 'no'}."
    )
    if result["critical"]:
        print(
            "Critical fact change detected: a number or citation was added or "
            "removed. Resolve it before accepting the revision.",
            file=sys.stderr,
        )
        print(f"Report: {output_dir / 'fact_check.md'}")
        return 2
    print(f"Report: {output_dir / 'fact_check.md'}")
    return 0


def _cmd_review_record(args: argparse.Namespace) -> int:
    original = read_text_file(args.original)
    revised = read_text_file(args.revised)
    entry = record_revision(
        log_path=args.log,
        suggestion_id=args.suggestion_id,
        paragraph_id=args.paragraph_id,
        original_text=original,
        revised_text=revised,
        note=args.note,
        preset=args.preset,
    )
    fact_check = entry["fact_check"]
    print(
        f"Recorded {entry['suggestion_id']} for {entry['paragraph_id']} in "
        f"{args.log} (critical={'yes' if fact_check['critical'] else 'no'})."
    )
    if fact_check["critical"]:
        print(
            "Warning: this applied revision changes a number or citation.",
            file=sys.stderr,
        )
        return 2
    return 0


def _cmd_dictionary(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feature_table()).to_csv(output, index=False)
    print(f"Saved {len(feature_table())} feature definitions to: {output}")
    return 0


def _cmd_version(_: argparse.Namespace) -> int:
    print(f"academic-stats {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="academic-stats",
        description=(
            "Descriptive statistical-linguistic analysis of academic English. "
            "Not an AI/human detector."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_parser = subparsers.add_parser(
        "parse", help="Split TXT/Markdown corpus into sections and build a manifest."
    )
    parse_parser.add_argument("--input-dir", required=True)
    parse_parser.add_argument("--output-dir", required=True)
    parse_parser.add_argument("--author-id", required=True)
    parse_parser.add_argument("--source", default="personal")
    parse_parser.add_argument("--domain", default="general")
    parse_parser.add_argument("--license", default="author_provided")
    parse_parser.add_argument("--min-words", type=int, default=20)
    parse_parser.add_argument("--keep-excluded", action="store_true")
    parse_parser.add_argument("--no-strip-markdown", action="store_true")
    parse_parser.add_argument("--keep-tables", action="store_true")
    parse_parser.add_argument("--section-map", default=None)
    parse_parser.add_argument(
        "--preset",
        choices=["general", "medical"],
        default="general",
        help="Heading aliases tuned for general or medical papers.",
    )
    parse_parser.set_defaults(func=_cmd_parse)

    extract_parser = subparsers.add_parser(
        "extract", help="Extract features for every manifest row."
    )
    extract_parser.add_argument("--manifest", required=True)
    extract_parser.add_argument("--output", required=True)
    extract_parser.add_argument("--spacy-model", default="en_core_web_sm")
    extract_parser.add_argument("--limit", type=int, default=0)
    extract_parser.set_defaults(func=_cmd_extract)

    profile_parser = subparsers.add_parser(
        "profile", help="Build an author-level descriptive profile."
    )
    profile_parser.add_argument("--features", required=True)
    profile_parser.add_argument("--author-id", required=True)
    profile_parser.add_argument("--output-dir", required=True)
    profile_parser.add_argument("--bootstrap", type=int, default=2000)
    profile_parser.add_argument(
        "--group-by", choices=["none", "section", "document_id"], default="none"
    )
    profile_parser.add_argument("--min-group-n", type=int, default=3)
    profile_parser.add_argument("--seed", type=int, default=42)
    profile_parser.add_argument(
        "--stability",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run leave-one-document-out stability checks.",
    )
    profile_parser.add_argument(
        "--full-profile-deviations",
        action="store_true",
        help=(
            "Score deviations against the full profile, including the sample "
            "itself. Default is leave-one-document-out."
        ),
    )
    profile_parser.set_defaults(func=_cmd_profile)

    section_parser = subparsers.add_parser(
        "sections", help="Compare feature distributions across section labels."
    )
    section_parser.add_argument("--features", required=True)
    section_parser.add_argument("--output-dir", required=True)
    section_parser.add_argument("--min-docs-per-section", type=int, default=3)
    section_parser.add_argument("--bootstrap", type=int, default=500)
    section_parser.add_argument("--seed", type=int, default=42)
    section_parser.set_defaults(func=_cmd_sections)

    experiments_parser = subparsers.add_parser(
        "experiments", help="Run E1-E6 and write the full report bundle."
    )
    experiments_parser.add_argument("--features", required=True)
    experiments_parser.add_argument("--output-dir", required=True)
    experiments_parser.add_argument("--manifest", default=None)
    experiments_parser.add_argument("--bootstrap", type=int, default=500)
    experiments_parser.add_argument("--seed", type=int, default=42)
    experiments_parser.add_argument("--min-section-n", type=int, default=3)
    experiments_parser.add_argument("--min-document-n", type=int, default=2)
    experiments_parser.add_argument(
        "--redundancy-threshold", type=float, default=0.9
    )
    experiments_parser.add_argument("--redundancy-min-n", type=int, default=10)
    experiments_parser.add_argument("--e1-sample", type=int, default=50)
    experiments_parser.add_argument("--skip-e1", action="store_true")
    experiments_parser.add_argument("--spacy-model", default="en_core_web_sm")
    experiments_parser.add_argument("--no-plots", action="store_true")
    experiments_parser.add_argument("--max-missing", type=float, default=0.20)
    experiments_parser.add_argument("--max-length-rho", type=float, default=0.50)
    experiments_parser.set_defaults(func=_cmd_experiments)

    ppl_parser = subparsers.add_parser(
        "ppl", help="Score documents with a fixed causal language model."
    )
    ppl_parser.add_argument("--manifest", required=True)
    ppl_parser.add_argument("--output-dir", required=True)
    ppl_parser.add_argument("--model", default="distilgpt2")
    ppl_parser.add_argument("--revision", default=None)
    ppl_parser.add_argument("--device", default="cpu")
    ppl_parser.add_argument("--window", type=int, default=1024)
    ppl_parser.add_argument("--stride", type=int, default=512)
    ppl_parser.add_argument("--add-bos", action="store_true")
    ppl_parser.add_argument("--local-files-only", action="store_true")
    ppl_parser.add_argument("--trust-remote-code", action="store_true")
    ppl_parser.add_argument("--limit", type=int, default=0)
    ppl_parser.set_defaults(func=_cmd_ppl)

    visual_parser = subparsers.add_parser(
        "visual", help="Build a self-contained HTML visual report."
    )
    visual_parser.add_argument("--features", required=True)
    visual_parser.add_argument("--output", required=True)
    visual_parser.add_argument("--experiments-dir", default=None)
    visual_parser.add_argument("--ppl", default=None)
    visual_parser.add_argument("--title", default="Academic Statistical Report")
    visual_parser.set_defaults(func=_cmd_visual)

    pipeline_parser = subparsers.add_parser(
        "pipeline", help="Parse, extract, run E1-E6, and build visual report."
    )
    pipeline_parser.add_argument("--input-dir", required=True)
    pipeline_parser.add_argument("--output-dir", required=True)
    pipeline_parser.add_argument("--author-id", required=True)
    pipeline_parser.add_argument("--source", default="personal")
    pipeline_parser.add_argument("--domain", default=None)
    pipeline_parser.add_argument("--license", default="author_provided")
    pipeline_parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    pipeline_parser.add_argument("--min-words", type=int, default=20)
    pipeline_parser.add_argument("--spacy-model", default="en_core_web_sm")
    pipeline_parser.add_argument("--bootstrap", type=int, default=500)
    pipeline_parser.add_argument("--seed", type=int, default=42)
    pipeline_parser.add_argument("--min-section-n", type=int, default=3)
    pipeline_parser.add_argument("--min-document-n", type=int, default=2)
    pipeline_parser.add_argument("--skip-e1", action="store_true")
    pipeline_parser.add_argument("--section-map", default=None)
    pipeline_parser.add_argument("--no-strip-markdown", action="store_true")
    pipeline_parser.add_argument("--keep-tables", action="store_true")
    pipeline_parser.add_argument("--with-ppl", action="store_true")
    pipeline_parser.add_argument("--ppl-model", default="distilgpt2")
    pipeline_parser.add_argument("--ppl-revision", default=None)
    pipeline_parser.add_argument("--ppl-device", default="cpu")
    pipeline_parser.add_argument("--ppl-window", type=int, default=1024)
    pipeline_parser.add_argument("--ppl-stride", type=int, default=512)
    pipeline_parser.add_argument("--ppl-limit", type=int, default=0)
    pipeline_parser.add_argument("--ppl-local-files-only", action="store_true")
    pipeline_parser.add_argument("--title", default=None)
    pipeline_parser.set_defaults(func=_cmd_pipeline)

    stylometry_parser = subparsers.add_parser(
        "stylometry",
        help="Build a personal stylometric profile, consistency matrix, and target checks.",
    )
    stylometry_parser.add_argument("--features", default=None)
    stylometry_parser.add_argument("--author-id", default=None)
    stylometry_parser.add_argument("--source", default=None)
    stylometry_parser.add_argument("--domain", default=None)
    stylometry_parser.add_argument("--profile", default=None)
    stylometry_parser.add_argument("--output-dir", required=True)
    stylometry_parser.add_argument(
        "--group-by", choices=["none", "section", "document_id"], default="section"
    )
    stylometry_parser.add_argument("--min-group-n", type=int, default=3)
    stylometry_parser.add_argument("--bootstrap", type=int, default=2000)
    stylometry_parser.add_argument("--seed", type=int, default=42)
    stylometry_parser.add_argument("--spacy-model", default="en_core_web_sm")
    stylometry_parser.add_argument("--text", default=None)
    stylometry_parser.add_argument("--target-manifest", default=None)
    stylometry_parser.add_argument("--section", default=None)
    stylometry_parser.add_argument("--skip-consistency", action="store_true")
    stylometry_parser.set_defaults(func=_cmd_stylometry)

    review_parser = subparsers.add_parser(
        "review",
        help="Paragraph-level style review with explainable, fact-preserving suggestions.",
    )
    review_parser.add_argument("--paper", required=True)
    review_parser.add_argument("--output-dir", required=True)
    review_parser.add_argument("--profile", default=None)
    review_parser.add_argument("--features", default=None)
    review_parser.add_argument("--author-id", default=None)
    review_parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    review_parser.add_argument("--min-words", type=int, default=10)
    review_parser.add_argument("--max-suggestions", type=int, default=2)
    review_parser.add_argument("--spacy-model", default="en_core_web_sm")
    review_parser.set_defaults(func=_cmd_review)

    verify_parser = subparsers.add_parser(
        "verify-revision",
        help="Check numbers, citations, abbreviations, hedges, and negation after an edit.",
    )
    verify_parser.add_argument("--original", required=True)
    verify_parser.add_argument("--revised", required=True)
    verify_parser.add_argument("--output-dir", required=True)
    verify_parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    verify_parser.set_defaults(func=_cmd_verify_revision)

    record_parser = subparsers.add_parser(
        "review-record", help="Append an applied revision to the JSONL revision log."
    )
    record_parser.add_argument("--log", required=True)
    record_parser.add_argument("--suggestion-id", required=True)
    record_parser.add_argument("--paragraph-id", required=True)
    record_parser.add_argument("--original", required=True)
    record_parser.add_argument("--revised", required=True)
    record_parser.add_argument("--note", default="")
    record_parser.add_argument(
        "--preset", choices=["general", "medical"], default="general"
    )
    record_parser.set_defaults(func=_cmd_review_record)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Prepare, synthesize, and evaluate human/AI benchmarks."
    )
    benchmark_sub = benchmark_parser.add_subparsers(
        dest="benchmark_command", required=True
    )

    prepare_parser = benchmark_sub.add_parser(
        "prepare", help="Convert a dataset CSV/JSONL/JSON/Parquet into a canonical manifest."
    )
    prepare_parser.add_argument("--input", required=True)
    prepare_parser.add_argument("--output-dir", required=True)
    prepare_parser.add_argument(
        "--preset",
        choices=["generic", "raid", "mgt_academic", "medaid_ml", "miccai_biomedical"],
        default="generic",
    )
    prepare_parser.add_argument("--column-map", default=None)
    prepare_parser.add_argument("--label-map", default=None)
    prepare_parser.add_argument("--default-label", choices=["human", "ai"], default=None)
    prepare_parser.add_argument("--min-words", type=int, default=20)
    prepare_parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Randomly sample this many input rows before filtering (0 = all).",
    )
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.set_defaults(func=_cmd_benchmark_prepare)

    synth_parser = benchmark_sub.add_parser(
        "synth", help="Create a deterministic synthetic human/AI smoke fixture."
    )
    synth_parser.add_argument("--output-dir", required=True)
    synth_parser.add_argument("--n-human", type=int, default=40)
    synth_parser.add_argument("--n-ai", type=int, default=40)
    synth_parser.add_argument("--seed", type=int, default=42)
    synth_parser.set_defaults(func=_cmd_benchmark_synth)

    evaluate_parser = benchmark_sub.add_parser(
        "evaluate", help="Run five grouped experiments plus ablations."
    )
    evaluate_parser.add_argument("--features", required=True)
    evaluate_parser.add_argument("--output-dir", required=True)
    evaluate_parser.add_argument("--group-column", default="document_id")
    evaluate_parser.add_argument("--n-splits", type=int, default=5)
    evaluate_parser.add_argument("--bootstrap", type=int, default=500)
    evaluate_parser.add_argument("--seed", type=int, default=42)
    evaluate_parser.add_argument("--ppl", default=None)
    evaluate_parser.add_argument("--language", default=None)
    evaluate_parser.add_argument("--skip-ablations", action="store_true")
    evaluate_parser.set_defaults(func=_cmd_benchmark_evaluate)

    dictionary_parser = subparsers.add_parser(
        "dictionary", help="Export the feature registry with definitions."
    )
    dictionary_parser.add_argument(
        "--output", default="feature_dictionary.csv"
    )
    dictionary_parser.set_defaults(func=_cmd_dictionary)

    version_parser = subparsers.add_parser("version", help="Print version.")
    version_parser.set_defaults(func=_cmd_version)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (DataValidationError, ValueError, FileNotFoundError, OSError) as exc:
        return _fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
