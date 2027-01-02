"""Render historical measured evidence, never present target goals as achieved."""

import html
import json
from pathlib import Path

import streamlit as st


def _percent(value):
    return "Not measured" if value is None else f"{100 * value:.1f}%"


def _table(rows, *, hide_index=True):
    """Render small static benchmark tables without a lazy spreadsheet widget."""
    if not rows:
        st.caption("No measured rows.")
        return

    def cell(value):
        if value is None:
            return "Not measured"
        return html.escape(str(value)).replace("|", r"\|").replace("\n", " ")

    columns = list(rows[0])
    lines = [
        "| " + " | ".join(cell(col) for col in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(cell(row.get(col)) for col in columns) + " |" for row in rows)
    st.markdown("\n".join(lines))


def _rate_row(name, row):
    return {
        "Report": name,
        "Precision": _percent(row["precision"]),
        "Recall": _percent(row["recall"]),
        "F1": _percent(row["f1"]),
        "FDR": _percent(row["false_discovery_rate"]),
        "True positives": row["tp"],
        "False positives": row["fp"],
        "Missed targets": row["fn"],
    }


def measured_benchmark_cards(path: Path, *, performance=False):
    if not path.is_file():
        st.caption("Paired benchmark summary is not packaged with this build.")
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "visual-product-benchmark-cards-v1":
        st.warning("Unsupported benchmark report schema.")
        return
    closed = report["closed"]
    candidate = closed["candidate"]
    baseline = closed["baseline"]
    fixed = candidate["fixed_score"]
    overall = fixed["by_area"]["all"]
    with st.container(border=True):
        st.subheader("Independent paired COCO evaluation")
        st.caption(
            f"{closed['dataset']} · {overall['gt']} annotated instances · class-aware matching"
        )
        st.caption(closed["protocol"])
        if performance:
            cols = st.columns(3)
            cols[0].metric("Median shared pass", f"{closed['median_seconds']:.2f} s")
            cols[1].metric("Median extra stages", f"{closed['median_extra_stage_seconds']:.2f} s")
            cols[2].metric("Peak process RSS", f"{closed['peak_rss_bytes'] / 1024**3:.2f} GiB")
            st.caption(
                f"Measured on {closed['cpu_threads']} CPU threads. Extra-stage time is not an isolated baseline; "
                "GPU VRAM was not measured in this run."
            )
        else:
            cols = st.columns(4)
            cols[0].metric("Precision", _percent(overall["precision"]))
            cols[1].metric("Recall", _percent(overall["recall"]))
            cols[2].metric("F1", _percent(overall["f1"]))
            cols[3].metric("mAP@50:95", _percent(candidate["metrics"]["AP"]))
            st.caption(
                f"Fixed raw score ≥ {fixed['score_threshold']:.2f}, box IoU ≥ {fixed['iou']:.2f}, "
                f"at most {fixed['max_detections']} predictions per image/category under the archived evaluator."
                " This is not a probability threshold or a universal accuracy figure."
            )
            _table(
                [
                    _rate_row("Previous detector", baseline["fixed_score"]["by_area"]["all"]),
                    _rate_row("Source-specialized detector", overall),
                ],
                hide_index=True,
            )
            st.caption(
                "Closed-class paired results were identical; broader concepts outside the mapping were not scored by COCO."
            )
            _table(
                [
                    {
                        "Object size": size.title(),
                        "Precision": _percent(row["precision"]),
                        "Recall": _percent(row["recall"]),
                        "AP": _percent(candidate["metrics"].get("AP_" + size)),
                        "Targets": row["gt"],
                    }
                    for size, row in fixed["by_area"].items()
                    if size != "all"
                ],
                hide_index=True,
            )
            st.caption(
                "AP50: "
                + _percent(candidate["metrics"]["AP50"])
                + " · Average recall (AR100): "
                + _percent(candidate["metrics"]["AR100"])
                + " · "
                + candidate["occlusion"]
            )
            st.info(
                "Development goals: Precision, recall and F1 ≥ 96%; small/occluded recall ≥ 90%; "
                "FDR ≤ 4%; duplicates ≤ 1%. These goals have not been demonstrated by this report. "
                "Mask AP, duplicate rate and calibration error were not measured in this run."
            )
    event = report["event"]
    with st.container(border=True):
        st.subheader("Independent selected real-event objects")
        st.caption(event["protocol"])
        if performance:
            _table(
                [
                    {"Photo": row["photo"], "Candidate seconds": round(row["candidate_seconds"], 2)}
                    for row in event["results"]
                ],
                hide_index=True,
            )
        else:
            targets = sum(row["targets"] for row in event["results"])
            left, right = st.columns(2)
            left.metric(
                "Baseline selected matches",
                f"{sum(row['baseline_matched'] for row in event['results'])}/{targets}",
            )
            right.metric(
                "Candidate selected matches",
                f"{sum(row['candidate_matched'] for row in event['results'])}/{targets}",
            )
            _table(event["results"], hide_index=True)
            st.caption(event["blind_protocol"])
            _table(
                [
                    {
                        "Sample": key.title(),
                        "Correct": row["correct"],
                        "Wrong": row["incorrect"],
                        "Indeterminate": row["indeterminate"],
                        "Sample size": row["sampled"],
                    }
                    for key, row in event["blind"].items()
                ],
                hide_index=True,
            )
    if not performance:
        with st.container(border=True):
            st.subheader("Display-only visibility evaluation")
            vis = report["visibility"]
            st.caption(vis["protocol"])
            names = {
                "prior_supported_only": "Previous supported-only overlay",
                "new_supported_and_strong": "Current overlay (supported + strong)",
                "all_raw": "All emitted raw detections",
            }
            _table(
                [
                    _rate_row(names[key], row["fixed_all_emitted"])
                    for key, row in vis["results"].items()
                ],
                hide_index=True,
            )
            st.caption(
                "This experiment changed which existing detections are visible. It does not show new model inference."
            )
    with st.expander("Measured report provenance"):
        st.text("SHA-256 of each checked-in source archive:")
        st.json(report["sources_sha256"])
    st.divider()


def proposal_research_card(path: Path, *, performance=False):
    """Display an experimental archived result separately from production metrics."""
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "visual-proposal-research-card-v1":
        st.warning("Unsupported proposal research report schema.")
        return
    with st.container(border=True):
        st.subheader("Supervised real-proposal verification — research")
        sizes = report["images"]
        st.caption(
            f"{sizes['train']} training · {sizes['validation']} validation · {sizes['test']} held-out images · global RT-DETR only"
        )
        st.caption(report["scope"])
        if report["validation_gate_passed"] and report["test_gate_passed"]:
            st.info(
                "The experimental validation and test gates passed. Production recognition is unchanged; full-hybrid validation is still required."
            )
        else:
            st.warning("The experimental quality gate failed. Production recognition is unchanged.")
        if performance:
            runtime = report["performance"]
            _table(
                [
                    {"Split": name.title(), "Feature extraction": f"{seconds:.1f} s"}
                    for name, seconds in runtime["seconds"].items()
                ]
            )
            st.metric("Peak process RSS", f"{runtime['peak_rss_bytes'] / 1024**3:.2f} GiB")
            st.caption(
                f"{runtime['device'].upper()} · {runtime['threads']} threads. Split inference times exclude model loading, training and official evaluation overhead."
            )
        else:
            _table(
                [
                    {
                        "Report": r["label"],
                        "Precision": _percent(r["precision"]),
                        "Recall": _percent(r["recall"]),
                        "F1": _percent(r["f1"]),
                        "FDR": _percent(r["fdr"]),
                        "Small recall": _percent(r["small_recall"]),
                        "mAP@50:95": _percent(r["ap"]),
                    }
                    for r in report["rows"]
                ]
            )
            _table(
                [
                    {
                        "Report": r["label"],
                        "Rank threshold": f"{r['threshold']:.2f}",
                        "TP": r["tp"],
                        "FP": r["fp"],
                        "FN": r["fn"],
                    }
                    for r in report["rows"]
                ]
            )
            ceiling = report["ceiling"]
            cols = st.columns(2)
            cols[0].metric(
                "Geometry-only oracle ceiling", _percent(ceiling["geometric_recall_ceiling"])
            )
            cols[1].metric(
                "Same-class oracle ceiling", _percent(ceiling["class_aware_recall_ceiling"])
            )
            st.caption(
                "Ground-truth-assisted maximum one-to-one matches of the existing proposal pool, not achieved inference accuracy."
            )
            if "by_size" in ceiling:
                small = ceiling["by_size"]["small"]
                st.caption(
                    f"Small-object oracle bounds: geometry {_percent(small['geometric_recall_ceiling'])}; same class {_percent(small['class_aware_recall_ceiling'])}. Independently matched size stratum, not actual recall."
                )

            def interval(row):
                ci = row["percentile_95"]
                return (
                    "Not measured" if ci is None else f"{100 * ci[0]:+.2f} to {100 * ci[1]:+.2f} pp"
                )

            _table(
                [
                    {
                        "Paired image-group delta": key.title(),
                        "Change": f"{100 * r['delta']:+.2f} pp"
                        if r["delta"] is not None
                        else "Not measured",
                        "95% interval": interval(r),
                    }
                    for key, r in report["paired_intervals"].items()
                ]
            )
            _table(
                [
                    {
                        "Score/match diagnostic": name.title(),
                        "ECE": _percent(r["ece"]),
                        "Brier": f"{r['brier']:.4f}" if r["brier"] is not None else "Not measured",
                        "Proposals": r["n"],
                    }
                    for name, r in report["score_match"].items()
                ]
            )
            st.caption(
                "Scores are not calibrated probabilities; these are empirical score/match agreement diagnostics. The 96% development goals are not demonstrated."
            )
        with st.expander("Proposal research provenance"):
            st.json(report["sources_sha256"])


def multiview_research_card(path: Path, *, performance=False):
    """Keep the new source-aware experiment explicitly apart from production recognition."""
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "visual-multiview-research-v1":
        st.warning("Unsupported multiview research report schema.")
        return
    with st.container(border=True):
        st.subheader("Learned multiview proposal admission — research")
        sizes = report["images"]
        st.caption(
            f"{sizes['train']} training · {sizes['validation']} validation · {sizes['test']} held-out images · closed COCO branch only"
        )
        st.caption(report["scope"])
        if report["validation_gate_passed"] and report["test_gate_passed"]:
            st.info(
                "Both experimental gates passed. Production recognition is unchanged; independent full-hybrid validation remains necessary."
            )
        else:
            st.warning("The experimental quality gate failed. Production recognition is unchanged.")
        if performance:
            runtime = report["runtime"]
            _table(
                [
                    {
                        "Report": name,
                        "Median per image": f"{runtime[key + '_seconds']['median']:.2f} s",
                        "P95": f"{runtime[key + '_seconds']['p95']:.2f} s",
                        "Detector passes": f"{runtime[key + '_passes']['total']:.0f}",
                    }
                    for key, name in (
                        ("baseline", "Existing uniform"),
                        ("candidate", "Fine multiview"),
                    )
                ]
            )
            st.metric("Peak process RSS", f"{report['peak_rss_bytes'] / 1024**3:.2f} GiB")
            st.caption(
                f"CPU · {report['threads']} threads. Candidate wall time includes shared baseline work and additional inference; not whole-application performance."
            )
        else:
            _table(
                [
                    {
                        "Report": r["label"],
                        "Precision": _percent(r["precision"]),
                        "Recall": _percent(r["recall"]),
                        "F1": _percent(r["f1"]),
                        "Small recall": _percent(r["small_recall"]),
                        "mAP@50:95": _percent(r["ap"]),
                        "TP": r["tp"],
                        "FP": r["fp"],
                    }
                    for r in report["rows"]
                ]
            )
            names = {
                "global": "Global only",
                "baseline_raw": "Uniform raw pool",
                "baseline": "Uniform fused pool",
                "candidate_raw": "Additional fine raw pool",
                "pool": "Fine fused pool",
            }
            _table(
                [
                    {
                        "Proposal pool": names[k],
                        "Geometry oracle": _percent(v["geometric_recall_ceiling"]),
                        "Class-aware oracle": _percent(v["class_aware_recall_ceiling"]),
                        "Small geometry oracle": _percent(v["small_geometric_ceiling"]),
                    }
                    for k, v in report["ceilings"].items()
                ]
            )
            st.caption(
                "Oracle ceilings are ground-truth-assisted maximum one-to-one matches, not achieved inference accuracy. Ranked scores are not calibrated probabilities. Universal 90–99% accuracy is not demonstrated."
            )
        native = report.get("rf_detr")
        if native:
            st.subheader("Native RF-DETR replacement — research")
            st.caption(native["scope"])
            if native["validation_gate_passed"] and native["test_gate_passed"]:
                st.info(
                    "RF-DETR experimental gates passed; full Visual integration remains unvalidated."
                )
            else:
                st.warning(
                    "RF-DETR experimental quality gate failed; production remains unchanged."
                )
            if performance:
                _table(
                    [
                        {
                            "View": label,
                            "Median per image": f"{native['runtime'][key + '_seconds']['median']:.2f} s",
                            "P95": f"{native['runtime'][key + '_seconds']['p95']:.2f} s",
                        }
                        for key, label in (
                            ("global", "RF-DETR global"),
                            ("uniform", "RF-DETR tiled"),
                        )
                    ]
                )
                st.metric(
                    "RF-DETR peak process RSS", f"{native['peak_rss_bytes'] / 1024**3:.2f} GiB"
                )
            else:
                _table(
                    [
                        {
                            "Report": r["label"],
                            "Precision": _percent(r["precision"]),
                            "Recall": _percent(r["recall"]),
                            "F1": _percent(r["f1"]),
                            "Small recall": _percent(r["small_recall"]),
                            "mAP@50:95": _percent(r["ap"]),
                            "TP": r["tp"],
                            "FP": r["fp"],
                        }
                        for r in native["rows"]
                    ]
                )
                st.caption(
                    "Same held-out captures as multiview; both protocols were frozen before outcomes. No test tuning."
                )
        with st.expander("Multiview research provenance"):
            st.json(report["source_hashes"])


def integrated_research_card(path: Path, *, performance=False):
    """The real mandatory-model entrypoint evidence is not a full optional hybrid score."""
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "visual-integrated-multiview-card-v1":
        st.warning("Unsupported integrated research report schema.")
        return
    with st.container(border=True):
        st.subheader("Actual Engine integration — research")
        st.caption(
            f"{report['images']['validation']} validation · {report['images']['test']} new held-out images · RT-DETR + SigLIP native media pipeline"
        )
        st.caption(
            "Optional Grounding DINO, OWLv2, Florence-2 and SAM were not installed; full-hybrid recognition is not measured."
        )
        if report["validation_gate_passed"] and report["test_gate_passed"]:
            st.info(
                "Both partial-pipeline gates passed; production recognition is unchanged pending full-hybrid validation."
            )
        else:
            st.warning(
                "Integrated quality gate did not pass on both fresh splits; production recognition is unchanged."
            )
        if performance:
            _table(
                [
                    {
                        "Report": label,
                        "Median": f"{r['median_seconds']:.2f} s",
                        "P95": f"{r['p95_seconds']:.2f} s",
                        "Detector passes": r["detector_passes"],
                        "Region embeddings": r["region_embeddings"],
                    }
                    for key, label in (
                        ("baseline", "Production primary"),
                        ("candidate", "Learned primary"),
                    )
                    for r in [report["runtime"][key]]
                ]
            )
            st.metric("Peak shared process RSS", f"{report['peak_rss_bytes'] / 1024**3:.2f} GiB")
            st.caption(
                "Wall time includes crop evidence, global semantics and region embeddings; two CPU threads, no GPU measurements."
            )
        else:
            for key, name in (
                ("emitted", "All emitted localized COCO rows"),
                ("default_visible", "Current default overlay policy"),
            ):
                st.markdown(f"**{name}**")
                _table(
                    [
                        {
                            "Report": "Production primary"
                            if r["name"] == "baseline"
                            else "Learned primary",
                            "Precision": _percent(r["precision"]),
                            "Recall": _percent(r["recall"]),
                            "F1": _percent(r["f1"]),
                            "Small recall": _percent(r["small_recall"]),
                            "AP50:95": _percent(r["ap"]),
                            "TP": r["tp"],
                            "FP": r["fp"],
                        }
                        for r in report["views"][key]["rows"]
                    ]
                )
                failed = [
                    k.replace("_", " ") for k, v in report["views"][key]["checks"].items() if not v
                ]
                st.caption(
                    "Passed held-out point gate."
                    if not failed
                    else "Failed checks: " + ", ".join(failed) + "."
                )
            d = report["downstream_invariants"]
            st.caption(
                f"Identical nonlocalized semantics: {d['identical_nonlocalized_semantics']}/{d['images']} · Consistent global embeddings: {d['identical_global_embeddings']}/{d['images']}. Native uncalibrated detector scores are unchanged by rank admission."
            )
            st.caption(
                "Universal 90–99% accuracy has not been demonstrated. AP is measured on emitted rows, not unseen rejected proposals."
            )
        with st.expander("Integrated trial provenance"):
            st.json(report["source_hashes"])


def rf_corroboration_card(path: Path, *, performance=False):
    """Independent evidence-only experiment, never a deployment claim."""
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "visual-rf-corroboration-ui-v1":
        st.warning("Unsupported RF corroboration report schema.")
        return
    with st.container(border=True):
        st.subheader("Independent RF corroboration — research")
        sizes = report["images"]
        st.caption(
            f"{sizes['train']} training · {sizes['validation']} validation · {sizes['test']} new held-out images · actual native RT-DETR + SigLIP with RF-DETR evidence"
        )
        st.caption(
            "Only supports existing hidden primary boxes. No new geometry, no identity embeddings, no score inflation. Optional full-hybrid stages not measured."
        )
        if report["validation_gate_passed"] and report["test_gate_passed"]:
            st.info(
                "Both partial-pipeline point gates passed. Production recognition is unchanged pending full-hybrid validation."
            )
        else:
            st.warning(
                "Corroboration quality gate failed on at least one split; production recognition is unchanged."
            )
        if performance:
            _table(
                [
                    {
                        "Stage": label,
                        "Median": f"{r['median_seconds']:.2f} s",
                        "P95": f"{r['p95_seconds']:.2f} s",
                    }
                    for k, label in (
                        ("production", "Actual mandatory pipeline"),
                        ("RF_extra", "Extra RF forward"),
                        ("combined", "Combined native inference"),
                    )
                    for r in [report["runtime"][k]]
                ]
            )
            st.metric("Peak shared process RSS", f"{report['peak_rss_bytes'] / 1024**3:.2f} GiB")
            st.caption(
                "Two CPU threads; actual native inference wall time, no GPU performance claim."
            )
        else:
            labels = {
                "baseline": "Existing default overlay",
                "candidate": "Frozen selected candidate",
                "direct": "Independent RF control",
                "learned": "Learned corroboration",
                "raw_control": "Raw threshold diagnostic",
            }
            _table(
                [
                    {
                        "Report": labels[r["key"]],
                        "Rule cutoff": f"{r['rule']['kind']} {r['rule']['threshold']:.2f}"
                        if r["rule"]
                        else "Current",
                        "Precision": _percent(r["precision"]),
                        "Recall": _percent(r["recall"]),
                        "F1": _percent(r["f1"]),
                        "Small recall": _percent(r["small_recall"]),
                        "AP50:95": _percent(r["ap"]),
                        "TP": r["tp"],
                        "FP": r["fp"],
                    }
                    for r in report["rows"]
                ]
            )
            st.caption(
                "All preexisting visible rows and emitted geometry, scores and classes are invariant. Universal 90–99% accuracy has not been demonstrated."
            )
        with st.expander("RF corroboration provenance"):
            st.json(report["source_hashes"])
