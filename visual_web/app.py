"""Standalone frontend. All inference, persistence and authorization live in the API."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from visual_core.export import recognition_csv
from visual_web.benchmark_ui import (
    integrated_research_card,
    measured_benchmark_cards,
    multiview_research_card,
    proposal_research_card,
    rf_corroboration_card,
)
from visual_web.client import APIError, Client
from visual_web.object_ui import object_intelligence
from visual_web.settings_ui import (
    health_page,
    integration_page,
    model_management,
    preferences,
    settings_page,
    source_policy,
)
from visual_web.upload import MAX_BATCH_BYTES, prepare_uploads, submit_uploads
from visual_web.visualization import (
    boxes_on_preview,
    crop_preview,
    decode_preview,
    diagnostic_proposals,
    evidence_label,
    inline_download,
    inline_image,
    inline_json,
    inline_zoom_image,
    raw_score_label,
    strong_model_only,
    supported_or_legacy,
    valid_normalized_box,
    visible_localized,
)

st.set_page_config(page_title="Visual | Local intelligence", page_icon="◉", layout="wide")
st.markdown(
    """<style>
[data-testid="stMainBlockContainer"] {max-width:1440px;padding-top:2rem}
[data-testid="stMetric"] {border:1px solid rgba(123,135,150,.25);border-radius:14px;padding:14px}
[data-testid="stSidebar"] {border-right:1px solid rgba(123,135,150,.18)}
h1 {letter-spacing:-.045em} h2 {letter-spacing:-.025em}
</style>""",
    unsafe_allow_html=True,
)

PAGES = [
    "Overview",
    "Media library",
    "Image analysis",
    "Video analysis",
    "Semantic search",
    "Objects & categories",
    "Scenes & activities",
    "OCR & text",
    "Recognition review",
    "Model management",
    "Accuracy evaluation",
    "Performance",
    "Processing queue",
    "Settings",
    "System health",
    "API & integration",
    "Index management",
    "Live camera recognition",
]


def show(data, alt="Preview"):
    st.markdown(inline_image(data, alt), unsafe_allow_html=True)


def login():
    st.title("Visual")
    st.subheader("Private visual intelligence.")
    st.write("Connect with a tenant API token. All recognition stays on your backend.")
    with st.form("login"):
        token = st.text_input("API token", type="password")
        submit = st.form_submit_button("Connect", type="primary")
    if submit:
        try:
            Client(token).get("info")
            st.session_state["token"] = token
            st.rerun()
        except (APIError, ValueError):
            st.error("Connection or token rejected.")


def heading(title, description):
    st.title(title)
    st.caption(description)


def label_for(category):
    return category.rsplit(".", 1)[-1].replace("_", " ").title()


def page_data(api, endpoint, params, key, limit=12):
    """Bounded keyset paging. Reset cursor when filters change; keep at most
    100 previous cursors while allowing forward traversal through every result.
    """
    signature = json.dumps([endpoint, params, limit], sort_keys=True)
    state = st.session_state.setdefault(
        key, {"signature": signature, "cursor": "", "history": [], "page": 1}
    )
    if state["signature"] != signature:
        state = {"signature": signature, "cursor": "", "history": [], "page": 1}
        st.session_state[key] = state
    data = api.get(endpoint, params={**params, "limit": limit, "after": state["cursor"]})
    left, center, right, first = st.columns([1, 2, 1, 1])
    if left.button("Previous", key=key + "_prev", disabled=not state["history"]):
        state["cursor"] = state["history"].pop()
        state["page"] -= 1
        st.rerun()
    if "total" in data:
        center.caption(f"{data['total']:,} matching media · Page {state['page']}")
    else:
        center.caption(f"Page {state['page']}")
    if right.button("Next", key=key + "_next", disabled=not data.get("next_cursor")):
        state["history"].append(state["cursor"])
        del state["history"][:-100]
        state["cursor"] = data["next_cursor"]
        state["page"] += 1
        st.rerun()
    if first.button("First page", key=key + "_first", disabled=not state["cursor"]):
        state.update(cursor="", history=[], page=1)
        st.rerun()
    return data


def gallery_cards(
    api,
    rows,
    key,
    category=None,
    columns=3,
    show_names=False,
    selectable=False,
    show_candidates=False,
):
    """Visual-first cards, with a truthful placeholder for missing originals."""
    if not rows:
        st.info("No matching media on this page.")
        return None, []
    cols = st.columns(columns)
    selected = []
    for i, r in enumerate(rows):
        with cols[i % columns]:
            with st.container(border=True):
                try:
                    if "preview_base64" in r:
                        data = decode_preview(r["preview_base64"])
                    else:
                        data = api.preview(r["id"])
                    if data:
                        if category and r.get("boxes"):
                            data = boxes_on_preview(
                                data,
                                visible_localized(r["boxes"], show_candidates),
                                highlight_category=category,
                            )
                        show(
                            data,
                            "Matching media preview" if not category else "Selected object preview",
                        )
                    else:
                        st.info("Preview not retained")
                except APIError as exc:
                    if exc.status != 404:
                        raise
                    st.info("Preview not retained")
                except (ValueError, OSError):
                    st.info("Preview unavailable")
                if category:
                    boxes = r.get("preview_box_count", 0)
                    localized = r.get("localized_total", 0)
                    if boxes and r.get("preview_base64"):
                        st.caption(
                            f"{boxes} matching detection{'s' if boxes != 1 else ''} on preview"
                        )
                        shown = visible_localized(r.get("boxes", []), show_candidates)
                        provisional = sum(not supported_or_legacy(p) for p in shown)
                        hidden = len(r.get("boxes", [])) - len(shown)
                        if provisional:
                            st.caption(
                                f"{provisional} provisional detections shown with dashed boxes"
                            )
                        if hidden:
                            st.caption(
                                f"{hidden} lower-evidence boxes hidden; all matching media remain listed"
                            )
                        if r.get("preview_boxes_truncated"):
                            st.caption(
                                "First 128 valid boxes shown. Inspect media for all predictions."
                            )
                        if localized > boxes:
                            st.caption(f"{localized} localized candidates across sampled frames")
                    elif localized:
                        if r.get("preview_base64"):
                            st.caption(
                                f"{localized} localized candidates, none on the retained first frame"
                            )
                        else:
                            st.caption(f"{localized} localized candidates · preview unavailable")
                    else:
                        st.caption("Matched tag or image-level hypothesis · no localized box")
                elif r.get("captured"):
                    st.caption(str(r["captured"])[:10])
                if "score" in r:
                    st.caption(f"Similarity {r['score']:.3f} (not a probability)")
                if show_names:
                    st.caption(r.get("display_name") or r["id"])
                if selectable and st.checkbox("Select", key=f"{key}-select-{r['id']}"):
                    selected.append(r["id"])
                if st.button("Open media", key=f"{key}-open-{r['id']}", use_container_width=True):
                    st.session_state[key + "_inspected"] = r["id"]
                    st.rerun()
    inspected = st.session_state.get(key + "_inspected")
    if inspected not in {r["id"] for r in rows}:
        inspected = None
        st.session_state.pop(key + "_inspected", None)
    return inspected, selected


def gallery(api, rows, columns=3, key="gallery"):
    inspected, _ = gallery_cards(api, rows, key, columns=columns)
    if inspected:
        details(api, inspected, key + "_detail")


def overview(api):
    heading(
        "Overview",
        "Your private visual index at a glance.",
    )
    data = api.get("overview")
    media = data["media"]
    jobs = data["jobs"]
    for col, name, count in zip(
        st.columns(4),
        [
            "Indexed media",
            "Embeddings",
            "Queued",
            "Completed jobs",
        ],
        [media.get("done", 0), data["embedding_count"], jobs.get("queued", 0), jobs.get("done", 0)],
    ):
        col.metric(name, f"{count:,}")
    if not sum(media.values()):
        st.info("No indexed media yet. Start with Image analysis.")
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Top categories")
        if data["categories"]:
            st.bar_chart(data["categories"], x="category", y="count", horizontal=True)
    with right:
        st.subheader("Queue state")
        st.dataframe([{"State": k, "Jobs": v} for k, v in jobs.items()], hide_index=True)
        if data["mean_seconds"]:
            st.metric("Mean processing", f"{data['mean_seconds']:.2f} s")
            st.caption("Bounded sample: " + str(data["duration_sample"]))
    st.divider()
    gallery(
        api, api.get("gallery", params={"limit": 6, "state": "done"})["results"], key="overview"
    )


def paged(api, endpoint, params=None, key="list"):
    cursor = st.session_state.get(key + "_cursor", "")
    result = api.get(endpoint, params=dict(params or {}, limit=12, after=cursor))
    a, b, c = st.columns(3)
    if a.button("Previous", key=key + "_prev", disabled=not cursor):
        history = st.session_state.get(key + "_history", [])
        st.session_state[key + "_cursor"] = history.pop() if history else ""
        st.rerun()
    if b.button("Next", key=key + "_next", disabled=not result.get("next_cursor")):
        history = st.session_state.setdefault(key + "_history", [])
        history.append(cursor)
        del history[:-50]
        st.session_state[key + "_cursor"] = result["next_cursor"]
        st.rerun()
    if c.button("First page", key=key + "_first"):
        st.session_state[key + "_cursor"] = ""
        st.session_state[key + "_history"] = []
        st.rerun()
    return result["results"]


def source_diagnostics(detail, preview, *, key):
    """Separate unselected source proposals from indexed normal predictions."""
    policy = detail.get("source_specialization")
    if not isinstance(policy, dict) or not policy.get("status"):
        return
    status = policy["status"]
    if status == "applied":
        st.caption(
            f"Automatic source specialization applied · {policy.get('closed_baseline_count', 0)} "
            f"closed baseline results · {policy.get('broad_alternative_count', 0)} broad alternate-source results."
        )
    elif status == "baseline_fallback":
        st.info("Source specialization unavailable for this analysis; baseline results used.")
    elif status == "disabled":
        st.caption("Source specialization disabled for this analysis.")
    else:
        st.caption("Source specialization status unavailable.")
    if policy.get("novel_closed_enabled") is False:
        st.caption("Novel alternate closed-object proposals are not emitted.")
    proposals = diagnostic_proposals(policy)
    count = policy.get("alternate_proposal_count", len(proposals))
    if not count and not proposals:
        return
    with st.expander(f"Unselected source proposals ({count}) — diagnostics only"):
        st.caption(
            "These actual unselected proposals are not normal indexed detections, searchable objects, "
            "or evidence that the pictured category is correct. Scores and objectness are raw model outputs, not probabilities."
        )
        if policy.get("alternate_proposals_truncated"):
            st.warning(
                f"Stored diagnostic sample: {len(proposals)} of {count} unselected proposals."
            )
        if (
            preview
            and proposals
            and st.checkbox("Show alternate boxes separately", False, key=key + "_alternate_boxes")
        ):
            show(
                boxes_on_preview(preview, proposals),
                "Actual unselected alternate-source diagnostic boxes",
            )
        elif not preview:
            st.caption("No retained preview for these proposals.")
        if proposals:
            st.dataframe(
                [
                    {
                        "Object": label_for(p["category"]),
                        "Raw model score": raw_score_label(p),
                        "Model": p.get("model", "Unknown"),
                        "Reason": {
                            "alternate_broad_baseline": "Unselected baseline broad proposal",
                            "closed_alternative_not_emitted": "Alternate closed proposal not emitted",
                        }.get(p.get("reason"), "Unselected source proposal"),
                    }
                    for p in proposals
                ],
                hide_index=True,
            )


def details(api, id, key="detail", selected_category=None):
    media = api.media(id)
    st.subheader("Media details")
    st.caption(f"{media['state']} · Automatic recognition")
    with st.expander("Original file details (optional)"):
        st.text(media.get("display_name") or "Original filename unavailable")
        st.caption("Media ID: " + id)
    if media["state"] != "done":
        st.info("Processing is asynchronous. Refresh when complete.")
        return
    rows = [r for r in media["predictions"] if valid_normalized_box(r.get("box"))]
    timestamps = media.get("frames", [])
    first = timestamps[0] if timestamps else None
    options = sorted({r["category"] for r in rows})
    selected = st.multiselect(
        "Filter categories (empty = selected category)"
        if selected_category
        else "Filter categories (empty = all)",
        options,
        default=[selected_category] if selected_category in options else [],
        format_func=label_for,
        key=key + "cats",
    )
    controls = st.columns(4)
    boxes = controls[0].checkbox("Boxes", True, key=key + "boxes")
    labels = controls[1].checkbox("Labels", True, key=key + "labels")
    show_candidates = controls[2].checkbox(
        "Show all candidates",
        False,
        key=key + "all_candidates",
        help="Include lower-evidence and contradicted raw detections. Supported and strong primary-model-only results are overlaid by default.",
    )
    people = controls[3].checkbox(
        "Show people", selected_category == "object.other.person", key=key + "people"
    )
    rows = [
        p
        for p in rows
        if (
            p["category"] in selected
            if selected
            else selected_category is None or p["category"] == selected_category
        )
        and (people or p["category"] != "object.other.person")
    ]
    raw_candidates = [p for p in rows if not supported_or_legacy(p)]
    supported = [p for p in rows if supported_or_legacy(p)]
    strong = [p for p in raw_candidates if strong_model_only(p)]
    low_evidence = [p for p in raw_candidates if not strong_model_only(p)]
    rows = visible_localized(rows, show_candidates)
    st.caption(
        f"{len(supported)} supported or legacy localized results · "
        f"{len(strong)} strong primary-model-only results · {len(low_evidence)} other provisional/contradicted/unassessed candidates. "
        f"Lower-evidence candidates are {'visible' if show_candidates else 'hidden from the default overlay'}. "
        "Strong primary-only detections are dashed, not verified. All localized detections remain indexed and searchable."
    )
    frame_rows = [p for p in rows if p.get("timestamp") == first]
    detail = (media.get("analysis") or {}).get("frames", [])
    tiles = detail[0].get("tiles", []) if detail else []
    if detail:
        if detail[0].get("generative_status") == "missing_model":
            st.warning(
                "Florence-2 concept discovery unavailable. Install the pinned model in Model management and reanalyze."
            )
        extension = detail[0].get("extended_vocabulary")
        if extension:
            for warning in extension.get("warnings", []):
                st.warning(warning)
            st.caption(
                f"Extended vocabulary: {extension['status']} · {extension['passes']} passes"
                f" · {', '.join(extension.get('groups', []))}"
            )
        else:
            st.caption("Older analysis: resubmit to use the extended vocabulary.")
    show_tiles = st.checkbox("Display tile boundaries", False, key=key + "tiles")
    view, zoom_control = st.columns([2, 1])
    preview_view = view.radio(
        "Preview", ["Annotated", "Original"], horizontal=True, key=key + "_preview_view"
    )
    zoom = zoom_control.select_slider(
        "Preview zoom",
        options=[100, 150, 200, 300],
        value=100,
        format_func=lambda value: f"{value}%",
        key=key + "_preview_zoom",
    )
    annotated = None
    left, right = st.columns([1.7, 1])
    with left:
        try:
            data = api.preview(id)
        except APIError as e:
            if e.status != 404:
                raise
            data = None
        if data:
            annotated = boxes_on_preview(
                data,
                frame_rows,
                show_boxes=boxes,
                show_labels=labels,
                tiles=tiles if show_tiles else [],
                highlight_category=selected_category if selected == [selected_category] else None,
            )
            st.markdown(
                inline_zoom_image(
                    data if preview_view == "Original" else annotated,
                    "Retained original preview"
                    if preview_view == "Original"
                    else "Actual annotated result",
                    zoom=zoom,
                ),
                unsafe_allow_html=True,
            )
            st.caption("Retained preview only; zoom does not restore original-resolution details.")
            if first is not None:
                st.caption(f"Preview frame: {first:.3f} s")
        else:
            st.caption("Preview not retained; use metadata below.")
    with right:
        st.metric("Localized detections", len(rows))
        st.metric("Distinct localized categories", len({p["category"] for p in rows}))
        if isinstance(media.get("duration"), (int, float)):
            st.metric("Recorded processing time", f"{media['duration']:.2f} s")
        tiny = [
            r
            for r in frame_rows
            if (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) < 0.01
        ]
        st.metric("Small (<1% area) in preview", len(tiny))
        if detail:
            st.metric(
                "Detector passes (first frame)",
                detail[0].get("detector_passes", 0),
            )
        if data and frame_rows:
            index = st.selectbox(
                "Inspect object crop",
                range(len(frame_rows)),
                format_func=lambda i: (
                    f"{label_for(frame_rows[i]['category'])} · {raw_score_label(frame_rows[i])}"
                ),
                key=key + "crop",
            )
            pred = frame_rows[index]
            show(crop_preview(data, pred["box"]), "Object crop from preview")
            st.caption("Crop uses retained preview, not original resolution.")
            st.write(raw_score_label(pred))
            st.caption(evidence_label(pred))
            st.json(
                {k: v for k, v in pred.items() if k not in ("revision", "model")}, expanded=False
            )
    st.caption(
        "Raw model scores are NOT probabilities. A Grounding DINO raw score of 0.40 does not mean a 40% chance of being correct. Dashed boxes and ? indicate provisional evidence, not required manual review. Consistency across passes is not verification."
    )

    def display_rows(predictions):
        return [
            {
                "Object or concept": label_for(p["category"]),
                "Raw model score": raw_score_label(p),
                "Evidence": evidence_label(p),
                "Timestamp": p.get("timestamp"),
            }
            for p in predictions
        ]

    if detail:
        source_diagnostics(detail[0], data, key=key + "_source")
    object_intelligence(
        api, id, data, key=key, first_timestamp=first, show_candidates=show_candidates
    )

    st.subheader("Supported and legacy localized objects")
    st.dataframe(display_rows(supported), hide_index=True)
    if strong:
        st.subheader("Strong primary-model results (not independently corroborated)")
        st.caption(
            "High raw RT-DETR scores are evidence from the primary model, not verified or calibrated. These may be real objects even when the automatic support check abstains."
        )
        st.dataframe(display_rows(strong), hide_index=True)
    if low_evidence:
        with st.expander(f"Other raw hypotheses ({len(low_evidence)})", expanded=show_candidates):
            st.caption(
                "All raw detections are retained. Contradicted, unassessed and ambiguous candidates are not established objects."
            )
            st.dataframe(display_rows(low_evidence), hide_index=True)
    st.subheader("Scene, material and semantic hypotheses")
    st.caption(
        "Image-level candidates are not localized objects or verified material identifications."
    )
    st.dataframe(
        display_rows([p for p in media["predictions"] if not p.get("box")]), hide_index=True
    )
    with st.expander("Confirm or reject a category"):
        choices = sorted({p["category"] for p in media["predictions"]})
        if choices:
            with st.form(key + "_review_form"):
                category = st.selectbox("Recognized category", choices, format_func=label_for)
                decision = st.radio("Your decision", ["confirm", "reject"], horizontal=True)
                if st.form_submit_button("Save category correction"):
                    api.post(
                        "media/" + quote(id, safe="") + "/corrections",
                        json={"category": category, "action": decision},
                    )
                    st.rerun()
        if media.get("corrections"):
            st.write("Your saved category-level decisions (not model confidence)")
            st.dataframe(
                [
                    {"Category": label_for(c["category"]), "Decision": c["action"]}
                    for c in media["corrections"]
                ],
                hide_index=True,
            )
    ocr_results(media)
    with st.expander("Analysis metadata"):
        st.json(media.get("analysis", {}))
    st.subheader("Export analysis")
    st.caption(
        "JSON includes stored recognition metadata and OCR; CSV lists predictions and OCR words. "
        "These exports include all indexed predictions, not just the current filters. Raw scores are not probabilities."
    )
    actions = st.columns(3)

    def download_action(column, create_link, format):
        try:
            column.markdown(create_link(), unsafe_allow_html=True)
        except ValueError:
            column.caption(
                "Inline export exceeds 2 MiB. Use the private metadata export API instead."
                if format != "jpeg"
                else "The retained annotated image exceeds the inline download limit."
            )

    download_action(actions[0], lambda: inline_json(media), "json")
    download_action(
        actions[1],
        lambda: inline_download(
            recognition_csv(media), "visual-result.csv", "text/csv", "Download CSV"
        ),
        "csv",
    )
    if annotated:
        download_action(
            actions[2],
            lambda: inline_download(
                annotated,
                "visual-annotated-preview.jpg",
                "image/jpeg",
                "Download annotated preview",
            ),
            "jpeg",
        )
        st.caption("The JPEG contains only the retained frame and currently selected overlays.")
    else:
        actions[2].caption("Annotated JPEG unavailable without a retained preview.")


def ocr_results(media):
    """Display actual OCR output as text, never executable markup."""
    st.subheader("OCR & recognized text")
    records = media.get("ocr") or []
    if not records:
        st.caption(
            "No stored OCR text. OCR is optional; enable it when analyzing or reindexing media."
        )
        return
    st.caption(
        "Tesseract output is fallible. OCR confidence is a raw engine score, not a calibrated probability."
    )
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        timestamp = record.get("timestamp")
        name = f"Sample {i + 1}" if timestamp is None else f"Frame {timestamp:.3f} s"
        with st.expander(name, expanded=i == 0):
            st.text(record.get("text", ""))
            if record.get("configured_languages"):
                st.caption("OCR languages: " + record["configured_languages"])
            if record.get("words"):
                st.dataframe(
                    [
                        {
                            "Text": w.get("text", ""),
                            "Raw OCR confidence": w.get("confidence"),
                            "Evidence": w.get("evidence", "Legacy OCR; no corroboration recorded"),
                            "Normalized box": w.get("box"),
                        }
                        for w in record["words"]
                        if isinstance(w, dict)
                    ],
                    hide_index=True,
                )
            hypotheses = record.get("hypotheses")
            if isinstance(hypotheses, list) and hypotheses:
                st.caption("Separate, unconfirmed OCR hypotheses (not indexed text):")
                st.dataframe(
                    [
                        {
                            "Text hypothesis": h.get("text", ""),
                            "Raw OCR confidence": h.get("confidence"),
                            "Evidence": h.get("evidence"),
                            "Normalized box": h.get("box"),
                        }
                        for h in hypotheses
                        if isinstance(h, dict)
                    ],
                    hide_index=True,
                )
            analysis = record.get("analysis")
            if isinstance(analysis, dict) and analysis.get("detail_complete") is False:
                st.caption("The detailed OCR pass did not complete, so coverage is limited.")


def library(api):
    heading(
        "Media library",
        "Server-side pages; no full-library loading.",
    )
    state = st.selectbox("Status", ["done", "pending", "running", "failed", "cancelled"])
    show_names = st.checkbox("Show original filenames", False)
    page = page_data(api, "gallery", {"state": state}, "library_page")
    rows = page["results"]
    id, selected = gallery_cards(api, rows, "library_cards", show_names=show_names, selectable=True)
    if rows:
        with st.expander("Delete or clear selected media"):
            st.caption(f"{len(selected)} images selected using the visual cards above.")
            st.caption(
                "Deletes only Visual metadata, predictions, corrections/history and retained previews. Original files are not accessible to Visual."
            )
            confirm = st.text_input("Type DELETE SELECTED to confirm", key="batch_confirm_" + state)
            if st.button(
                "Delete selected from index", disabled=not selected or confirm != "DELETE SELECTED"
            ):
                result = api.post(
                    "management/delete-selected", json={"ids": selected, "confirmation": confirm}
                )
                st.session_state["management_notice"] = (
                    f"Deleted {result['deleted']} records from your index."
                )
                st.rerun()
            clear = st.checkbox(
                "Confirm clearing selected retained previews", key="clear_selected_" + state
            )
            if st.button("Clear selected previews", disabled=not selected or not clear):
                result = api.post(
                    "management/clear-previews",
                    json={"ids": selected, "confirmation": "CLEAR PREVIEWS"},
                )
                st.session_state["management_notice"] = f"Cleared {result['cleared']} previews."
                st.rerun()
        if id is None:
            st.caption("Open a visual card to inspect, correct or reindex that media.")
            return
        details(api, id, "lib_" + id)
        with st.expander("Reindex this media"):
            st.info(
                "Visual does not keep full originals. Re-upload the exact original file to force a fresh analysis under the same media ID. Existing corrections are retained; previous predictions will be replaced. A preview is not an original."
            )
            original = st.file_uploader("Original file", key="reindex_file_" + id)
            current = api.media(id)
            matches = bool(
                original and hashlib.sha256(original.getbuffer()).hexdigest() == current["hash"]
            )
            if original and not matches:
                st.warning("The uploaded bytes do not match this record's original hash.")
            if st.button("Force reindex", key="reindex_" + id, disabled=not matches):
                original.seek(0)
                job = api.post(
                    "analyze",
                    files={
                        "file": (
                            original.name,
                            original,
                            original.type or "application/octet-stream",
                        )
                    },
                    data={
                        "media_id": id,
                        "force_reindex": "true",
                        "configuration": json.dumps(
                            {
                                "retain_preview": preferences()["retain_preview"],
                                "detect_people": preferences()["detect_people"],
                                "ocr": preferences()["ocr"],
                                "extended_vocabulary": "required"
                                if preferences()["require_extended"]
                                else "auto",
                            }
                        ),
                    },
                )
                st.session_state["reindex_submitted"] = job
                st.rerun()
        if st.session_state.get("reindex_submitted", {}).get("media_id") == id:
            show_submission(api, st.session_state["reindex_submitted"], "reindex")
        confirm = st.checkbox(
            "Confirm metadata, correction history and preview deletion",
            key="delete_" + id,
        )
        if st.button("Delete from index", disabled=not confirm, key="perform_delete"):
            api.request("DELETE", "/api/v1/media/" + quote(id, safe=""))
            st.rerun()


def configuration(api, key):
    prefs = preferences()
    # One accuracy-first normal workflow. Legacy profiles remain an API/CLI
    # diagnostic facility; the frontend does not ask users to trade recall for speed.
    profile = "automatic"
    st.caption(
        "Accuracy-first recognition combines whole-image, bounded crop and extended-vocabulary passes."
    )
    model_status = api.get("models")
    source_policy(model_status.get("source_specialization"))
    model_data = model_status.get("models", {})
    detectors = [
        k
        for k in ("detector", "detector_fast", "detector_v2")
        if k == "detector" or model_data.get(k, {}).get("manifest_present")
    ]
    detector = "detector"
    extended = st.selectbox(
        "Extended vocabulary",
        ["auto", "required", "off"],
        index=1 if prefs["require_extended"] else 0,
        key=key + "extended",
        help="Auto uses pinned Grounding DINO when installed. Required rejects jobs without the model.",
    )
    available = model_data.get("open_vocabulary", {}).get("manifest_present")
    if extended != "off" and not available:
        st.warning(
            "Extended vocabulary model not installed. The deployment administrator can install pinned weights in Model management; then resubmit."
        )
    detect_people = st.checkbox(
        "Detect person boxes",
        prefs["detect_people"],
        key=key + "detectpeople",
        help="Ordinary non-biometric person boxes only. Face handles identity recognition separately.",
    )
    keep = st.checkbox(
        "Retain bounded private JPEG preview",
        prefs["retain_preview"],
        key=key + "keep",
    )
    ocr = st.checkbox("OCR", prefs["ocr"], key=key + "ocr")
    force = st.selectbox("Tiling mode", ["auto", "off", "on"], key=key + "tilemode")
    custom = ""
    size = budget = threshold = extended_budget = extended_threshold = None
    with st.expander("Advanced detection options"):
        detector = st.selectbox("Detector override (diagnostics)", detectors, key=key + "detector")
        if force == "on":
            size = st.number_input(
                "Tile size (pixels)",
                128,
                2048,
                384,
                64,
                key=key + "size",
            )
            budget = st.slider("Tile pass budget", 2, 16, 4, key=key + "budget")
        if st.checkbox(
            "Override detector score threshold",
            key=key + "override",
        ):
            threshold = st.slider(
                "Object score threshold",
                0.05,
                0.99,
                0.55,
                0.05,
                key=key + "threshold",
            )
        if extended != "off":
            if st.checkbox("Override extended vocabulary budget", key=key + "extendbudgetoverride"):
                extended_budget = st.slider(
                    "Extended passes per frame", 1, 12, 6, key=key + "extendbudget"
                )
            if st.checkbox(
                "Override extended score threshold", key=key + "extendthresholdoverride"
            ):
                extended_threshold = st.slider(
                    "Extended raw score threshold",
                    0.1,
                    0.95,
                    0.35,
                    0.05,
                    key=key + "extendthreshold",
                )
        if available:
            custom = st.text_input(
                "Custom English labels (comma-separated)",
                key=key + "custom",
            )
    return {
        "profile": profile,
        "detector": detector,
        "tiling": force,
        "tile_size": size,
        "tile_budget": budget,
        "object_threshold": threshold,
        "retain_preview": keep,
        "ocr": ocr,
        "custom_labels": [x.strip() for x in custom.split(",") if x.strip()][:16],
        "extended_vocabulary": extended,
        "extended_budget": extended_budget,
        "extended_threshold": extended_threshold,
        "detect_people": detect_people,
    }


ACTIVE_STATES = {"queued", "running"}


def job_status(api, job, key):
    progress = job.get("progress") or {}
    stage = progress.get("stage", job["state"]).replace("_", " ").title()
    columns = st.columns(3)
    columns[0].metric("State", job["state"].title())
    columns[1].metric("Current stage", stage)
    elapsed = progress.get("elapsed_seconds")
    columns[2].metric("Elapsed", f"{elapsed:.1f} s" if elapsed is not None else "Not started")
    completed = progress.get("frames_completed")
    planned = progress.get("frames_planned")
    if planned is not None and completed is not None:
        st.caption(
            f"Completed sampled frames: {completed} / {planned} planned sample slots. Duplicate or undecodable video frames may be skipped."
        )
        st.progress(
            min(1.0, completed / planned) if planned else 0.0, text="Completed sample slots"
        )
    elif completed is not None:
        st.caption(f"Completed sampled frames: {completed}. Total not yet known.")
    if (
        progress.get("detector_passes_completed") is not None
        and progress.get("stage") == "detection"
    ):
        st.caption(
            f"Completed detector passes in this frame: {progress['detector_passes_completed']}. The adaptive total is not known in advance."
        )
    st.caption(
        f"Attempt {job.get('attempts', 0)}. Stage and elapsed time are reported by the backend, not estimated percentages."
    )
    if job.get("error"):
        st.warning("Job error: " + job["error"])
    if job["state"] in ACTIVE_STATES and st.button("Cancel processing", key=key + "cancel"):
        api.post("jobs/" + quote(job["id"], safe="") + "/cancel")
        st.rerun()


@st.fragment(run_every=2)
def poll_active_job(api, job_id, key):
    try:
        job = api.get("jobs/" + quote(job_id, safe=""))
    except APIError as exc:
        if exc.status == 404:
            st.rerun()
        raise
    if job["state"] not in ACTIVE_STATES:
        st.rerun()
    job_status(api, job, key)


def show_submission(api, submission, key):
    if submission.get("error"):
        st.warning("Submission not accepted: " + submission["error"])
        return
    job_id = submission.get("job_id")
    if job_id:
        try:
            job = api.get("jobs/" + quote(job_id, safe=""))
        except APIError as exc:
            if exc.status == 404:
                st.info("Job was removed from the index or its history was cleared.")
                return
            raise
        if job["state"] in ACTIVE_STATES:
            st.caption("Live status refreshes every two seconds while processing.")
            poll_active_job(api, job_id, key + job_id)
            return
        job_status(api, job, key + job_id)
    try:
        details(api, submission["media_id"], key + submission["media_id"])
    except APIError as exc:
        if exc.status == 404:
            st.info("This record is no longer in the index.")
            return
        raise


def analysis(api, video=False):
    heading(
        "Video analysis" if video else "Image analysis",
        "Submit media to the durable queue. No models are loaded in this frontend.",
    )
    key = "video_" if video else "image_"
    capabilities = api.get("capabilities")
    max_batch = 1 if video else capabilities["max_batch"]
    max_bytes = capabilities["max_upload_bytes"]
    upload = st.file_uploader(
        "Select local media" if video else "Select one or more local images",
        type=["mp4", "mov", "mkv", "webm", "avi"]
        if video
        else ["jpg", "jpeg", "png", "webp", "heic", "heif", "tif", "tiff", "bmp"],
        accept_multiple_files=not video,
        key=key + "upload",
    )
    files = ([upload] if upload else []) if video else (upload or [])
    st.caption(
        f"Up to {max_batch} {'file' if video else 'images'} per request; {max_bytes / 1024**2:.1f} MiB per file."
    )
    config = configuration(api, key)
    if video:
        st.caption(
            "Sampled frames, not continuous tracking; preview represents the first sampled frame."
        )
    oversized_batch = len(files) > max_batch
    oversized_total = len(files) > 1 and sum(file.size for file in files) > MAX_BATCH_BYTES
    if oversized_batch:
        st.warning(f"Remove files until at most {max_batch} remain.")
    if oversized_total:
        st.warning("Reduce the selected images to at most 256 MiB per browser batch.")
    if st.button(
        "Analyze",
        type="primary",
        disabled=not files or oversized_batch or oversized_total,
        key=key + "start",
    ):
        # An interrupted batch must not display a prior unrelated submission
        # as if it were the current request. Stable IDs permit explicit retry.
        st.session_state.pop(key + "submitted", None)
        entries, omitted = prepare_uploads(
            files,
            config,
            max_batch=max_batch,
            max_upload_bytes=max_bytes,
        )
        rows = submit_uploads(api, entries, config)
        st.session_state[key + "submitted"] = sorted(rows + omitted, key=lambda row: row["item"])
    rows = st.session_state.get(key + "submitted", [])
    if not rows:
        return
    st.button("Refresh processing", key=key + "refresh")
    if len(rows) == 1:
        show_submission(api, rows[0], key)
        return
    accepted = [row for row in rows if not row.get("error")]
    st.caption(
        f"{len(accepted)} of {len(rows)} selected inputs accepted. A batch is not an all-or-nothing transaction."
    )
    st.dataframe(
        [
            {
                "Selection": row["item"],
                "Submission": row.get("error") or row.get("state", "accepted"),
            }
            for row in rows
        ],
        hide_index=True,
    )
    st.caption(
        "Choose an accepted item to see its current processing status and recognition. All jobs continue in the Processing queue."
    )
    if accepted:
        selected = st.selectbox(
            "Inspect submitted image",
            range(len(accepted)),
            format_func=lambda i: f"Image {accepted[i]['item']}",
            key=key + "_selected_submission",
        )
        show_submission(api, accepted[selected], key)


def search(api, mode="semantic"):
    heading(
        "Semantic search" if mode == "semantic" else "OCR & text",
        "Local retrieval; similarity is not a probability.",
    )
    method = (
        st.radio("Query", ["Text", "Image", "Similar media"], horizontal=True)
        if mode == "semantic"
        else "Keyword"
    )
    text = None
    file = None
    if method == "Image":
        file = st.file_uploader(
            "Query image", type=["jpg", "jpeg", "png", "webp"], key="search_image"
        )
    else:
        text = st.text_input(
            "Media ID" if method == "Similar media" else "Search phrase",
            key="search_" + mode,
        )
    limit = st.slider("Results", 1, 24, 12, key="search_limit_" + mode)
    approximate = (
        st.checkbox(
            "Approximate ANN (explicit opt-in)",
            key="ann_opt",
        )
        if method == "Text"
        else False
    )
    if st.button("Search", key=mode + "go", type="primary", disabled=not (text or file)):
        if method == "Keyword":
            result = api.get("search/keyword", params={"text": text, "limit": limit})
        elif method == "Image":
            file.seek(0)
            result = api.post(
                "search/image",
                files={"file": (file.name, file, file.type)},
                data={"limit": str(limit)},
            )
        elif method == "Similar media":
            result = api.post("search/similar", json={"media_id": text, "limit": limit})
        else:
            result = api.post(
                "search", json={"text": text, "limit": limit, "approximate": approximate}
            )
        st.session_state["search_result_" + mode] = result
    result = st.session_state.get("search_result_" + mode)
    if result:
        st.caption("Mode: " + result.get("mode", method))
        gallery(api, result["results"], key="search_" + mode)


def categories(api, kind):
    heading(
        "Objects & categories" if kind == "objects" else "Scenes & activities",
        "Find a category and browse every matching image. Only the selected object's actual boxes are highlighted.",
    )
    directory_kind = (
        kind
        if kind == "objects"
        else st.radio("Choose taxonomy", ["scenes", "materials", "context"], horizontal=True)
    )
    query = st.text_input("Find a category", placeholder="e.g. sunglasses, brick wall, tree")
    directory = page_data(
        api,
        "category-directory",
        {"kind": directory_kind, "q": query},
        "category_directory_" + kind,
        limit=50,
    )
    categories = directory["results"]
    if not categories:
        st.info("No matching indexed categories.")
        return
    by_id = {r["category"]: r for r in categories}
    category = st.selectbox(
        "Select a category",
        [r["category"] for r in categories],
        format_func=lambda k: f"{by_id[k]['label'].title()} · {by_id[k]['count']:,} media",
        key="category_choice_" + kind,
    )
    st.subheader(by_id[category]["label"].title())
    st.caption(
        "Gold outlines highlight only the selected localized category. Dashed outlines and ? indicate provisional evidence. All matching media remain listed. Materials, scenes and tags without a box are shown without a fabricated position."
    )
    show_names = st.checkbox("Show original filenames", False, key="category_names_" + kind)
    show_candidates = st.checkbox(
        "Show all candidate boxes", False, key="category_candidates_" + kind
    )
    page = page_data(
        api, "gallery", {"category": category, "state": "done"}, "category_gallery_" + kind
    )
    id, _ = gallery_cards(
        api,
        page["results"],
        "category_cards_" + kind,
        category=category,
        show_names=show_names,
        show_candidates=show_candidates,
    )
    if id:
        details(
            api,
            id,
            "category_detail_" + hashlib.sha256((category + id).encode()).hexdigest()[:16],
            selected_category=category,
        )


def review(api):
    heading(
        "Recognition review",
        "Open an image to inspect actual raw model evidence and confirm or reject a category.",
    )
    page = page_data(api, "gallery", {"state": "done"}, "review_gallery")
    id, _ = gallery_cards(api, page["results"], "review_cards")
    if not id:
        st.caption("Select an image using its Open media button.")
        return
    details(api, id, "review_" + id)
    with st.expander("Correction history"):
        rows = api.get("media/" + quote(id, safe="") + "/correction-history")["results"]
        st.dataframe(
            [
                {
                    "Category": label_for(r["category"]),
                    "Decision": r["action"],
                    "Updated": r["updated"],
                }
                for r in rows
            ],
            hide_index=True,
        )


def queue(api):
    heading(
        "Processing queue",
        "Durable jobs remain after frontend restart. Live counts are actual tenant-specific data.",
    )
    live = st.checkbox("Live status (refresh every 3 seconds)", True, key="queue_live")
    state = st.selectbox("Job state", ["all", "queued", "running", "done", "failed", "cancelled"])

    @st.fragment(run_every=3 if live else None)
    def queue_status():
        stats = api.get("stats")["jobs"]
        cols = st.columns(5)
        for col, name in zip(cols, ("queued", "running", "done", "failed", "cancelled")):
            col.metric(name.title(), stats.get(name, 0))
        st.button("Refresh queue")
        rows = paged(api, "jobs", None if state == "all" else {"state": state}, key="jobs_" + state)
        table = []
        for r in rows:
            p = r.get("progress", {})
            table.append(
                {
                    "Media": r["media_id"],
                    "State": r["state"],
                    "Stage": p.get("stage"),
                    "Frames": p.get("frames_completed"),
                    "Planned slots": p.get("frames_planned"),
                    "Detector passes": p.get("detector_passes_completed"),
                    "Elapsed seconds": p.get("elapsed_seconds"),
                    "Attempts": r["attempts"],
                    "Error": r.get("error"),
                }
            )
        st.dataframe(table, hide_index=True)
        cancel = [r["id"] for r in rows if r["state"] in ACTIVE_STATES]
        if cancel:
            id = st.selectbox("Active job", cancel)
            job_status(api, api.get("jobs/" + quote(id, safe="")), "queue_" + id)

    queue_status()


def management(api):
    heading(
        "Index management",
        "Operations are restricted to the authenticated tenant. Originals, other tenants and model files are never deleted.",
    )
    notice = st.session_state.pop("management_notice", None)
    if notice:
        st.success(notice)
    st.subheader("Reindex")
    st.info(
        "Reindex an individual original from Media library, or resubmit original files using their existing media IDs and force_reindex=true. Visual does not keep full originals; reset does not automatically re-ingest them. Failed and cancelled jobs can be resubmitted from the original source."
    )
    a, b = st.columns(2)
    with a:
        st.subheader("Retained previews")
        st.caption(
            "Removes existing preview JPEGs and their pixel masks; predictions, region embeddings and corrections remain. New jobs may create new previews."
        )
        confirm = st.checkbox("Confirm clearing all retained previews")
        if st.button("Clear previews", disabled=not confirm):
            result = api.post("management/clear-previews", json={"confirmation": "CLEAR PREVIEWS"})
            st.success(f"Cleared {result['cleared']} previews.")
    with b:
        st.subheader("Finished job history")
        st.caption(
            "Clears terminal jobs whose staging files are gone. Running/queued jobs and media results remain."
        )
        confirm = st.checkbox("Confirm clearing finished job history")
        if st.button("Clear finished jobs", disabled=not confirm):
            result = api.post(
                "management/clear-finished-jobs", json={"confirmation": "CLEAR FINISHED JOBS"}
            )
            st.success(f"Cleared {result['cleared']} jobs.")
    st.divider()
    st.subheader("Danger zone: reset your tenant index")
    st.warning(
        "Reset permanently removes indexed metadata, predictions, image and object embeddings, previews, pixel masks, corrections and correction history, and cancels all tenant jobs. You must re-upload originals to build a new index. Other tenants, models, and external original files are unaffected. This is not a secure erase of backups or stale snapshot files."
    )
    if st.button("Prepare reset / show affected counts"):
        st.session_state["reset_plan"] = api.get("management/reset-plan")
    plan = st.session_state.get("reset_plan")
    if plan:
        st.dataframe(
            [
                {"Scope": k.replace("_", " ").title(), "Affected": v}
                for k, v in plan.items()
                if k not in ("revision", "plan_token")
            ],
            hide_index=True,
        )
        exclusions = st.checkbox("Also clear this tenant's exclusions", False)
        typed = st.text_input("Type RESET INDEX to confirm")
        if st.button("Reset tenant index", disabled=typed != "RESET INDEX", type="primary"):
            try:
                result = api.post(
                    "management/reset",
                    json={
                        "confirmation": typed,
                        "revision": plan["revision"],
                        "plan_token": plan["plan_token"],
                        "clear_exclusions": exclusions,
                    },
                )
            except APIError as exc:
                if exc.status == 409:
                    st.session_state.pop("reset_plan", None)
                    st.warning(
                        "The index changed since you prepared the reset. Review a new plan before retrying."
                    )
                    return
                raise
            st.session_state.pop("reset_plan", None)
            for key in ("image_submitted", "video_submitted", "reindex_submitted"):
                st.session_state.pop(key, None)
            st.session_state["management_notice"] = (
                f"Reset completed: {result['media']} indexed media records removed. Resubmit original files when ready."
            )
            st.rerun()


def stop_camera():
    for key in (
        "live_camera_active",
        "live_camera_snapshot",
        "live_camera_result",
        "live_camera_preview",
    ):
        st.session_state.pop(key, None)


def live_camera(api):
    heading(
        "Live camera recognition",
        "Opt-in camera snapshots with the same automatic accuracy-first models. Camera preview is live; AI recognition is one captured frame at a time, not continuous realtime detection.",
    )
    st.caption(
        "No external camera service or face identity recognition. Your browser controls permission; HTTPS or localhost is required. Captured frames and recognition results are not indexed or retained by the backend."
    )
    if not st.session_state.get("live_camera_active"):
        if st.button("Start camera", type="primary"):
            st.session_state["live_camera_active"] = True
            st.rerun()
        return
    if st.button("Stop camera"):
        stop_camera()
        st.rerun()
    frame = st.camera_input("Capture a frame", key="live_camera_snapshot")
    if frame is not None and st.button("Recognize captured frame", type="primary"):
        limit = api.get("capabilities")["live_recognition"]["max_bytes"]
        if frame.size > limit:
            st.error("Camera frame exceeds the configured byte limit.")
        else:
            frame.seek(0)
            try:
                with st.spinner("Recognizing this frame locally…"):
                    result = api.post(
                        "live/recognize",
                        files={"file": ("camera.jpg", frame, frame.type or "image/jpeg")},
                    )
                st.session_state["live_camera_result"] = result
                st.session_state["live_camera_preview"] = frame.getvalue()
            except APIError as exc:
                if exc.status == 429:
                    st.warning(
                        "Recognition is busy with indexed jobs or another frame. Capture again when ready."
                    )
                else:
                    raise
    result = st.session_state.get("live_camera_result")
    data = st.session_state.get("live_camera_preview")
    if result and data:
        localized = [p for p in result["predictions"] if p.get("box")]
        show_all = st.checkbox("Show all candidates", False, key="live_all_candidates")
        rows = visible_localized(localized, show_all)
        model_only = [p for p in localized if strong_model_only(p)]
        st.caption(
            f"{len(model_only)} strong primary-model-only results shown with dashed boxes; {len(localized) - len(rows)} lower-evidence candidates hidden from overlay."
        )
        cols = st.columns(2)
        cols[0].metric("Frame analysis", f"{result['elapsed_seconds']:.2f} s")
        cols[1].metric("Localized detections", len(rows))
        show(boxes_on_preview(data, rows), "Annotated camera snapshot")
        for warning in (
            result.get("analysis", {}).get("extended_vocabulary", {}).get("warnings", [])
        ):
            st.warning(warning)
        st.dataframe(
            [
                {
                    "Object": label_for(p["category"]),
                    "Raw model score": raw_score_label(p),
                    "Evidence": evidence_label(p),
                }
                for p in result["predictions"]
                if not p.get("box") or show_all or supported_or_legacy(p) or strong_model_only(p)
            ],
            hide_index=True,
        )
        source_diagnostics(result.get("analysis") or {}, data, key="live_source")
        st.caption(
            "This result is ephemeral. Stop removes the camera widget and the displayed result. Scores remain uncalibrated."
        )


def reports(performance=False):
    heading(
        "Performance" if performance else "Accuracy evaluation",
        "Published measured diagnostics, not live or universal accuracy.",
    )
    root = Path(__file__).resolve().parent / "reports"
    rf_corroboration_card(root / "rf-corroboration.json", performance=performance)
    integrated_research_card(root / "integrated-multiview.json", performance=performance)
    multiview_research_card(root / "multiview-admission.json", performance=performance)
    proposal_research_card(root / "proposal-verifier.json", performance=performance)
    measured_benchmark_cards(root / "product-benchmarks.json", performance=performance)
    current = root / "real-event-summary.json"
    if current.is_file():
        data = json.loads(current.read_text())
        st.subheader("Real event photographs")
        st.caption(data["protocol"])
        rows = data["rows"]
        if performance:
            st.dataframe(
                [
                    {
                        k: r[k]
                        for k in (
                            "Photo",
                            "Baseline seconds",
                            "Retest seconds",
                            "Retest candidates",
                        )
                    }
                    for r in rows
                ],
                hide_index=True,
            )
            g = data["gallery"]
            st.subheader("Synthetic visual gallery query benchmark")
            st.caption(g["protocol"])
            a, b, c = st.columns(3)
            a.metric("Media", f"{g['media']:,}")
            b.metric("Matching", f"{g['matching']:,}")
            c.metric("Page size", g["page_max"])
            st.dataframe(
                [
                    {"Page": name, "Median ms": row["median_ms"], "p95 ms": row["p95_ms"]}
                    for name, row in g["timings"].items()
                ],
                hide_index=True,
            )
        else:
            a, b, c = st.columns(3)
            total = sum(r["Selected targets"] for r in rows)
            a.metric(
                "Baseline selected matches", f"{sum(r['Baseline matches'] for r in rows)}/{total}"
            )
            b.metric("Development retest", f"{sum(r['Retest matches'] for r in rows)}/{total}")
            hold = data["holdout"]
            c.metric("Supplementary holdout", f"{hold['Matched']}/{hold['Selected targets']}")
            st.dataframe(
                [
                    {
                        k: r[k]
                        for k in (
                            "Photo",
                            "Selected targets",
                            "Baseline matches",
                            "Retest matches",
                            "Retest candidates",
                        )
                    }
                    for r in rows
                ],
                hide_index=True,
            )
            st.caption(
                "Selected matches use declared category/alias and IoU ≥ 0.5. This is not exhaustive accuracy, precision, mAP or probability calibration."
            )
        for r in [*rows, data["holdout"]]:
            st.markdown(f"[{r['Photo']}]({r['Source']}) · {r['Author']} · {r['License']}")
        st.divider()
        st.subheader("Historical diagnostics")
    for filename in [
        "multiscale-diagnostic.json",
        "coco-final-runtime.json",
        "optimized-benchmark.json",
        "ann-sweep.json",
    ]:
        file = root / filename
        if file.is_file():
            with st.expander(filename, expanded=filename.startswith("multiscale")):
                data = json.loads(file.read_text())
                if "detectors" in data:
                    summary = []
                    for detector, modes in data["detectors"].items():
                        for mode in ("global", "tiled"):
                            for metric in modes[mode]["metrics"]:
                                summary.append(
                                    {
                                        "Detector": detector,
                                        "Mode": mode,
                                        "Threshold": metric["threshold"],
                                        "Precision": metric["precision"],
                                        "Recall": metric["recall"],
                                        "F1": metric["f1"],
                                        "Median ms": modes[mode]["latency_ms"]["p50"],
                                    }
                                )
                    st.dataframe(summary, hide_index=True)
                    st.caption(data["protocol"])
                else:
                    st.json(data, expanded=False)
    st.info(
        "The 96% precision, recall and F1 goals are aspirational. No claim is made for arbitrary open-world images."
    )


def run():
    if "token" not in st.session_state:
        login()
        return
    api = Client(st.session_state["token"])
    with st.sidebar:
        st.title("◉ Visual")
        st.caption("LOCAL RECOGNITION")
        page = st.radio(
            "Workspace",
            list(range(len(PAGES))),
            format_func=lambda i: PAGES[i],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
    if PAGES[page] != "Live camera recognition" and st.session_state.get("live_camera_active"):
        stop_camera()
    if PAGES[page] != "Index management" and st.session_state.get("management_notice"):
        st.success(st.session_state.pop("management_notice"))
    try:
        if page == 0:
            overview(api)
        elif page == 1:
            library(api)
        elif page == 2:
            analysis(api)
        elif page == 3:
            analysis(api, True)
        elif page == 4:
            search(api)
        elif page == 5:
            categories(api, "objects")
        elif page == 6:
            categories(api, "scenes")
        elif page == 7:
            search(api, "keyword")
        elif page == 8:
            review(api)
        elif page == 9:
            model_management(api)
        elif page == 10:
            reports()
        elif page == 11:
            reports(True)
        elif page == 12:
            queue(api)
        elif page == 13:
            settings_page(api)
        elif page == 14:
            health_page(api)
        elif page == 16:
            management(api)
        elif page == 17:
            live_camera(api)
        else:
            integration_page(api)
    except APIError as e:
        if e.status == 401:
            st.session_state.clear()
            st.rerun()
        st.error("Backend request failed: " + str(e.status))


run()
