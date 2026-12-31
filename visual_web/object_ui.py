"""Private object-centric recognition controls backed by authenticated routes."""

import math
from urllib.parse import quote

import streamlit as st

from .client import APIError
from .visualization import (
    boxes_on_preview,
    decode_preview,
    evidence_label,
    inline_image,
    mask_on_preview,
    raw_score_label,
    supported_or_legacy,
    valid_normalized_box,
)


def name(category):
    return str(category).rsplit(".", 1)[-1].replace("_", " ").capitalize()


def frame_label(timestamp):
    return "Image" if timestamp is None else f"Frame at {timestamp:.3f} s"


def show_image(data, alt):
    st.markdown(inline_image(data, alt), unsafe_allow_html=True)


def similarity_cards(results):
    if not results:
        st.info("No other indexed object regions matched.")
        return
    st.caption(
        "Cosine similarity compares image regions, not whole photographs. It is not a probability "
        "or an identity match. Results are limited to your indexed regions."
    )
    cols = st.columns(3)
    for i, row in enumerate(results[:24]):
        with cols[i % 3]:
            with st.container(border=True):
                st.write(name(row["category"]))
                try:
                    data = decode_preview(row.get("preview"))
                    # If the backend supplies the retained frame identity, the
                    # overlay is drawn only when the selected region belongs there.
                    if (
                        data
                        and (
                            "preview_timestamp" not in row
                            or row.get("preview_timestamp") == row.get("timestamp")
                        )
                        and valid_normalized_box(row.get("box"))
                    ):
                        # Search scores are similarity, not detector confidence;
                        # draw only the actual selected box without a raw-score label.
                        annotated = boxes_on_preview(
                            data, [row], show_labels=False, highlight_category=row["category"]
                        )
                        show_image(annotated, "Highlighted matching object region")
                    else:
                        st.caption("Matching frame preview or localized box unavailable.")
                except (ValueError, OSError):
                    st.caption("Matching preview unavailable.")
                score = row.get("score")
                if isinstance(score, (int, float)) and math.isfinite(score):
                    st.caption(f"Region similarity {score:.3f}")
                st.caption(frame_label(row.get("timestamp")))
                with st.expander("Reference"):
                    st.text(f"Media: {row['id']}\nRegion: {row['seq']}")


def object_intelligence(api, media_id, preview, *, key, first_timestamp, show_candidates=False):
    """Never store private search results in long-lived widget/session caches."""
    base = "media/" + quote(media_id, safe="")
    try:
        data = api.get(base + "/object-intelligence")
    except APIError as exc:
        # A frontend can be deployed before an older compatible backend is
        # upgraded. The pre-existing recognition detail remains useful.
        if exc.status in (404, 405, 422, 501):
            return
        raise
    generation = data.get("generation")
    all_objects = [r for r in data.get("objects", []) if valid_normalized_box(r.get("box"))]
    objects = [r for r in all_objects if show_candidates or supported_or_legacy(r)]
    st.subheader("Object intelligence")
    st.caption(
        "Inspect an individual recognized region, segment it, or compare its visual embedding "
        "with other indexed objects. These tools do not identify people."
    )
    if not objects:
        if all_objects:
            st.info(
                "No supported object regions in view. Enable Show all candidates to inspect raw regions."
            )
        else:
            st.info("No indexed object regions. Reanalyze older media to build its region index.")
    else:
        by_seq = {r["seq"]: r for r in objects}
        local_key = f"{key}_intelligence_{generation}"
        seq = st.selectbox(
            "Selected object",
            list(by_seq),
            format_func=lambda i: (
                f"{name(by_seq[i]['category'])} · {frame_label(by_seq[i].get('timestamp'))} · "
                f"Region {i}"
            ),
            key=local_key + "_object",
        )
        selected = by_seq[seq]
        preview_matches = bool(preview and selected.get("timestamp") == first_timestamp)
        visual_key = f"{local_key}_{seq}"
        current_mask = selected.get("mask")
        left, right = st.columns([1.5, 1])
        with right:
            st.write(name(selected["category"]))
            st.caption(raw_score_label(selected))
            st.caption(evidence_label(selected))
            st.caption(frame_label(selected.get("timestamp")))
            if selected.get("has_embedding"):
                st.success("Visual region embedding available")
            else:
                st.caption("No compatible region embedding. Reanalyze to build one.")
            if st.button(
                "Segment selected object",
                key=visual_key + "_segment",
                disabled=not preview_matches or not generation,
                use_container_width=True,
                help="Runs the pinned SAM 2 model on the retained first-frame preview.",
            ):
                try:
                    with st.spinner("Computing the selected object's pixel mask…"):
                        result = api.post(
                            base + f"/segments/{seq}", json={"generation": generation}
                        )
                    current_mask = result.get("mask")
                    if not current_mask:
                        st.info("No usable mask returned for this region.")
                except APIError as exc:
                    if exc.status == 401:
                        raise
                    if exc.status == 409:
                        st.warning(
                            "The media changed. Refresh its details and select an object again."
                        )
                        current_mask = None
                    elif exc.status in (404, 422, 429, 503):
                        st.warning(
                            "Segmentation unavailable. Verify that the retained preview and pinned "
                            "SAM 2 model are available, or retry when the recognition worker is free."
                        )
                    else:
                        raise
            if not preview_matches:
                st.caption(
                    "Segmentation requires the retained preview of this exact sampled frame."
                )
            else:
                st.caption(
                    "Preview-resolution mask only. Full-resolution originals are not retained."
                )
        with left:
            if preview_matches:
                if current_mask:
                    try:
                        masked = mask_on_preview(preview, current_mask)
                        show_image(masked, "Actual SAM 2 mask for the selected object region")
                        st.caption(
                            "Highlighted pixels are the returned SAM 2 segmentation. "
                            "Mask quality does not validate the object category."
                        )
                        quality = current_mask.get("quality")
                        if isinstance(quality, (int, float)) and math.isfinite(quality):
                            st.caption(f"SAM 2 mask quality (raw model estimate): {quality:.3f}")
                    except (ValueError, OSError):
                        st.warning(
                            "The mask does not match this preview. Showing only the detected box."
                        )
                        current_mask = None
                if not current_mask:
                    show_image(
                        boxes_on_preview(
                            preview,
                            [selected],
                            show_labels=False,
                            highlight_category=selected["category"],
                        ),
                        "Selected detection bounding box (no mask)",
                    )
            else:
                st.info("No retained preview for this exact region frame.")

        st.markdown("**Find visually similar objects**")
        category_only = st.checkbox(
            "Only the same recognized category", True, key=visual_key + "_category_only"
        )
        if st.button(
            "Find similar objects",
            key=visual_key + "_similar",
            disabled=not selected.get("has_embedding") or not generation,
            type="primary",
        ):
            try:
                with st.spinner("Comparing indexed object regions…"):
                    results = api.post(
                        "search/objects",
                        json={
                            "media_id": media_id,
                            "seq": seq,
                            "generation": generation,
                            "limit": 12,
                            "category_only": category_only,
                        },
                    )
                similarity_cards(results.get("results", []))
            except APIError as exc:
                if exc.status == 401:
                    raise
                if exc.status in (404, 409, 422):
                    st.warning(
                        "This region changed or has no compatible embedding. Refresh or reanalyze."
                    )
                else:
                    raise

        by_seq = {r["seq"]: r for r in objects}
        relations = []
        for relation in data.get("relations", []):
            subject = by_seq.get(relation.get("subject_seq"))
            target = by_seq.get(relation.get("object_seq"))
            if subject is not None and target is not None:
                relations.append(
                    {
                        "Subject": f"{name(subject['category'])} #{subject['seq']}",
                        "Geometric relation": str(relation["predicate"]).replace("_", " "),
                        "Object": f"{name(target['category'])} #{target['seq']}",
                        "Frame": frame_label(subject.get("timestamp")),
                    }
                )
        with st.expander(f"Geometric scene relations ({len(relations)})"):
            st.caption(
                "Derived from localized candidate geometry only: relative image position, overlap or "
                "containment. These are not verified real-world interactions, actions or identities."
            )
            if relations:
                st.dataframe(relations, hide_index=True)
            else:
                st.caption("No geometric relations indexed.")

    captions = data.get("captions", [])
    with st.expander(f"Generated visual hypotheses ({len(captions)})"):
        st.caption(
            "Local generative analysis can suggest new concepts. Captions and proposals may be wrong. "
            "Only independently grounded detections appear as localized object boxes."
        )
        if not captions:
            st.caption(
                "No generated captions: install the optional pinned model and reanalyze if needed."
            )
        for caption in captions:
            st.caption(frame_label(caption.get("timestamp")))
            st.text(str(caption.get("text", "")))
            proposals = caption.get("proposals", [])
            if proposals:
                st.write(
                    "Proposed concepts (not confirmed): " + ", ".join(str(p) for p in proposals)
                )
            if caption.get("model"):
                st.caption(str(caption["model"]) + " · " + str(caption.get("revision", ""))[:12])
