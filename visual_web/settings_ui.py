"""Human-readable session settings, model cards and restricted maintenance."""

import streamlit as st

from .client import APIError

MODEL_TITLES = {
    "open_vocabulary_owl": (
        "OWLv2 alternate broad-object source",
        "Pinned broad-vocabulary localization; automatic source policy preserves the baseline closed-object source.",
    ),
    "segmentation": (
        "SAM 2 object segmentation",
        "Pixel masks for selected localized regions on retained previews.",
    ),
    "generative": (
        "Local generative visual analysis",
        "Native Florence-2 concept proposals; grounding is required for new boxes.",
    ),
    "detector": (
        "Primary object detector",
        "Global and adaptive image tiles; conventional object categories.",
    ),
    "semantic": (
        "Semantic understanding",
        "Image/text embeddings and ranked concept, scene and material hypotheses.",
    ),
    "open_vocabulary": (
        "Extended object vocabulary",
        "Grounded additional objects and small accessory searches.",
    ),
    "detector_fast": (
        "Alternative R18 checkpoint",
        "Explicit diagnostic detector; not an automatic lower-quality mode.",
    ),
    "detector_v2": (
        "Alternative RT-DETR v2 checkpoint",
        "Explicit diagnostic option for model comparison.",
    ),
}


def preferences():
    return st.session_state.setdefault(
        "recognition_preferences",
        {"retain_preview": True, "detect_people": False, "ocr": False, "require_extended": False},
    )


def heading(title, description):
    st.title(title)
    st.caption(description)


def show_model_operation(status):
    state = status.get("state", "idle")
    if state == "idle":
        st.caption("No model maintenance operation active.")
        return
    name = MODEL_TITLES.get(status.get("model"), (status.get("model"), ""))[0]
    if state == "done":
        st.success(f"{name}: pinned files verified.")
    elif state == "failed":
        st.error(
            f"{name}: model unavailable or verification failed. Existing invalid weights must be repaired offline by the administrator."
        )
    else:
        st.info(
            f"{name}: {state}. Large weight downloads or checks may take time. No estimated progress percentage."
        )


@st.fragment(run_every=3)
def poll_model_admin(api, credential):
    status = api.get("admin/models/operation", headers={"X-Visual-Admin-Token": credential})
    if status["state"] not in ("verifying", "downloading"):
        st.rerun()
    show_model_operation(status)


def source_policy(policy):
    if not isinstance(policy, dict) or "available" not in policy:
        return
    st.caption(
        f"Automatic source specialization: {'available' if policy['available'] else 'unavailable; baseline fallback'}"
    )
    st.caption(f"Closed-object source: {policy.get('closed_source', 'Baseline')}")
    if policy.get("broad_source"):
        st.caption(f"Broad-object alternate source: {policy['broad_source']}")
    if policy.get("novel_closed_enabled") is False:
        st.caption("New closed-object proposals from the alternate source are not emitted.")
    st.caption(
        "Model availability is not a guarantee of correct detections; no quality-mode switch is required."
    )


def model_management(api):
    heading(
        "Model management",
        "Pinned local models. Installed manifests, active runtime and administrator-only maintenance.",
    )
    data = api.get("models")
    models = data.get("models", {})
    source_policy(data.get("source_specialization"))
    st.caption(
        "Manifest present indicates local files are registered, not a fresh checksum verification. Loaded indicates that the current backend has initialized the model."
    )
    cols = st.columns(2)
    for i, (key, model) in enumerate(models.items()):
        title, description = MODEL_TITLES.get(key, (key, "Pinned checkpoint"))
        with cols[i % 2]:
            with st.container(border=True):
                st.subheader(title)
                st.caption(description)
                installed = model.get("manifest_present", False)
                if installed and key in data.get("loaded", []):
                    st.success("Installed · loaded")
                elif installed:
                    st.info("Installed · not yet loaded")
                else:
                    st.warning("Not installed")
                st.text(model.get("id", ""))
                st.caption("Pinned revision: " + model.get("revision", "")[:12])
    settings = api.get("settings")
    st.subheader("Model maintenance")
    if not settings.get("model_admin_enabled"):
        st.info(
            "Shared model files are managed by the deployment administrator. To enable these controls, configure a separate administrator credential. Tenant API tokens cannot change global models."
        )
        return
    st.caption(
        "A separate administrator credential is required. Only pinned models can be verified or installed if missing. Loaded models cannot be removed or overwritten."
    )
    credential = st.text_input(
        "Administrator credential", type="password", key="model_admin_secret"
    )
    if not credential:
        return
    headers = {"X-Visual-Admin-Token": credential}
    try:
        status = api.get("admin/models/operation", headers=headers)
    except APIError as exc:
        if exc.status == 403:
            st.warning("Administrator credential rejected.")
            return
        raise
    key = st.selectbox("Model", list(models), format_func=lambda k: MODEL_TITLES.get(k, (k, ""))[0])
    busy = status.get("state") in ("verifying", "downloading")
    a, b = st.columns(2)
    action = None
    if a.button("Verify model files", disabled=busy):
        action = "verify"
    if b.button(
        "Install missing pinned model", disabled=busy or models[key].get("manifest_present")
    ):
        action = "ensure"
    if action:
        api.post("admin/models/operation", json={"model": key, "action": action}, headers=headers)
        st.rerun()
    if busy:
        poll_model_admin(api, credential)
    else:
        show_model_operation(status)


def settings_page(api):
    heading(
        "Settings",
        "Recognition preferences for this browser session; deployment limits are shown separately.",
    )
    prefs = preferences()
    with st.form("recognition_preferences_form"):
        st.subheader("Analysis defaults")
        keep = st.checkbox(
            "Store bounded private previews",
            prefs["retain_preview"],
            help="Required for visual galleries; originals are not retained.",
        )
        people = st.checkbox(
            "Include generic person boxes",
            prefs["detect_people"],
            help="Visual does not identify individuals. Face handles identity separately.",
        )
        ocr = st.checkbox("Recognize text with OCR", prefs["ocr"])
        required = st.checkbox(
            "Require extended vocabulary files",
            prefs["require_extended"],
            help="Fail clearly instead of accepting a base-only result if extended weights are missing.",
        )
        if st.form_submit_button("Save analysis defaults", type="primary"):
            st.session_state["recognition_preferences"] = {
                "retain_preview": keep,
                "detect_people": people,
                "ocr": ocr,
                "require_extended": required,
            }
            for prefix in ("image_", "video_"):
                for suffix in ("keep", "detectpeople", "ocr", "extended"):
                    st.session_state.pop(prefix + suffix, None)
            st.success(
                "Saved for this browser session; new analysis and force reindex use these defaults."
            )
    st.caption("The automatic recognition algorithm and default adaptive quality are unchanged.")
    data = api.get("settings")
    caps = api.get("capabilities")
    source_policy(caps.get("source_specialization"))
    st.subheader("Deployment limits")
    st.caption(
        "Read-only here: these settings protect all tenants and require deployment administration."
    )
    metrics = [
        ("Configured device", data.get("device", "auto").upper()),
        ("CPU threads", data.get("threads", 0)),
        ("Queue capacity", data.get("max_queue", 0)),
        ("Sampled video frames", data.get("max_frames", 0)),
        ("Image pixel limit", f"{data.get('max_pixels', 0) / 1e6:.0f} MP"),
        ("Upload limit", f"{caps.get('max_upload_bytes', 0) / 1024**2:.0f} MiB"),
        ("OCR languages", data.get("ocr_languages", "Not configured")),
        ("Recognition mode", "Automatic"),
    ]
    for i in range(0, len(metrics), 4):
        for col, (label, value) in zip(st.columns(4), metrics[i : i + 4]):
            col.metric(label, value)
    st.caption(
        "Visual uses the system theme. Tenant credentials are not displayed or editable here."
    )


def health_page(api):
    heading(
        "System health", "Live service readiness without exposing private paths or credentials."
    )
    health = api.request("GET", "/health")
    st.success("API responding" if health.get("status") == "ok" else "API status received")
    try:
        ready = api.request("GET", "/ready")
        st.success(
            "Core models and worker ready" if ready.get("ready") else "Core readiness not confirmed"
        )
    except APIError:
        st.warning("Backend not ready for new recognition jobs.")
    info = api.get("info")
    a, b = st.columns(2)
    a.metric("Version", info.get("version", "Unknown"))
    b.metric("Taxonomy", info.get("taxonomy_version", "Unknown"))
    model_data = api.get("models")
    st.caption(
        f"Runtime: {model_data.get('device', 'not loaded')}. {len(model_data.get('loaded', []))} loaded model(s)."
    )


def integration_page(api):
    heading("API & integration", "Connect external tools using the authenticated REST API.")
    caps = api.get("capabilities")
    a, b, c = st.columns(3)
    a.metric("Maximum batch", caps.get("max_batch", 0))
    b.metric("Upload limit", f"{caps.get('max_upload_bytes', 0) / 1024**2:.0f} MiB")
    c.metric("Recognition", "Automatic")
    st.write(
        "The API supports durable analysis, exact semantic search, incremental changes, private previews and tenant-scoped management."
    )
    st.link_button(
        "Open API documentation", "https://github.com/SchBenedikt/visual/blob/main/docs/API.md"
    )
