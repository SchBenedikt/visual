"""Standalone frontend. All inference, persistence and authorization live in the API."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from visual_web.client import APIError, Client
from visual_web.visualization import boxes_on_preview, crop_preview, inline_image, inline_json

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
    ("Overview", "Übersicht"),
    ("Media library", "Mediathek"),
    ("Image analysis", "Bildanalyse"),
    ("Video analysis", "Videoanalyse"),
    ("Semantic search", "Semantische Suche"),
    ("Objects & categories", "Objekte & Kategorien"),
    ("Scenes & activities", "Szenen & Aktivitäten"),
    ("OCR & text", "OCR & Text"),
    ("Recognition review", "Erkennungsprüfung"),
    ("Model management", "Modellverwaltung"),
    ("Accuracy evaluation", "Genauigkeit"),
    ("Performance", "Leistung"),
    ("Processing queue", "Warteschlange"),
    ("Settings", "Einstellungen"),
    ("System health", "Systemzustand"),
    ("API & integration", "API & Integration"),
]


def tr(en, de):
    return de if st.session_state.get("language") == "Deutsch" else en


def show(data, alt="Preview"):
    st.markdown(inline_image(data, alt), unsafe_allow_html=True)


def login():
    st.title("Visual")
    st.subheader(tr("Private visual intelligence.", "Private visuelle Intelligenz."))
    st.write(
        tr(
            "Connect with a tenant API token. All recognition stays on your backend.",
            "Melde dich mit einem Mandanten-API-Schlüssel an. Die Erkennung bleibt auf deinem Backend.",
        )
    )
    st.selectbox("Language / Sprache", ["English", "Deutsch"], key="language")
    with st.form("login"):
        token = st.text_input(tr("API token", "API-Schlüssel"), type="password")
        submit = st.form_submit_button(tr("Connect", "Verbinden"), type="primary")
    if submit:
        try:
            Client(token).get("info")
            st.session_state["token"] = token
            st.rerun()
        except (APIError, ValueError):
            st.error(tr("Connection or token rejected.", "Verbindung oder Schlüssel abgelehnt."))


def heading(title, description):
    st.title(title)
    st.caption(description)


def gallery(api, rows, columns=3):
    if not rows:
        st.caption(tr("No matching media.", "Keine passenden Medien."))
        return
    cols = st.columns(columns)
    for i, r in enumerate(rows):
        with cols[i % columns]:
            try:
                show(api.preview(r["id"]), r.get("display_name") or r["id"])
            except APIError as e:
                if e.status != 404:
                    raise
                st.caption(tr("No retained preview", "Keine gespeicherte Vorschau"))
            st.text(r.get("display_name") or r["id"])
            if "score" in r:
                st.caption(f"Score {r['score']:.3f}")


def overview(api):
    heading(
        tr("Overview", "Übersicht"),
        tr(
            "Your private visual index at a glance.",
            "Dein privater visueller Index auf einen Blick.",
        ),
    )
    data = api.get("overview")
    media = data["media"]
    jobs = data["jobs"]
    for col, name, count in zip(
        st.columns(4),
        [
            tr("Indexed media", "Indexierte Medien"),
            tr("Embeddings", "Vektoren"),
            tr("Queued", "Wartend"),
            tr("Completed jobs", "Fertige Jobs"),
        ],
        [media.get("done", 0), data["embedding_count"], jobs.get("queued", 0), jobs.get("done", 0)],
    ):
        col.metric(name, f"{count:,}")
    if not sum(media.values()):
        st.info(
            tr(
                "No indexed media yet. Start with Image analysis.",
                "Noch keine indexierten Medien; beginne mit Bildanalyse.",
            )
        )
    left, right = st.columns([2, 1])
    with left:
        st.subheader(tr("Top categories", "Häufigste Kategorien"))
        if data["categories"]:
            st.bar_chart(data["categories"], x="category", y="count", horizontal=True)
    with right:
        st.subheader(tr("Queue state", "Warteschlangenstatus"))
        st.dataframe([{"State": k, "Jobs": v} for k, v in jobs.items()], hide_index=True)
        if data["mean_seconds"]:
            st.metric(
                tr("Mean processing", "Mittlere Verarbeitungszeit"), f"{data['mean_seconds']:.2f} s"
            )
            st.caption(
                tr("Bounded sample: ", "Begrenzte Stichprobe: ") + str(data["duration_sample"])
            )
    st.divider()
    gallery(api, api.get("media", params={"limit": 6, "state": "done"})["results"])


def paged(api, endpoint, params=None, key="list"):
    cursor = st.session_state.get(key + "_cursor", "")
    result = api.get(endpoint, params=dict(params or {}, limit=12, after=cursor))
    a, b, c = st.columns(3)
    if a.button(tr("Previous", "Zurück"), key=key + "_prev", disabled=not cursor):
        history = st.session_state.get(key + "_history", [])
        st.session_state[key + "_cursor"] = history.pop() if history else ""
        st.rerun()
    if b.button(tr("Next", "Weiter"), key=key + "_next", disabled=not result.get("next_cursor")):
        history = st.session_state.setdefault(key + "_history", [])
        history.append(cursor)
        del history[:-50]
        st.session_state[key + "_cursor"] = result["next_cursor"]
        st.rerun()
    if c.button(tr("First page", "Erste Seite"), key=key + "_first"):
        st.session_state[key + "_cursor"] = ""
        st.session_state[key + "_history"] = []
        st.rerun()
    return result["results"]


def details(api, id, key="detail"):
    media = api.media(id)
    st.subheader(media.get("display_name") or id)
    st.caption(f"{media['state']} · {media.get('profile') or 'profile unavailable'}")
    if media["state"] != "done":
        st.info(
            tr(
                "Processing is asynchronous. Refresh when complete.",
                "Verarbeitung läuft asynchron. Nach Abschluss aktualisieren.",
            )
        )
        return
    rows = [r for r in media["predictions"] if r.get("box")]
    timestamps = media.get("frames", [])
    first = timestamps[0] if timestamps else None
    options = sorted({r["category"] for r in rows})
    selected = st.multiselect(
        tr("Categories", "Kategorien"), options, default=options, key=key + "cats"
    )
    controls = st.columns(3)
    boxes = controls[0].checkbox(tr("Boxes", "Rahmen"), True, key=key + "boxes")
    labels = controls[1].checkbox(tr("Labels", "Beschriftung"), True, key=key + "labels")
    uncertain = controls[2].checkbox(tr("Uncertain", "Unsichere"), True, key=key + "uncertain")
    rows = [p for p in rows if p["category"] in selected and (uncertain or not p.get("uncertain"))]
    frame_rows = [p for p in rows if p.get("timestamp") == first]
    detail = (media.get("analysis") or {}).get("frames", [])
    tiles = detail[0].get("tiles", []) if detail else []
    show_tiles = st.checkbox(
        tr("Display tile boundaries", "Kachelgrenzen"), False, key=key + "tiles"
    )
    left, right = st.columns([1.7, 1])
    with left:
        try:
            data = api.preview(id)
        except APIError as e:
            if e.status != 404:
                raise
            data = None
        if data:
            show(
                boxes_on_preview(
                    data,
                    frame_rows,
                    show_boxes=boxes,
                    show_labels=labels,
                    tiles=tiles if show_tiles else [],
                ),
                "Actual annotated result",
            )
            if first is not None:
                st.caption(f"Preview frame: {first:.3f} s")
        else:
            st.caption(
                tr(
                    "Preview not retained; use metadata below.",
                    "Vorschau nicht gespeichert; Metadaten unten.",
                )
            )
    with right:
        st.metric(tr("Localized detections", "Lokalisierte Erkennungen"), len(rows))
        tiny = [
            r
            for r in frame_rows
            if (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) < 0.01
        ]
        st.metric(tr("Small (<1% area) in preview", "Klein (<1% Fläche) in Vorschau"), len(tiny))
        if detail:
            st.metric(
                tr("Detector passes (first frame)", "Detektorlauf (erstes Frame)"),
                detail[0].get("detector_passes", 0),
            )
        if data and frame_rows:
            index = st.selectbox(
                tr("Inspect object crop", "Objektausschnitt prüfen"),
                range(len(frame_rows)),
                format_func=lambda i: (
                    f"{frame_rows[i]['category'].split('.')[-1]} · {frame_rows[i]['score']:.2f} · {frame_rows[i].get('source', 'global')}"
                ),
                key=key + "crop",
            )
            pred = frame_rows[index]
            show(crop_preview(data, pred["box"]), "Object crop from preview")
            st.caption(
                tr(
                    "Crop uses retained preview, not original resolution.",
                    "Ausschnitt aus Vorschau, nicht Originalauflösung.",
                )
            )
            st.json(
                {k: v for k, v in pred.items() if k not in ("revision", "model")}, expanded=False
            )
    st.caption(
        tr(
            "Scores are uncalibrated model scores, not probabilities. '?' marks uncertainty.",
            "Werte sind unkalibrierte Modellwerte, keine Wahrscheinlichkeiten. '?' markiert Unsicherheit.",
        )
    )
    st.dataframe(
        [
            {k: p.get(k) for k in ("category", "kind", "score", "source", "uncertain", "timestamp")}
            for p in media["predictions"]
        ],
        hide_index=True,
    )
    with st.expander(tr("Analysis metadata", "Analyse-Metadaten")):
        st.json(media.get("analysis", {}))
        st.json(media.get("ocr", []))
        st.markdown(inline_json(media), unsafe_allow_html=True)


def library(api):
    heading(
        tr("Media library", "Mediathek"),
        tr(
            "Server-side pages; no full-library loading.",
            "Serverseitige Seiten statt vollständiger Bibliothek.",
        ),
    )
    state = st.selectbox(
        tr("Status", "Status"), ["done", "pending", "running", "failed", "cancelled"]
    )
    layout = st.radio(tr("Layout", "Darstellung"), ["Grid", "List"], horizontal=True)
    rows = paged(api, "media", {"state": state}, key="lib_" + state)
    if layout == "Grid":
        gallery(api, rows)
    else:
        st.dataframe(rows, hide_index=True)
    if rows:
        id = st.selectbox(
            tr("Inspect media", "Medium prüfen"), [r["id"] for r in rows], key="inspect_media"
        )
        details(api, id, "lib_" + id)
        confirm = st.checkbox(
            tr(
                "Confirm metadata and preview deletion",
                "Löschen von Metadaten und Vorschau bestätigen",
            ),
            key="delete_" + id,
        )
        if st.button(
            tr("Delete from index", "Aus Index löschen"), disabled=not confirm, key="perform_delete"
        ):
            api.request("DELETE", "/api/v1/media/" + quote(id, safe=""))
            st.rerun()


def configuration(api, key):
    profile = st.selectbox(
        tr("Recognition profile", "Erkennungsprofil"),
        ["fast", "balanced", "accurate", "maximum"],
        index=1,
        key=key + "profile",
    )
    model_data = api.get("models").get("models", {})
    detectors = [
        k
        for k in ("detector", "detector_fast", "detector_v2")
        if k == "detector" or model_data.get(k, {}).get("manifest_present")
    ]
    detector = st.selectbox(tr("Detector", "Detektor"), detectors, key=key + "detector")
    keep = st.checkbox(
        tr("Retain bounded private JPEG preview", "Begrenzte private JPEG-Vorschau speichern"),
        True,
        key=key + "keep",
    )
    ocr = st.checkbox("OCR", False, key=key + "ocr")
    force = st.selectbox(
        tr("Tiling mode", "Kachelmodus"), ["auto", "off", "on"], key=key + "tilemode"
    )
    custom = ""
    size = budget = threshold = None
    with st.expander(tr("Advanced detection options", "Erweiterte Erkennungsoptionen")):
        if force == "on":
            size = st.number_input(
                tr("Tile size (pixels)", "Kachelgröße (Pixel)"),
                128,
                2048,
                384,
                64,
                key=key + "size",
            )
            budget = st.slider(tr("Tile pass budget", "Kachelbudget"), 2, 16, 4, key=key + "budget")
        if st.checkbox(
            tr("Override profile threshold", "Profil-Schwellenwert überschreiben"),
            key=key + "override",
        ):
            threshold = st.slider(
                tr("Object score threshold", "Objekt-Schwellenwert"),
                0.05,
                0.99,
                0.55,
                0.05,
                key=key + "threshold",
            )
        if model_data.get("open_vocabulary", {}).get("manifest_present"):
            custom = st.text_input(
                tr(
                    "Custom English labels (comma-separated)",
                    "Eigene englische Kategorien (Komma-getrennt)",
                ),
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
    }


def analysis(api, video=False):
    heading(
        tr("Video analysis", "Videoanalyse") if video else tr("Image analysis", "Bildanalyse"),
        tr(
            "Submit media to the durable queue. No models are loaded in this frontend.",
            "Medien an die dauerhafte Warteschlange senden. Keine Modelle im Frontend.",
        ),
    )
    key = "video_" if video else "image_"
    file = st.file_uploader(
        tr("Select local media", "Lokale Medien auswählen"),
        type=["mp4", "mov", "mkv", "webm", "avi"]
        if video
        else ["jpg", "jpeg", "png", "webp", "heic", "heif", "tif", "tiff", "bmp"],
        key=key + "upload",
    )
    config = configuration(api, key)
    compare = not video and st.checkbox(
        tr("Compare Fast and Maximum", "Fast und Maximum vergleichen"), key=key + "compare"
    )
    if video:
        st.caption(
            tr(
                "Sampled frames, not continuous tracking; preview represents the first sampled frame.",
                "Stichproben einzelner Frames, kein kontinuierliches Tracking. Vorschau des ersten Frames.",
            )
        )
    if st.button(
        tr("Analyze", "Analysieren"), type="primary", disabled=file is None, key=key + "start"
    ):
        if file.size > api.get("capabilities")["max_upload_bytes"]:
            st.error(tr("Upload too large.", "Datei zu groß."))
        else:
            digest = hashlib.sha256(file.getbuffer()).hexdigest()[:32]
            rows = []
            for profile in ["fast", "maximum"] if compare else [config["profile"]]:
                cfg = dict(config, profile=profile)
                if compare:
                    cfg.update(tiling="auto", tile_size=None, tile_budget=None)
                id = (
                    "web-"
                    + digest
                    + "-"
                    + hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
                )
                file.seek(0)
                rows.append(
                    api.post(
                        "analyze",
                        files={"file": (file.name, file, file.type or "application/octet-stream")},
                        data={"media_id": id, "configuration": json.dumps(cfg)},
                    )
                )
            st.session_state[key + "submitted"] = rows
    rows = st.session_state.get(key + "submitted", [])
    if rows:
        st.button(tr("Refresh processing", "Verarbeitung aktualisieren"), key=key + "refresh")
        if len(rows) > 1:
            for col, r in zip(st.columns(len(rows)), rows):
                with col:
                    details(api, r["media_id"], key + r["media_id"])
        else:
            details(api, rows[0]["media_id"], key + rows[0]["media_id"])


def search(api, mode="semantic"):
    heading(
        tr("Semantic search", "Semantische Suche")
        if mode == "semantic"
        else tr("OCR & text", "OCR & Text"),
        tr(
            "Local retrieval; similarity is not a probability.",
            "Lokale Suche; Ähnlichkeit ist keine Wahrscheinlichkeit.",
        ),
    )
    method = (
        st.radio(tr("Query", "Anfrage"), ["Text", "Image", "Similar media"], horizontal=True)
        if mode == "semantic"
        else "Keyword"
    )
    text = None
    file = None
    if method == "Image":
        file = st.file_uploader(
            tr("Query image", "Suchbild"), type=["jpg", "jpeg", "png", "webp"], key="search_image"
        )
    else:
        text = st.text_input(
            tr(
                "Media ID" if method == "Similar media" else "Search phrase",
                "Medien-ID" if method == "Similar media" else "Suchbegriff",
            ),
            key="search_" + mode,
        )
    limit = st.slider(tr("Results", "Ergebnisse"), 1, 24, 12, key="search_limit_" + mode)
    approximate = (
        st.checkbox(
            tr("Approximate ANN (explicit opt-in)", "Approximative ANN-Suche (optional)"),
            key="ann_opt",
        )
        if method == "Text"
        else False
    )
    if st.button(
        tr("Search", "Suchen"), key=mode + "go", type="primary", disabled=not (text or file)
    ):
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
        gallery(api, result["results"])
        if result["results"]:
            id = st.selectbox(
                tr("Inspect result", "Ergebnis prüfen"),
                [r["id"] for r in result["results"]],
                key=mode + "res",
            )
            details(api, id, mode + id)


def categories(api, kind):
    heading(
        tr("Objects & categories", "Objekte & Kategorien")
        if kind == "objects"
        else tr("Scenes & activities", "Szenen & Aktivitäten"),
        tr(
            "Browse model categories and inspect matching indexed media.",
            "Modellkategorien und passende Medien prüfen.",
        ),
    )
    endpoint = (
        kind if kind == "objects" else st.radio("Taxonomy", ["scenes", "tags"], horizontal=True)
    )
    rows = paged(api, endpoint, key=endpoint)
    if kind != "objects" and endpoint == "tags":
        rows = [
            r
            for r in rows
            if r["category"].startswith(("scene.", "activity.", "event.", "attribute."))
        ]
    st.dataframe(rows, hide_index=True)
    if rows:
        category = st.selectbox(tr("Category", "Kategorie"), [r["category"] for r in rows])
        gallery(api, paged(api, "media", {"category": category}, key="cat" + category))


def review(api):
    heading(
        tr("Recognition review", "Erkennungsprüfung"),
        tr(
            "Human category-level decisions are stored separately and survive reindexing.",
            "Menschliche Kategorieentscheidungen bleiben beim Neuindexieren erhalten.",
        ),
    )
    rows = paged(api, "media", {"state": "done"}, key="review")
    if not rows:
        return
    id = st.selectbox(tr("Media", "Medium"), [r["id"] for r in rows])
    details(api, id, "review_" + id)
    with st.form("correction"):
        category = st.text_input(tr("Category ID", "Kategorie-ID"), placeholder="object.animal.dog")
        action = st.radio(tr("Decision", "Entscheidung"), ["confirm", "reject"], horizontal=True)
        if st.form_submit_button(tr("Save correction", "Korrektur speichern"), type="primary"):
            api.post(
                "media/" + quote(id, safe="") + "/corrections",
                json={"category": category, "action": action},
            )
            st.rerun()
    st.write(tr("Correction history", "Korrekturverlauf"))
    st.dataframe(
        api.get("media/" + quote(id, safe="") + "/correction-history")["results"], hide_index=True
    )


def queue(api):
    heading(
        tr("Processing queue", "Warteschlange"),
        tr(
            "Durable jobs remain after frontend restart.",
            "Jobs bleiben nach Frontend-Neustart erhalten.",
        ),
    )
    st.button(tr("Refresh", "Aktualisieren"))
    rows = paged(api, "jobs", key="jobs")
    st.dataframe(rows, hide_index=True)
    cancel = [r["id"] for r in rows if r["state"] in ("queued", "running")]
    if cancel:
        id = st.selectbox(tr("Active job", "Aktiver Job"), cancel)
        if st.button(tr("Cancel job", "Job abbrechen"), type="secondary"):
            api.post("jobs/" + quote(id, safe="") + "/cancel")
            st.rerun()


def reports(performance=False):
    heading(
        tr("Performance", "Leistung") if performance else tr("Accuracy evaluation", "Genauigkeit"),
        tr(
            "Published measured diagnostics, not live or universal accuracy.",
            "Gemessene Diagnostik, keine universelle Genauigkeit.",
        ),
    )
    root = Path(__file__).resolve().parent / "reports"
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
        tr(
            "99.9% is aspirational. No claim is made for arbitrary open-world images.",
            "99,9 % sind ein Ziel. Keine Aussage über beliebige reale Bilder.",
        )
    )


def run():
    if "token" not in st.session_state:
        login()
        return
    api = Client(st.session_state["token"])
    with st.sidebar:
        st.title("◉ Visual")
        st.caption(tr("LOCAL RECOGNITION", "LOKALE ERKENNUNG"))
        st.selectbox("Language / Sprache", ["English", "Deutsch"], key="language")
        page = st.radio(
            tr("Workspace", "Arbeitsbereich"),
            list(range(len(PAGES))),
            format_func=lambda i: tr(*PAGES[i]),
            label_visibility="collapsed",
        )
        st.divider()
        if st.button(tr("Sign out", "Abmelden")):
            st.session_state.clear()
            st.rerun()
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
            heading(
                tr("Model management", "Modellverwaltung"),
                tr(
                    "Pinned local revisions; downloads are explicit administrator CLI operations.",
                    "Gepinnte lokale Revisionen; Downloads über Administrator-CLI.",
                ),
            )
            st.json(api.get("models"), expanded=True)
            st.code("visual download-models --model detector_fast\nvisual verify-models")
        elif page == 10:
            reports()
        elif page == 11:
            reports(True)
        elif page == 12:
            queue(api)
        elif page == 13:
            heading(
                tr("Settings", "Einstellungen"),
                tr(
                    "Server resource limits are administered via deployment configuration.",
                    "Serverlimits werden über Deployment-Konfiguration verwaltet.",
                ),
            )
            st.json(api.get("settings"))
            st.write(
                tr(
                    "Theme: use Streamlit's appearance menu. Per-job settings are on the analysis page.",
                    "Darstellung: Streamlit-Menü. Job-Einstellungen auf der Analyseseite.",
                )
            )
        elif page == 14:
            heading(
                tr("System health", "Systemzustand"),
                tr(
                    "Live API status without exposing secrets or paths.",
                    "Aktueller API-Status ohne Geheimnisse und Pfade.",
                ),
            )
            st.json(api.request("GET", "/health"))
            try:
                st.json(api.request("GET", "/ready"))
            except APIError:
                st.warning(tr("Backend not ready.", "Backend nicht bereit."))
            st.json(api.get("info"))
        else:
            heading(
                tr("API & integration", "API & Integration"),
                tr(
                    "Authenticated REST API for your own tools.",
                    "Authentifizierte REST-API für eigene Werkzeuge.",
                ),
            )
            st.json(api.get("capabilities"))
            st.code(
                'curl -H "Authorization: Bearer $VISUAL_CLIENT_TOKEN" http://localhost:8080/api/v1/info',
                language="bash",
            )
    except APIError as e:
        if e.status == 401:
            st.session_state.clear()
            st.rerun()
        st.error(tr("Backend request failed: ", "Backend-Anfrage fehlgeschlagen: ") + str(e.status))


run()
