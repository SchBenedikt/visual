# Visual web application

The Streamlit app is a separate API client, not an inference server. Run backend
and frontend under separate users/containers. It never directly accesses the
database or models. Each browser session authenticates using its tenant's
high-entropy token. The backend enforces every data authorization.

## Native start

Install the web extra, start the backend, then use a second terminal:

```bash
pip install -e '.[web]'
export VISUAL_WEB_API_URL=http://127.0.0.1:8080
streamlit run visual_web/app.py --server.address=127.0.0.1 \
  --server.port=8501 --server.headless=true --server.maxUploadSize=64 \
  --browser.gatherUsageStats=false
```

Open localhost:8501 and supply the matching tenant API token. This is not a
complete SSO or user-account system. For remote deployment use a trusted HTTPS
reverse proxy with WebSocket support, access restrictions, request limits,
secure cookies, and network authentication as appropriate. Never expose the
internal backend to untrusted networks. Set the API origin through server
configuration only, not a browser-controlled URL. Do not log tokens or place
them in URLs. No global cache holds authenticated tenant data. The frontend
uses bounded server-side pages and inline previews inside the session rather
than publishing private photographs to static media URLs.

## Docker Compose

Copy .env.example to .env and create a distinct strong token. Then:

```bash
docker compose -f docker-compose.web.yml up --build -d
```

The backend port is not published by this Compose file; web binds loopback.
The one-shot model setup verifies or downloads all six pinned default checkpoints.
Optional diagnostic detectors R18/R50v2 may still be explicitly downloaded.
Recognition continues offline after validated weights are present.
The backend-only Compose remains supported. TrueNAS SCALE: use the same
two-service Compose specification with host-persistent data/model volumes,
user 10001 permissions and a restricted reverse proxy. No Docker socket mount.

## Supported workflows and limits

- Streamlit buffers the selected upload in frontend memory (64 MiB per file,
  configurable at deployment). Video decoding/processing itself is backend-staged
  and sampled; the frontend does not stream arbitrary-size source videos.

- Dashboard from tenant data, keyset-paginated media and categories, grid/list,
  automatic multi-image and sampled video submission, scrollable magnified browser preview
  and crop inspection, tile-boundary toggles, raw model provenance and scores.
- Authenticated text/image/similar-media semantic search and keyword/OCR search,
  category-level confirmation/rejection and audit history, deletion confirmation,
  durable job refresh/cancel, read-only model status, config and health.
- Evaluation reports display real saved JSON rather than placeholder numbers.
- JPEG previews are opt-in, metadata-stripped, at most 960 px and 256 KiB;
  no originals are retained. The first sampled frame is the video preview.
  Original-resolution crop inspection requires re-upload/local original;
  do not infer missing data from a small preview.
- No arbitrary model downloads, model removal, OIDC, continuous video tracking,
  pixel-level annotation/editor, OCR editing, administrative writes to runtime
  settings, full-resolution upload retention, or background frontend model jobs.
  The explicit admin CLI remains the correct place to manage model files.
- The UI is English only, with one automatic quality mode. Person boxes can
  be hidden and are not requested by default. Localized objects and unlocalized
  material/scene hypotheses are displayed separately. Appearance uses Streamlit theme. Millions-file browser
  loading is bounded to 12 items per page; frontend latency at one million real
  files is not measured. Server-side pagination avoids transferring all records.

## Reproduce screenshots

Use an isolated demo tenant with no private media. Start the native services,
install Playwright and appropriate Chromium, set VISUAL_SCREENSHOT_TOKEN to
that demo tenant's token, then run:

```bash
python -m scripts.capture_web_screenshots --chromium /usr/bin/chromium
```

The demo input (docs/assets/demo/park.jpg) is an AI-generated synthetic photograph
created for this project. The tool submits it to the real backend and captures
rendered output. It is not benchmark ground truth.

## Batch image analysis, inspection and downloads

Select one or more images in **Image analysis** (the backend's advertised
batch and per-file byte limits are displayed). Browser batches are additionally
limited to 256 MiB at submission; selected files may already be buffered by
Streamlit, so use the bounded CLI for very large collections. Oversized and empty inputs
are not uploaded, identical inputs with the same configuration are
deduplicated, and the actual batch response reports accepted and rejected
items separately. Video submission remains single-file. Inspect one
accepted image at a time; all other accepted jobs continue independently
in the Processing queue. The selected active job polls every two seconds.
A submission state is not a final inference result.

On completed media, use **Preview** to switch between original *retained
preview* and actual annotations, and **Preview zoom** for scrollable
100–300% magnification. This cannot recover details lost by retained JPEG
downsampling. Category filters, provisional-evidence control, localized
counts, distinct category counts, recorded processing duration, selected
object crops, masks and geometric relations remain separate from image-level
scene/material/caption hypotheses. Stored OCR text and word raw confidence
are displayed separately. No calibrated probabilities are manufactured.

**Export analysis** downloads private JSON and CSV for all indexed
predictions, not only the selected category. CSV contains recognition and
OCR word rows with normalized boxes where available (no invented boxes).
**Download annotated preview** encodes exactly the retained frame and
current overlay controls into JPEG. The original source file is never
reconstructed or retained. The app uses inline data downloads to avoid
publishing tenant media via a public static file route. Large metadata
exports exceeding the 2 MiB inline limit remain available via the
authenticated metadata export API.

The **Accuracy evaluation** and **Performance** pages show compact cards
generated from actual archived paired COCO, independent event and
visibility-only evaluations. The grouped report displays measured
precision/recall/F1/AP, object size breakdown and explicit unmeasured
targets, resource timings and source archive SHA-256. It clearly distinguishes
selected-target matches, sampled judgments and a display-only visibility
change from a new detection improvement. Rebuild the packaged cards with:

```bash
python -m scripts.summarize_product_benchmarks
```

![Actual measured report dashboard](assets/screenshots/product-benchmark.jpg)

The screenshot is an actual browser capture of the bundled evaluation
archives in an isolated demo backend. It is not a new inference run.
With a demo backend/frontend listening on loopback and Playwright installed:

```bash
export VISUAL_SCREENSHOT_TOKEN="<isolated demo tenant's token>"
python -m scripts.capture_product_screenshot --chromium /usr/bin/chromium
```

For a separate browser-level integration smoke test, run the following
with the project's development/web dependencies and Playwright. It
creates a temporary local fixture service and verifies real multi-upload,
completion, JSON/CSV/image exports, and original preview switching. The
fixture returns deterministic synthetic detections, so this is not a
model-quality benchmark.

```bash
python -m scripts.check_product_browser --chromium /usr/bin/chromium
```

## Index management and live processing

On **Image analysis** or **Video analysis**, submitting a file starts a
durable job. The same page automatically refreshes every two seconds until
a terminal state, then displays the result without a tab switch or manual
refresh. Status cards report actual stage, frame counts when known, completed
detector passes and elapsed time. The **Processing queue** optionally refreshes
tenant counts and the selected job page every three seconds. Navigation
unmounts the polling fragment; completed analysis stops the automatic poll.
Cancel requests are cooperative between model passes.

The **Media library** has selected-item deletion and preview cleanup (bounded
to a page, API supports up to 100), individual metadata deletion and
force-reindex with exact original re-upload. **Index management** allows
clearing retained previews and terminal job history, and a separate danger
zone for tenant reset. Prepare a plan to view affected counts and type
`RESET INDEX` exactly. If anything changes, prepare a new plan. Corrections
and history are deleted by reset, but retained when reindexing an original.
Original photos, other tenants and shared models are never touched.

**Live camera recognition** is opt-in. Click Start camera, permit the browser
camera, take a photo and explicitly recognize the captured frame. Stop camera
removes the widget and displayed result; navigating away also clears them.
The backend handles one frame at a time and prioritizes indexed jobs. It uses
the same automatic accuracy-first models, no face identity analysis, and
does not store a live frame in the index or staging spool. Neither continuous
AI tracking nor realtime frame rates are claimed. A frame already processing
will finish; no subsequent samples are scheduled. Camera access requires
localhost or HTTPS. The browser permission is not delegated to an external
camera service, and fake-camera validation uses a synthetic Y4M file only.

![Actual backend progress](assets/screenshots/processing-live.jpg)
![Actual synthetic camera snapshot result](assets/screenshots/camera-recognition.jpg)
![Actual reset plan and typed confirmation](assets/screenshots/index-management.jpg)

For reproducibility, run the synthetic-only browser diagnostic with a local
fake-camera stream created from the public demo image (do not use a physical
camera or personal photos):

```bash
ffmpeg -loop 1 -i docs/assets/demo/park.jpg -t 2 -r 5 \
  -vf scale=960:640 -pix_fmt yuv420p -f yuv4mpegpipe /tmp/visual-fake-camera.y4m
python -m scripts.capture_management_screenshots \
  --chromium /usr/bin/chromium --fake-camera /tmp/visual-fake-camera.y4m \
  --output /tmp/visual-management-screens
```

Set `VISUAL_SCREENSHOT_TOKEN` to a new isolated demo tenant's token and run
the local backend/frontend first. Tests capture actual automatic analysis,
camera result, stop behavior and the reset confirmation screen.

## Visual-first gallery and score interpretation

Category search shows indexed English labels and the exact number of matching
media. Select an object and navigate all results with keyset Next/Previous
controls; each page is at most twelve images. Gold boxes highlight only the
selected category on the actual retained preview frame. Image-level tags
and scenes/materials have no location, and results whose preview was not
retained are shown as placeholders. Files are not reconstructed from names.
Open any visual card to inspect scores and category corrections. Filenames
can be explicitly shown as optional information.

A numeric Grounding DINO raw value of 0.40 does **not** mean a 40% chance
of correctness. Dashed boxes mark uncertain/competing candidates. Actual
cross-pass or cross-detector localization evidence is described without
equating it to independent verification. False positives remain possible.
Use Confirm/Reject to review a category; corrections are stored separately.

Settings has real browser-session recognition defaults, with deployment
limits clearly read-only. Model management has status cards (manifest
present is not freshly verified) and optional administrator actions; a
deployment owner may configure a distinct admin credential to verify or
install pinned missing checkpoints. No tenant can modify global model
files using only their tenant token. Invalid existing files need offline
repair; loaded model files cannot be removed or overwritten here.

![Actual selected-object gallery](assets/screenshots/selected-object-gallery.jpg)
![Actual model cards](assets/screenshots/model-cards.jpg)
![Actual session settings](assets/screenshots/settings-cards.jpg)

The synthetic-only Playwright test `scripts/capture_gallery_screenshots.py`
submits the public AI demonstration/crop, duplicates its indexed metadata
to test both pages, checks actual selected-category overlay cards and
opens a result. It also checks persisted browser-session preferences and
optional admin verification. The separate real-event metrics use only real
licensed photographs, with no identifiable source images in this repo.
