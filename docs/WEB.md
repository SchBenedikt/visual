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
docker compose -f docker-compose.web.yml build
docker compose -f docker-compose.web.yml run --rm visual download-models
docker compose -f docker-compose.web.yml up -d
```

The backend port is not published by this Compose file; web binds loopback.
Optional models are explicitly downloaded by an administrator using
`visual download-models --model detector_fast`, `detector_v2` or
`open_vocabulary`. Recognition continues offline after validated weights are present.
The backend-only Compose remains supported. TrueNAS SCALE: use the same
two-service Compose specification with host-persistent data/model volumes,
user 10001 permissions and a restricted reverse proxy. No Docker socket mount.

## Supported workflows and limits

- Streamlit buffers the selected upload in frontend memory (64 MiB per file,
  configurable at deployment). Video decoding/processing itself is backend-staged
  and sampled; the frontend does not stream arbitrary-size source videos.

- Dashboard from tenant data, keyset-paginated media and categories, grid/list,
  image and sampled video submission, comparison, zoomable browser preview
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
- Session language is English/German (main labels; model taxonomy and diagnostics
  may remain English), appearance uses Streamlit theme. Millions-file browser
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
