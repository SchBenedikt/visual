# Security and privacy

No external inference: only explicit model download uses internet. Service
process does not fetch caller URLs or accept caller-controlled filesystem paths.
Images are staged at random local filenames, byte/pixel limited; FFmpeg uses
a small explicit video demuxer allowlist, local protocol whitelist, timeouts,
duration/frame bounds and process thread limits. Use container isolation and
security-patched media decoders for hostile files; parsing media is not risk-free.
No remote model code/pickle weights. Treat local model/index directories as
administrator-owned; FAISS binary files are not safe to load from untrusted sources.

Each API request is authenticated before multipart processing. Bearer secrets
are server-side, separate by tenant, TLS-required outside loopback, and must
not be logged. Do not expose service directly to the internet. Tenant-scoped
primary keys/joins, result reuse, correction, search, OCR and sync prevent
cross-tenant records; authorization tests use synthetic accounts. This does
not implement arbitrary per-file access control: the consuming application
must verify current permissions, deletion, and revocation. Do not use global
administrator tokens for untrusted clients. API access logs are disabled in
native service; application errors omit private payloads. Metrics are tenant
scoped; admin access to the underlying data is sensitive. No face identity,
ethnicity, medical or other sensitive inferred personal characteristics.

Bounded queue, upload and rate policies help with resource exhaustion but
are not a complete internet-facing abuse defense. Configure a reverse-proxy
body/concurrency cap and disk quotas. One worker per directory; separate
tenant processes are an option for hard resource isolation. Source files are
temporarily retained while waiting and removed after terminal processing;
crash cleanup runs on restart. SQLite metadata and derived OCR/embeddings
can remain sensitive. No external privacy claims or formal penetration audit
have been made. Report vulnerabilities privately to maintainers rather than
posting exploitable details in public issues.

## Dependency audit snapshot (2026-12-31)

The initial audit identified vulnerabilities in Transformers 4.57.6,
PyTorch 2.9.1, pytest 8.4.2 and setuptools 78.1.0; these were upgraded and
the real inference/API tests rerun. Final resolved dependency audit has one
unfixed advisory, [CVE-2026-137940](https://www.cve.org/CVERecord?id=CVE-2026-137940),
specific to Pillow ImageMath arithmetic; this application does not invoke that
API. It remains tracked, not waived for unrelated software. CI may use a
narrow documented exception only for this exact advisory and should fail on
new ones. Never use blanket audit exceptions.

### Destructive management and camera snapshots

Index management requires the authenticated tenant token. The reset preview
is a tenant-bound, revision/count/epoch-specific plan; exact confirmation is
required and a stale plan is rejected. Reset is logical deletion, not a
guarantee of secure erasure from WAL pages, prior immutable ANN files or
backups. The internal retirement queue only processes generated, path-checked
spool files, after current worker use. All external originals and other
tenant records are outside management scope.

Live camera recognition starts only through explicit browser interaction.
The UI uses Streamlit's local camera widget and an authenticated backend
request; no third-party camera relay, no face identity processing, no
permanent live-media index. Requests are bounded by byte/pixel and concurrency
limits and multipart temporary files are closed. Use HTTPS or localhost.
The displayed snapshot is session-local and cleared on Stop/navigation;
browser and infrastructure operators remain responsible for their own
retention settings. This is a manual sampled camera mode, not a background
continuous stream.

### Visual gallery and shared model administration

Gallery responses are authenticated, tenant-scoped, bounded to twelve
previews and returned private/no-store. Only selected-category positions
for the retained preview frame are included, and no external source is
fetched. Preview bytes are validated and keep the original private-session
delivery model.

Optional model maintenance requires a separate deployment administrator
credential (`VISUAL_ADMIN_TOKEN`) and tenant bearer token. A tenant bearer
alone never authorizes shared model changes. Admin verification and
install-missing are limited to pinned checkpoint IDs through the existing
safe model loader, one operation at a time. No arbitrary URLs, remote
Python code, loaded-model replacement, deletion, or global setting writes.
Keep the admin token out of URLs, logs and public screenshots. Do not run
out-of-band model maintenance concurrently; invalid installed manifests
must be repaired offline by the administrator. Downloading can use network
access only after explicit admin action; no photo is sent to the model host.
