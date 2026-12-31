# Configuration

Visual follows the Face project convention of separating core, service, UI,
native setup, and persistent deployment. See [installation](INSTALLATION.md)
for environment variables, hardware and backup; [API](API.md) for per-job
options and the single automatic quality mode; [web](WEB.md) for the UI.

Keep tokens in the ignored deployment environment. Model setup downloads
only explicitly pinned public weights; it checks existing manifests and
fails on corruption. The model and data volumes are separate, and the web
process never accesses them. Generic person output can be disabled per job;
Face identity analysis is a separate application and not a Visual dependency.

The English UI does not translate categories or navigation. Historical
German aliases and the multilingual semantic embedding model remain available
to API/search clients for backward compatibility. OCR language selection is
independent of interface language.
