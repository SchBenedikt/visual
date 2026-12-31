# Face and Nextcloud integration

Visual and Face are complementary independently deployable services. A client
assigns stable media IDs (e.g. installation-local Nextcloud storage/file ID
plus an owner/access-scope prefix), submits the same authorized content to both,
and joins the two response records by its own ID mapping. Never join on filename
or assume Face's image_path is a globally stable file identity. For current
Face API conventions see its [Service documentation](https://github.com/SchBenedikt/face/blob/main/docs/SERVICE.md).

A Nextcloud connector should run server-side, enumerate files **as the requesting
user** (Files APIs, not a global scan of data/), verify read access before upload
or search-result visibility, and map each user/security boundary to a distinct
Visual tenant. A separate service token per scope is the simplest conservative
design. Shared folders need explicit viewer authorization, not shared hash lookup.
Do not expose a server token in an iOS client. Route through an authenticated
Nextcloud endpoint; check live file permissions for every media ID returned,
especially after share revocation. Delete metadata on delete, reset and
permission loss. Use file IDs and modification notifications, and submit new
bytes when a file changes. Process the /sync/changes cursor in pages; consume
all upsert/delete entries and remember cursor only after local transaction.
When integrating Photos, Recognize, Memories or Photos Apple, begin with a
synthetic two-account test and a small set of non-sensitive images. Never touch
the production file tree from this service. The [Nextcloud security guidance](https://docs.nextcloud.com/server/latest/developer_manual/prologue/security.html)
applies to the connector. No Nextcloud plugin or direct Apple integration is
included; feasibility is API-level, not a claim of deployed interoperability.
