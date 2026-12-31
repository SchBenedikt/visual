import httpx

from visual_service.client import index, media_paths


def test_directory_index_skips_symlinks_and_batches(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"a")
    (tmp_path / "b.png").write_bytes(b"b")
    (tmp_path / "ignored.txt").write_bytes(b"x")
    (tmp_path / "link.jpg").symlink_to(tmp_path / "a.jpg")
    assert [p.name for p, _ in media_paths(tmp_path)] == ["a.jpg", "b.png"]
    seen = []

    def mock(request):
        if request.url.path == "/api/v1/capabilities":
            return httpx.Response(200, json={"max_batch": 2})
        assert request.url.path == "/api/v1/analyze/batch"
        body = request.read().decode()
        assert "a.jpg" in body and "b.png" in body and "link.jpg" not in body
        assert 'name="ids"' in body
        assert 'name="force_reindex"' in body and "\r\n\r\ntrue\r\n" in body
        seen.append(body)
        return httpx.Response(202, json={"results": []})

    with httpx.Client(
        base_url="http://127.0.0.1:8080", transport=httpx.MockTransport(mock)
    ) as client:
        index(client, tmp_path, force_reindex=True)
    assert len(seen) == 1
