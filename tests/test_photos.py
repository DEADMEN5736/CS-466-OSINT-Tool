"""Local photo copies: the report must not load people's photos from the target's site."""

from osint import photos

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 100


class Resp:
    def __init__(self, content_type, body):
        self.headers = {"Content-Type": content_type}
        self.content = body


class Fetcher:
    def __init__(self):
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        if url.endswith(".html"):
            return Resp("text/html", b"<html>not found</html>")
        return Resp("image/jpeg", JPEG)


def in_scope(url):
    return "x.edu" in url


def test_in_scope_photos_are_saved_through_the_scoped_fetcher():
    f = Fetcher()
    people = [{"name": "Ann Lee", "photo_url": "https://www.x.edu/a.jpg"},
              {"name": "Bo Ng", "photo_url": "https://cdn.other.com/b.jpg"},       # off-site: never fetched
              {"name": "Cy Park", "photo_url": "https://www.x.edu/missing.html"},  # not an image
              {"name": "Di Wu"}]
    updates, log, errors = photos.download_photos(people, f, in_scope)
    assert [u["name"] for u in updates] == ["Ann Lee"]
    assert open(updates[0]["photo_file"], "rb").read() == JPEG
    assert f.urls == ["https://www.x.edu/a.jpg", "https://www.x.edu/missing.html"]
    assert "saved 1" in log[0] and "1 hosted elsewhere" in log[0] and "1 failed" in log[0]


def test_existing_copies_are_reused_and_limit_applies():
    f = Fetcher()
    people = [{"name": f"P{i}", "photo_url": f"https://www.x.edu/{i}.jpg"} for i in range(5)]
    first, _, _ = photos.download_photos(people, f, in_scope, limit=2)
    assert len(first) == 2 and len(f.urls) == 2
    again, log, _ = photos.download_photos(people, f, in_scope, limit=0)
    assert len(again) == 2 and len(f.urls) == 2 and "reused 2" in log[0]  # no new requests
