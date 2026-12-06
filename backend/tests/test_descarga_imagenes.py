import httpx
import pytest

from app import embeddings


def client_with(responses):
    """Cliente httpx falso que devuelve las respuestas en orden y guarda las peticiones."""
    requests = []

    def handler(request):
        requests.append(request)
        status, headers, content = responses[len(requests) - 1]
        return httpx.Response(status, headers=headers, content=content, request=request)

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


def test_descarga_con_user_agent_propio():
    client, requests = client_with([(200, {}, b"bytes")])
    assert embeddings.download_image("https://upload.wikimedia.org/a.jpg", client=client) == b"bytes"
    assert requests[0].headers["User-Agent"] == embeddings.IMAGE_USER_AGENT
    assert "python-httpx" not in requests[0].headers["User-Agent"]


def test_reintenta_ante_429_respetando_retry_after():
    client, requests = client_with([(429, {"Retry-After": "3"}, b""), (200, {}, b"ok")])
    esperas = []
    assert embeddings.download_image("https://x/a.jpg", client=client, sleep=esperas.append) == b"ok"
    assert len(requests) == 2 and esperas == [3.0]


def test_se_rinde_tras_los_reintentos():
    total = embeddings.IMAGE_DOWNLOAD_RETRIES + 1
    client, requests = client_with([(503, {}, b"")] * total)
    esperas = []
    with pytest.raises(httpx.HTTPStatusError):
        embeddings.download_image("https://x/a.jpg", client=client, sleep=esperas.append)
    assert len(requests) == total and esperas == [2.0, 4.0, 8.0]


def test_403_no_se_reintenta():
    client, requests = client_with([(403, {}, b"")])
    with pytest.raises(httpx.HTTPStatusError):
        embeddings.download_image("https://x/a.jpg", client=client, sleep=lambda s: None)
    assert len(requests) == 1


ORIGINAL = (
    "https://upload.wikimedia.org/wikipedia/commons/5/5d/Hanging_gardens_of_One_Central_Park%2C_Sydney.jpg"
    "?utm_source=commons.wikimedia.org&utm_campaign=imageinfo&utm_content=original"
)
THUMB = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5d/Hanging_gardens_of_One_Central_Park%2C_Sydney.jpg"
    "/500px-Hanging_gardens_of_One_Central_Park%2C_Sydney.jpg"
)


def test_candidatos_wikimedia_miniatura_y_original_sin_query():
    assert embeddings.download_candidates(ORIGINAL) == [THUMB, ORIGINAL.split("?")[0]]


def test_candidatos_otros_casos():
    assert embeddings.download_candidates("https://ejemplo.org/a.jpg?x=1") == ["https://ejemplo.org/a.jpg?x=1"]
    assert embeddings.download_candidates(THUMB) == [THUMB]
    svg = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Logo.svg"
    assert embeddings.download_candidates(svg)[0].endswith("/500px-Logo.svg.png")


def test_si_la_miniatura_falla_usa_la_original():
    client, requests = client_with([(404, {}, b""), (200, {}, b"original")])
    assert embeddings.fetch_image_bytes(ORIGINAL, client=client, sleep=lambda s: None) == b"original"
    assert [str(r.url) for r in requests] == [THUMB, ORIGINAL.split("?")[0]]


def test_usa_la_miniatura_si_responde():
    client, requests = client_with([(200, {}, b"mini")])
    assert embeddings.fetch_image_bytes(ORIGINAL, client=client) == b"mini"
    assert len(requests) == 1


def test_user_agent_configurable(monkeypatch):
    monkeypatch.setenv("IMAGE_USER_AGENT", "Mi-UA/1.0 (contacto)")
    client, requests = client_with([(200, {}, b"x")])
    embeddings.download_image("https://x/a.jpg", client=client)
    assert requests[0].headers["User-Agent"] == "Mi-UA/1.0 (contacto)"
