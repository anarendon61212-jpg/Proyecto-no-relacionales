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
