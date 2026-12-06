"""Generación de embeddings con sentence-transformers (consultas e ingesta)."""

from functools import lru_cache

from app.config import VECTOR_DIMENSIONS


class EmbeddingError(RuntimeError):
    """El modelo de embeddings no se pudo cargar o produjo un vector inválido."""


@lru_cache(maxsize=4)
def _load_model(model_name: str):
    # Import diferido: cargar torch es lento y solo hace falta al generar embeddings.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str, batch_size: int = 32) -> list[list[float]]:
    """Embeddings normalizados (norma 1) de varios textos, como listas de floats."""
    if not texts:
        return []
    try:
        model = _load_model(model_name)
        matrix = model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    except Exception as exc:  # Descarga fallida, modelo inexistente, falta de memoria...
        raise EmbeddingError(
            f"No se pudo generar el embedding con el modelo '{model_name}': {exc}"
        ) from exc

    vectors = [[float(value) for value in row] for row in matrix]
    if vectors and len(vectors[0]) != VECTOR_DIMENSIONS:
        raise EmbeddingError(
            f"El modelo '{model_name}' produce vectores de {len(vectors[0])} dimensiones, "
            f"pero el índice vectorial espera {VECTOR_DIMENSIONS}."
        )
    return vectors


def embed_query(text: str, model_name: str) -> list[float]:
    """Embedding normalizado de una consulta."""
    return embed_texts([text], model_name)[0]


def max_tokens(model_name: str) -> int:
    """Longitud máxima de entrada del modelo (tokens especiales incluidos); lo demás se trunca."""
    try:
        return int(_load_model(model_name).max_seq_length)
    except Exception as exc:
        raise EmbeddingError(f"No se pudo cargar el modelo '{model_name}': {exc}") from exc


def token_counter(model_name: str):
    """Función que cuenta los tokens de un texto con el tokenizador real del modelo (sin especiales)."""
    try:
        tokenizer = _load_model(model_name).tokenizer
    except Exception as exc:
        raise EmbeddingError(f"No se pudo cargar el modelo '{model_name}': {exc}") from exc

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count


# --- Imágenes (CLIP) -------------------------------------------------------------------

IMAGE_DOWNLOAD_TIMEOUT = 20  # segundos
# Wikimedia responde 403 a clientes que no se identifican con un contacto: exige un
# User-Agent propio con una URL o correo, no el genérico de la librería (python-httpx/...).
# Se usa la URL pública del repositorio, igual que backend/scripts/build_dataset.py.
IMAGE_USER_AGENT = "ProyectoRAG-NoSQL/1.0 (https://github.com/anarendon61212-jpg/Proyecto-no-relacionales)"
IMAGE_DOWNLOAD_RETRIES = 3  # reintentos ante 429/503 (límite de peticiones del servidor)
IMAGE_RETRY_STATUS = {429, 503}
# CLIP reduce cada imagen a 224 px: basta una miniatura. Wikimedia además restringe la
# descarga del archivo original a clientes automáticos; 500 px es un tamaño estándar suyo.
WIKIMEDIA_THUMB_WIDTH = 500
_WIKIMEDIA_PREFIX = "https://upload.wikimedia.org/wikipedia/"


class ImageLoadError(RuntimeError):
    """No se pudo descargar o abrir una imagen."""


def user_agent() -> str:
    """User-Agent de las descargas; IMAGE_USER_AGENT en .env permite agregar un contacto."""
    import os

    return os.getenv("IMAGE_USER_AGENT", "").strip() or IMAGE_USER_AGENT


def download_candidates(url: str) -> list[str]:
    """URLs a intentar, en orden: la miniatura de Wikimedia (si aplica) y luego la original.

    https://upload.wikimedia.org/wikipedia/commons/a/ab/Foto.jpg?utm...
    -> https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Foto.jpg/500px-Foto.jpg
    La url guardada en MongoDB no cambia: sigue siendo la identidad de la imagen.
    """
    base = url.split("?", 1)[0].split("#", 1)[0]
    if not base.startswith(_WIKIMEDIA_PREFIX):
        return [url]
    parts = base[len(_WIKIMEDIA_PREFIX):].split("/")
    # proyecto/h/hh/Archivo.ext (no una miniatura ya hecha)
    if len(parts) != 4 or parts[1] == "thumb":
        return [base]
    project, h1, h2, filename = parts
    thumb_name = f"{WIKIMEDIA_THUMB_WIDTH}px-{filename}"
    if filename.lower().endswith((".svg", ".tif", ".tiff")):
        thumb_name += ".png" if filename.lower().endswith(".svg") else ".jpg"
    thumb = f"{_WIKIMEDIA_PREFIX}{project}/thumb/{h1}/{h2}/{filename}/{thumb_name}"
    return [thumb, base]


def _retry_delay(response, attempt: int) -> float:
    """Segundos de espera: los que pide Retry-After, o 2, 4, 8... con un máximo de 30."""
    try:
        return min(float(response.headers.get("Retry-After", "")), 30.0)
    except ValueError:
        return min(2.0 ** (attempt + 1), 30.0)


def download_image(url: str, client=None, sleep=None) -> bytes:
    """Descarga una imagen con User-Agent propio, reintentando si el servidor pide esperar."""
    import time

    import httpx

    sleep = sleep or time.sleep
    headers = {"User-Agent": user_agent()}
    get = client.get if client is not None else httpx.get
    for attempt in range(IMAGE_DOWNLOAD_RETRIES + 1):
        response = get(url, headers=headers, timeout=IMAGE_DOWNLOAD_TIMEOUT, follow_redirects=True)
        if response.status_code in IMAGE_RETRY_STATUS and attempt < IMAGE_DOWNLOAD_RETRIES:
            sleep(_retry_delay(response, attempt))
            continue
        response.raise_for_status()
        return response.content
    raise AssertionError("inalcanzable")  # el último intento retorna o lanza


def fetch_image_bytes(url: str, client=None, sleep=None) -> bytes:
    """Prueba la miniatura y, si el servidor la rechaza (4xx), la imagen original."""
    import httpx

    candidates = download_candidates(url)
    for position, candidate in enumerate(candidates):
        try:
            return download_image(candidate, client=client, sleep=sleep)
        except httpx.HTTPStatusError as exc:
            is_last = position == len(candidates) - 1
            if is_last or not 400 <= exc.response.status_code < 500:
                raise
    raise AssertionError("inalcanzable")


def load_image(source: str):
    """Abre una imagen desde una URL http(s) o una ruta relativa a la raíz del repositorio."""
    from io import BytesIO

    from PIL import Image, UnidentifiedImageError

    from app.config import PROJECT_ROOT

    try:
        if source.startswith(("http://", "https://")):
            image = Image.open(BytesIO(fetch_image_bytes(source)))
        else:
            path = (PROJECT_ROOT / source).resolve()
            image = Image.open(path)
        return image.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ImageLoadError(f"No se pudo abrir la imagen '{source}': {exc}") from exc
    except Exception as exc:  # Errores de red de httpx (timeout, 404, DNS...).
        raise ImageLoadError(f"No se pudo descargar la imagen '{source}': {exc}") from exc


def _check_image_dimensions(vectors: list[list[float]], model_name: str) -> list[list[float]]:
    from app.config import IMAGE_VECTOR_DIMENSIONS

    if vectors and len(vectors[0]) != IMAGE_VECTOR_DIMENSIONS:
        raise EmbeddingError(
            f"El modelo '{model_name}' produce vectores de {len(vectors[0])} dimensiones, "
            f"pero el índice de imágenes espera {IMAGE_VECTOR_DIMENSIONS}."
        )
    return vectors


def embed_images(images: list, model_name: str) -> list[list[float]]:
    """Embeddings CLIP normalizados de imágenes PIL."""
    if not images:
        return []
    try:
        matrix = _load_model(model_name).encode(images, normalize_embeddings=True)
    except Exception as exc:
        raise EmbeddingError(f"No se pudo generar el embedding de imagen con '{model_name}': {exc}") from exc
    return _check_image_dimensions([[float(v) for v in row] for row in matrix], model_name)


def embed_image_query(text: str, model_name: str) -> list[float]:
    """Embedding CLIP de un texto, en el mismo espacio que las imágenes."""
    try:
        matrix = _load_model(model_name).encode([text], normalize_embeddings=True)
    except Exception as exc:
        raise EmbeddingError(f"No se pudo generar el embedding con el modelo '{model_name}': {exc}") from exc
    return _check_image_dimensions([[float(v) for v in row] for row in matrix], model_name)[0]
