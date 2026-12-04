"""Estrategias de chunking: sentence-aware, semantic y fixed-size (línea base).

Parámetros según el plan de la Persona C (docs/persona-c-dataset-y-chunking.md):
- sentence-aware: máximo 5 oraciones por chunk, 1 oración de solapamiento.
- semantic: corta cuando la similitud coseno entre oraciones consecutivas cae por
  debajo de 0.80, con un mínimo de 2 y un máximo de 8 oraciones por chunk.
- fixed-size: ventanas de tokens con solapamiento; es la línea base del experimento.

Límite de tokens: el modelo de embeddings trunca la entrada sin avisar (128 tokens en
paraphrase-multilingual-MiniLM-L12-v2). Por eso ningún chunk supera `max_tokens` menos los
2 tokens especiales que agrega el modelo, medido con el tokenizador real que pasa la
ingesta (`count_tokens`). Sin tokenizador se usa una aproximación (palabras y signos).

Tratamiento del texto:
- Oraciones: terminan en . ! ? … seguidos de espacio y mayúscula, signo de apertura o dígito
  (así "3.5" no corta). Abreviaturas como "Sr." o "EE. UU." seguidas de mayúscula sí cortan.
- Saltos de línea: cada línea es una unidad aparte, así títulos y elementos de listas sin
  punto final no se pegan a la oración siguiente.
- Una oración que por sí sola excede el límite se parte en ventanas de palabras.
"""

import re
from collections.abc import Callable

CHUNKING_VERSION = "3.0"
MAX_TOKENS = 128  # max_seq_length del modelo de embeddings, tokens especiales incluidos.
SPECIAL_TOKENS = 2  # [CLS]/<s> y [SEP]/</s>.

FIXED_SIZE = {"solapamiento_tokens": 24}
SENTENCE_AWARE = {"max_oraciones": 5, "solapamiento_oraciones": 1}
SEMANTIC = {
    "umbral_similitud": 0.80,
    "comparacion": "oraciones consecutivas (coseno)",
    "min_oraciones": 2,
    "max_oraciones": 8,
}

ESTRATEGIAS = ("fixed-size", "sentence-aware", "semantic")
# fixed-size entra al experimento como línea base, como pidió el profesor.
ESTRATEGIAS_EXPERIMENTO = ESTRATEGIAS

TokenCounter = Callable[[str], int]
Embedder = Callable[[list[str]], list[list[float]]]

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+(?=[\"'«“¿¡(\[A-ZÁÉÍÓÚÑÜ0-9])")
_APPROX_TOKEN = re.compile(r"\w+|[^\w\s]")


def approx_tokens(text: str) -> int:
    """Aproximación sin tokenizador: palabras y signos. Subestima en idiomas con subpalabras."""
    return len(_APPROX_TOKEN.findall(text))


def parametros(estrategia: str, max_tokens: int = MAX_TOKENS) -> dict:
    """Parámetros efectivos de una estrategia, para guardarlos junto a cada chunk."""
    valores = {"fixed-size": FIXED_SIZE, "sentence-aware": SENTENCE_AWARE, "semantic": SEMANTIC}
    if estrategia not in valores:
        raise ValueError(f"Estrategia desconocida: {estrategia}. Usa una de {', '.join(ESTRATEGIAS)}.")
    return {"version": CHUNKING_VERSION, **valores[estrategia], "max_tokens": max_tokens}


def _budget(max_tokens: int) -> int:
    return max_tokens - SPECIAL_TOKENS


def _word_windows(text: str, count: TokenCounter, budget: int, overlap_tokens: int = 0) -> list[str]:
    """Ventanas de palabras cuyo conteo de tokens no supera `budget`, con solapamiento aproximado."""
    words = text.split()
    sizes = [count(word) for word in words]
    windows: list[str] = []
    start = 0
    while start < len(words):
        end, used = start, 0
        while end < len(words) and (used + sizes[end] <= budget or end == start):
            used += sizes[end]
            end += 1
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        # Retrocede hasta cubrir `overlap_tokens`, sin volver al inicio de la ventana.
        back, covered = end, 0
        while back - 1 > start and covered + sizes[back - 1] <= overlap_tokens:
            back -= 1
            covered += sizes[back]
        start = back
    return windows


def fixed_size_chunks(
    text: str, count: TokenCounter = approx_tokens, max_tokens: int = MAX_TOKENS
) -> list[str]:
    """Ventanas de tokens que se solapan `solapamiento_tokens`, sin mirar dónde acaban las oraciones.

    El solapamiento nunca pasa de un cuarto de la ventana, para que cada ventana avance.
    """
    budget = _budget(max_tokens)
    return _word_windows(text, count, budget, min(FIXED_SIZE["solapamiento_tokens"], budget // 4))


def split_sentences(
    text: str, count: TokenCounter = approx_tokens, max_tokens: int = MAX_TOKENS
) -> list[str]:
    """Divide en oraciones (y líneas); una oración que excede el límite se parte en ventanas."""
    sentences = []
    for line in text.splitlines():
        for sentence in _SENTENCE_BOUNDARY.split(line.strip()):
            sentence = " ".join(sentence.split())
            if not sentence:
                continue
            if count(sentence) > _budget(max_tokens):
                sentences.extend(_word_windows(sentence, count, _budget(max_tokens)))
            else:
                sentences.append(sentence)
    return sentences


def _group(
    sentences: list[str],
    count: TokenCounter,
    max_tokens: int,
    max_sentences: int,
    overlap: int = 0,
    breaks: set[int] | None = None,
    min_sentences: int = 1,
) -> list[str]:
    """Agrupa oraciones consecutivas en chunks.

    Cierra el chunk al llegar a `max_sentences`, si la siguiente oración haría pasar el
    límite de tokens, o en un índice de `breaks` (cambio de tema) cuando el chunk ya tiene
    `min_sentences`. Las últimas `overlap` oraciones se repiten al inicio del siguiente.
    """
    breaks = breaks or set()
    budget = _budget(max_tokens)
    chunks: list[str] = []
    current: list[str] = []
    for index, sentence in enumerate(sentences):
        candidate = " ".join([*current, sentence])
        full = len(current) >= max_sentences or count(candidate) > budget
        topic_change = index in breaks and len(current) >= min_sentences
        if current and (full or topic_change):
            chunks.append(" ".join(current))
            # El solapamiento solo se aplica si deja avanzar y cabe en el límite.
            keep = current[-overlap:] if overlap and len(current) > overlap else []
            while keep and count(" ".join([*keep, sentence])) > budget:
                keep = keep[1:]
            current = list(keep)
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def sentence_aware_chunks(
    text: str, count: TokenCounter = approx_tokens, max_tokens: int = MAX_TOKENS
) -> list[str]:
    return _group(
        split_sentences(text, count, max_tokens),
        count,
        max_tokens,
        max_sentences=SENTENCE_AWARE["max_oraciones"],
        overlap=SENTENCE_AWARE["solapamiento_oraciones"],
    )


def semantic_chunks(
    text: str, embed: Embedder, count: TokenCounter = approx_tokens, max_tokens: int = MAX_TOKENS
) -> list[str]:
    """Corta antes de la oración i+1 si su similitud con la oración i es menor que el umbral.

    `embed` debe devolver vectores normalizados: así el producto punto es la similitud coseno.
    """
    sentences = split_sentences(text, count, max_tokens)
    breaks: set[int] = set()
    if len(sentences) > 1:
        vectors = embed(sentences)
        for i in range(len(sentences) - 1):
            similarity = sum(a * b for a, b in zip(vectors[i], vectors[i + 1]))
            if similarity < SEMANTIC["umbral_similitud"]:
                breaks.add(i + 1)
    return _group(
        sentences,
        count,
        max_tokens,
        max_sentences=SEMANTIC["max_oraciones"],
        breaks=breaks,
        min_sentences=SEMANTIC["min_oraciones"],
    )


def chunk_text(
    text: str,
    estrategia: str,
    embed: Embedder | None = None,
    count: TokenCounter = approx_tokens,
    max_tokens: int = MAX_TOKENS,
) -> list[str]:
    """Interfaz común: devuelve los chunks del texto, en orden, con la estrategia indicada."""
    if estrategia == "fixed-size":
        return fixed_size_chunks(text, count, max_tokens)
    if estrategia == "sentence-aware":
        return sentence_aware_chunks(text, count, max_tokens)
    if estrategia == "semantic":
        if embed is None:
            raise ValueError("La estrategia semantic necesita una función de embeddings.")
        return semantic_chunks(text, embed, count, max_tokens)
    raise ValueError(f"Estrategia desconocida: {estrategia}. Usa una de {', '.join(ESTRATEGIAS)}.")
