import math

import pytest

from app.chunking import (
    FIXED_SIZE,
    MAX_TOKENS,
    SEMANTIC,
    SPECIAL_TOKENS,
    approx_tokens,
    chunk_text,
    fixed_size_chunks,
    parametros,
    semantic_chunks,
    sentence_aware_chunks,
    split_sentences,
)


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def sentences(n, template="Oración número {i} con algo de texto."):
    return [template.format(i=i) for i in range(n)]


def one_token(text):
    """Contador de prueba: una palabra = un token."""
    return len(text.split())


def test_fixed_size_respeta_tamano_y_solapamiento():
    # Presupuesto: 12 - 2 especiales = 10 tokens; el solapamiento se limita a 10 // 4 = 2.
    chunks = fixed_size_chunks(words(25), count=one_token, max_tokens=12)
    assert [len(c.split()) for c in chunks] == [10, 10, 9]
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert chunks[-1].split()[-1] == "w24"
    assert fixed_size_chunks("") == []


def test_fixed_size_con_el_limite_del_modelo():
    budget = MAX_TOKENS - SPECIAL_TOKENS
    chunks = fixed_size_chunks(words(400), count=one_token)
    assert [len(c.split()) for c in chunks][0] == budget
    overlap = FIXED_SIZE["solapamiento_tokens"]
    assert chunks[0].split()[-overlap:] == chunks[1].split()[:overlap]


def test_ningun_chunk_supera_el_limite_de_tokens():
    texto = " ".join(sentences(60, template="La capacidad solar instalada {i} creció en 2024, según IRENA."))
    for estrategia in ("fixed-size", "sentence-aware", "semantic"):
        for chunk in chunk_text(texto, estrategia, embed=topic_embed, max_tokens=40):
            assert approx_tokens(chunk) <= 40 - SPECIAL_TOKENS, estrategia


def test_split_sentences_en_espanol_e_ingles():
    text = "Primera oración. ¿Segunda pregunta? ¡Tercera! El valor es 3.5 por ciento. Then English. Done"
    assert split_sentences(text) == [
        "Primera oración.",
        "¿Segunda pregunta?",
        "¡Tercera!",
        "El valor es 3.5 por ciento.",
        "Then English.",
        "Done",
    ]


def test_split_sentences_separa_titulos_y_listas_por_linea():
    text = "Energía solar\n- Paneles en techos\n- Parques solares\nLa demanda crece. Mucho."
    assert split_sentences(text) == [
        "Energía solar", "- Paneles en techos", "- Parques solares", "La demanda crece.", "Mucho."
    ]


def test_split_sentences_parte_texto_sin_puntuacion():
    parts = split_sentences(words(40), count=one_token, max_tokens=12)
    assert all(len(p.split()) <= 10 for p in parts) and len(parts) > 1


def test_sentence_aware_cinco_oraciones_con_una_de_solapamiento():
    s = sentences(12)
    chunks = sentence_aware_chunks(" ".join(s))
    # Avanza de 4 en 4: [0-4], [4-8], [8-11].
    assert chunks[0] == " ".join(s[0:5])
    assert chunks[1] == " ".join(s[4:9])
    assert chunks[2] == " ".join(s[8:12])
    assert len(chunks) == 3


def test_sentence_aware_respeta_el_tope_de_tokens():
    s = sentences(5, template=" ".join(["palabra"] * 40) + " {i}.")  # 42 tokens aproximados c/u
    chunks = sentence_aware_chunks(" ".join(s))
    assert all(approx_tokens(c) <= MAX_TOKENS - SPECIAL_TOKENS for c in chunks)
    assert len(chunks) >= 2
    # El solapamiento se descarta si no cabe: ninguna oración queda fuera.
    assert all(any(sentence in c for c in chunks) for sentence in s)


def test_contador_de_tokens_inyectable():
    # Con un tokenizador que cuenta más tokens (subpalabras), se generan más chunks.
    texto = " ".join(sentences(10))
    normal = sentence_aware_chunks(texto)
    estricto = sentence_aware_chunks(texto, count=lambda t: approx_tokens(t) * 4)
    assert len(estricto) > len(normal)


def unit(vector):
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector]


def topic_embed(texts):
    """Oraciones con 'agua' en un eje, el resto en otro (similitud entre temas ≈ 0.2)."""
    return [unit([1.0, 0.1]) if "agua" in t else unit([0.1, 1.0]) for t in texts]


def test_semantic_corta_bajo_el_umbral():
    text = (
        "El agua lluvia se recoge. El agua se filtra. El agua llega al tanque. "
        "Las huertas crecen al sol. Las huertas usan compost. Las huertas dan tomates."
    )
    assert semantic_chunks(text, topic_embed) == [
        "El agua lluvia se recoge. El agua se filtra. El agua llega al tanque.",
        "Las huertas crecen al sol. Las huertas usan compost. Las huertas dan tomates.",
    ]


def test_semantic_respeta_minimo_de_oraciones():
    # El tema cambia tras la primera oración, pero un chunk no puede tener solo una.
    text = "El agua se recoge. Las huertas crecen. Las huertas dan tomates."
    assert semantic_chunks(text, topic_embed) == [
        "El agua se recoge. Las huertas crecen. Las huertas dan tomates."
    ]


def test_semantic_respeta_maximo_de_oraciones():
    text = " ".join(f"El agua número {i} se mide." for i in range(20))
    chunks = semantic_chunks(text, topic_embed)
    assert [len(split_sentences(c)) for c in chunks] == [8, 8, 4]


def test_parametros_registran_version_y_umbral():
    assert parametros("semantic")["umbral_similitud"] == SEMANTIC["umbral_similitud"] == 0.80
    assert parametros("sentence-aware")["max_oraciones"] == 5
    assert parametros("fixed-size")["max_tokens"] == MAX_TOKENS
    assert parametros("fixed-size", 256)["max_tokens"] == 256
    assert "version" in parametros("fixed-size")
    with pytest.raises(ValueError):
        parametros("otra")


def test_chunk_text_valida_estrategia_y_embed():
    with pytest.raises(ValueError):
        chunk_text("hola", "otra")
    with pytest.raises(ValueError):
        chunk_text("hola", "semantic")
