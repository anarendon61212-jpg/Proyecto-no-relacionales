"""Consultas de recuperación: texto, vectorial (Atlas Vector Search) e híbrida."""

from datetime import datetime

RRF_K = 60  # Constante habitual de Reciprocal Rank Fusion.
MAX_VECTOR_LIMIT = 200


def article_filters(
    idioma: str | None,
    fecha_desde: datetime | None,
    fecha_hasta: datetime | None,
    categoria: str | None = None,
) -> dict:
    """Filtros de idioma, fecha y categoría para consultas con find() sobre `articulos`."""
    filters: dict = {}
    if idioma:
        filters["idioma"] = idioma
    if categoria:
        filters["categoria"] = categoria
    date_filter = {}
    if fecha_desde:
        date_filter["$gte"] = fecha_desde
    if fecha_hasta:
        date_filter["$lte"] = fecha_hasta
    if date_filter:
        filters["fecha"] = date_filter
    return filters


def chunk_filters(
    idioma: str | None = None,
    fecha_desde: datetime | None = None,
    fecha_hasta: datetime | None = None,
    categoria: str | None = None,
    estrategia: str | None = None,
) -> dict:
    """Prefiltro de $vectorSearch sobre los metadatos copiados en cada chunk.

    Todos los campos usados aquí deben estar declarados como `filter` en el índice
    vectorial (ver backend/scripts/init_db.py). $vectorSearch solo acepta operadores
    como $eq, $gte, $lte y $and.
    """
    conditions: list[dict] = []
    if estrategia:
        conditions.append({"estrategia_chunking": {"$eq": estrategia}})
    if idioma:
        conditions.append({"idioma": {"$eq": idioma}})
    if categoria:
        conditions.append({"categoria": {"$eq": categoria}})
    if fecha_desde:
        conditions.append({"fecha": {"$gte": fecha_desde}})
    if fecha_hasta:
        conditions.append({"fecha": {"$lte": fecha_hasta}})
    if not conditions:
        return {}
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def text_search(
    database, query: str, filters: dict, limit: int, language: str | None = None
) -> list[dict]:
    """Búsqueda $text sobre artículos, ordenada por relevancia textual.

    El índice usa language_override "idioma": cada artículo se indexa con las reglas de su
    idioma. `language` aplica las mismas reglas (stemming y stop words) a la consulta.
    """
    text: dict = {"$search": query}
    if language:
        text["$language"] = language
    cursor = (
        database.articulos.find({"$text": text, **filters}, {"score": {"$meta": "textScore"}})
        .sort([("score", {"$meta": "textScore"})])
        .limit(limit)
    )
    return list(cursor)


# Campos del artículo que se muestran con cada chunk. El $lookup ya no filtra: solo decora.
ARTICLE_DISPLAY_FIELDS = {
    "titulo": 1, "fuente": 1, "fecha": 1, "idioma": 1, "categoria": 1, "url": 1,
    "imagenes_relacionadas": 1,
}


def chunk_search_pipeline(
    index_name: str, query_vector: list[float], limit: int, filters: dict
) -> list[dict]:
    """$vectorSearch con prefiltro sobre los chunks + datos del artículo de origen.

    Idioma, fecha, categoría y estrategia están copiados en cada chunk (patrón extended
    reference), así que el filtro se aplica dentro de $vectorSearch y siempre se obtienen
    `limit` resultados que cumplen los filtros, sin pedir candidatos de más.
    """
    vector_stage: dict = {
        "index": index_name,
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": min(max(limit * 20, 100), 10_000),
        "limit": limit,
    }
    if filters:
        vector_stage["filter"] = filters
    return [
        {"$vectorSearch": vector_stage},
        {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
        {"$project": {"embedding": 0}},
        {
            "$lookup": {
                "from": "articulos",
                "localField": "doc_id",
                "foreignField": "_id",
                "as": "articulo",
                "pipeline": [{"$project": ARTICLE_DISPLAY_FIELDS}],
            }
        },
        {"$unwind": "$articulo"},
    ]


def vector_search_chunks(
    database, index_name: str, query_vector: list[float], limit: int, filters: dict | None = None
) -> list[dict]:
    """Devuelve hasta `limit` chunks ordenados por similitud, con su artículo.

    `filters` es el resultado de chunk_filters().
    """
    pipeline = chunk_search_pipeline(index_name, query_vector, limit, filters or {})
    return list(database.chunks.aggregate(pipeline))


def group_chunks_by_article(chunks: list[dict], limit: int) -> list[dict]:
    """Un resultado por artículo, con el chunk más parecido como fragmento."""
    articles: dict = {}
    for chunk in chunks:  # Ya vienen ordenados por score descendente.
        doc_id = chunk["doc_id"]
        if doc_id in articles:
            continue
        articulo = dict(chunk["articulo"])
        articulo["score"] = chunk["score"]
        articulo["fragmento"] = {
            "chunk_index": chunk.get("chunk_index"),
            "estrategia_chunking": chunk.get("estrategia_chunking"),
            "texto": chunk.get("chunk_texto"),
        }
        articles[doc_id] = articulo
        if len(articles) == limit:
            break
    return list(articles.values())


def reciprocal_rank_fusion(text_results: list[dict], vector_results: list[dict], limit: int) -> list[dict]:
    """Combina rankings de texto y vectorial con RRF: score = Σ 1 / (k + posición)."""
    merged: dict = {}
    for source, results in (("texto", text_results), ("vector", vector_results)):
        for rank, document in enumerate(results, start=1):
            entry = merged.setdefault(document["_id"], {"document": {}, "scores": {}, "rrf": 0.0})
            # El resultado textual trae el contenido completo; el vectorial, el fragmento.
            entry["document"] = {**document, **entry["document"]}
            entry["scores"][source] = document.get("score")
            entry["rrf"] += 1 / (RRF_K + rank)

    ranked = sorted(merged.values(), key=lambda entry: entry["rrf"], reverse=True)[:limit]
    results = []
    for entry in ranked:
        document = entry["document"]
        document["score"] = round(entry["rrf"], 6)
        document["score_texto"] = entry["scores"].get("texto")
        document["score_vector"] = entry["scores"].get("vector")
        results.append(document)
    return results


def image_search_pipeline(
    index_name: str,
    query_vector: list[float],
    limit: int,
    categoria: str | None = None,
    exclude_id=None,
) -> list[dict]:
    """$vectorSearch sobre imágenes + artículos que las referencian.

    Con `exclude_id` (búsqueda de imágenes similares a una ya guardada) se pide un
    resultado extra y se descarta la propia imagen.
    """
    vector_stage: dict = {
        "index": index_name,
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": min(max(limit * 20, 100), 10_000),
        "limit": limit + 1 if exclude_id is not None else limit,
    }
    if categoria:
        vector_stage["filter"] = {"categoria": {"$eq": categoria}}

    pipeline: list[dict] = [{"$vectorSearch": vector_stage}]
    if exclude_id is not None:
        pipeline.append({"$match": {"_id": {"$ne": exclude_id}}})
    pipeline += [
        {"$limit": limit},
        {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
        {"$project": {"embedding": 0}},
        {
            "$lookup": {
                "from": "articulos",
                "localField": "_id",
                "foreignField": "imagenes_relacionadas",
                "as": "articulos",
                "pipeline": [{"$project": {"titulo": 1, "fecha": 1, "idioma": 1, "fuente": 1}}],
            }
        },
    ]
    return pipeline


def related_images(database, chunks: list[dict]) -> list[dict]:
    """Imágenes enlazadas a los artículos de los chunks recuperados (caso multimodal de /rag)."""
    ids = []
    for chunk in chunks:
        for image_id in chunk.get("articulo", {}).get("imagenes_relacionadas", []) or []:
            if image_id not in ids:
                ids.append(image_id)
    if not ids:
        return []
    found = {image["_id"]: image for image in database.imagenes.find({"_id": {"$in": ids}}, {"embedding": 0})}
    return [found[image_id] for image_id in ids if image_id in found]
