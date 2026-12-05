"""Flujo RAG reutilizable: recuperar chunks, generar la respuesta y registrar la consulta.

Lo usan la API (`POST /rag`) y la evaluación con RAGAS (backend/scripts/evaluar_ragas.py),
así lo que se evalúa es exactamente lo que responde la API.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pymongo.errors import PyMongoError

from app.retrieval import chunk_filters, vector_search_chunks

# Modelo híbrido del historial: cada consulta queda completa en `consultas` (chunks
# recuperados, puntajes, modelos, respuesta) y el usuario guarda embebido solo un resumen
# de sus últimas consultas, con la referencia consulta_id al registro completo.
HISTORIAL_MAXIMO = 20

SIN_EVIDENCIA = (
    "No encontré fragmentos relevantes con los filtros indicados, "
    "así que no puedo responder con base en los artículos."
)


@dataclass
class RagQuery:
    question: str
    estrategia_chunking: str = "sentence-aware"
    limit: int = 5
    idioma: str | None = None
    fecha_desde: datetime | None = None
    fecha_hasta: datetime | None = None
    categoria: str | None = None
    usuario_id: str | None = None

    def filtros(self) -> dict:
        """Filtros de metadatos usados (sin la estrategia), para registrarlos."""
        values = {
            "idioma": self.idioma,
            "fecha_desde": self.fecha_desde,
            "fecha_hasta": self.fecha_hasta,
            "categoria": self.categoria,
        }
        return {key: value for key, value in values.items() if value is not None}


@dataclass
class RagResult:
    chunks: list[dict]
    answer: str
    model: str | None
    consulta_id: object = None
    extra: dict = field(default_factory=dict)


def retrieve(database, settings: dict, query: RagQuery, query_vector: list[float]) -> list[dict]:
    """Los `limit` chunks más parecidos que cumplen los filtros (prefiltro en $vectorSearch)."""
    return vector_search_chunks(
        database,
        settings["vector_index_name"],
        query_vector,
        limit=query.limit,
        filters=chunk_filters(
            query.idioma, query.fecha_desde, query.fecha_hasta, query.categoria,
            query.estrategia_chunking,
        ),
    )


def answer_question(
    database, settings: dict, query: RagQuery, query_vector: list[float], generate: Callable
) -> RagResult:
    """Recupera, genera y registra. Propaga PyMongoError (recuperación) y LLMError (Gemini)."""
    question = query.question.strip()
    chunks = retrieve(database, settings, query, query_vector)
    if chunks:
        answer = generate(
            question, chunks, settings["gemini_api_key"], settings["gemini_model"],
            temperature=settings["gemini_temperature"],
        )
        model = settings["gemini_model"]
    else:
        answer, model = SIN_EVIDENCIA, None
    consulta_id = save_query(database, query, question, chunks, answer, settings)
    return RagResult(chunks=chunks, answer=answer, model=model, consulta_id=consulta_id)


def save_query(database, query: RagQuery, question: str, chunks, answer: str, settings: dict):
    """Registra la consulta completa en `consultas` y su resumen en el historial del usuario.

    El registro permite reconstruir qué contexto recibió el LLM (chunk_id y puntaje de cada
    chunk). Si MongoDB falla aquí no se pierde la respuesta: se devuelve consulta_id None.
    """
    fecha = datetime.now(timezone.utc)
    consulta = {
        "pregunta": question,
        "fecha": fecha,
        "filtros": query.filtros(),
        "estrategia_chunking": query.estrategia_chunking,
        "k": query.limit,
        "modelo_embeddings": settings["embedding_model"],
        "modelo_llm": settings["gemini_model"] if chunks else None,
        "temperatura": float(settings["gemini_temperature"]),
        "recuperados": [
            {
                "rank": rank,
                "chunk_id": chunk["_id"],
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk.get("chunk_index"),
                "score": float(chunk.get("score") or 0.0),
            }
            for rank, chunk in enumerate(chunks, start=1)
        ],
        "respuesta": answer,
    }
    if query.usuario_id:
        consulta["usuario_id"] = query.usuario_id
    try:
        consulta_id = database.consultas.insert_one(consulta).inserted_id
    except PyMongoError:
        return None  # El registro es secundario: no debe impedir entregar la respuesta.

    if query.usuario_id:
        try:
            database.usuarios.update_one(
                {"usuario_id": query.usuario_id},
                {
                    "$push": {
                        "historial": {
                            "$each": [{"consulta_id": consulta_id, "consulta": question, "fecha": fecha}],
                            "$slice": -HISTORIAL_MAXIMO,
                        }
                    }
                },
                upsert=True,
            )
        except PyMongoError:
            pass
    return consulta_id
