"""Crea colecciones, validadores e índices (convencionales, de texto y vectoriales).

Es idempotente: se puede ejecutar varias veces. Después, verifica que los índices
vectoriales estén en estado READY con backend/scripts/verificar_indices.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import OperationFailure, PyMongoError
from pymongo.operations import SearchIndexModel

from app.config import IMAGE_VECTOR_DIMENSIONS, VECTOR_DIMENSIONS, get_settings


IDIOMAS = ["es", "en"]
ESTRATEGIAS = ["fixed-size", "sentence-aware", "semantic"]


def embedding_schema(dimensions: int) -> dict:
    return {
        "bsonType": "array",
        "minItems": dimensions,
        "maxItems": dimensions,
        "items": {"bsonType": "double"},
    }


METRIC_SCHEMA = {"bsonType": ["double", "null"], "minimum": 0, "maximum": 1}


# Validadores $jsonSchema (strict/error). Son la referencia única del esquema: el documento
# docs/esquema-implementado.md los transcribe. additionalProperties no se restringe en
# `articulos` porque cada fuente trae metadatos distintos (autor, tags, seccion...).
VALIDATORS = {
    "articulos": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["titulo", "contenido_texto", "idioma", "fecha", "fuente"],
            "properties": {
                "titulo": {"bsonType": "string", "minLength": 1},
                "contenido_texto": {"bsonType": "string", "minLength": 1},
                "idioma": {"enum": IDIOMAS},
                "fecha": {"bsonType": "date"},
                "fuente": {"bsonType": "string", "minLength": 1},
                "categoria": {"bsonType": "string", "minLength": 1},
                "url": {"bsonType": "string"},
                "licencia": {"bsonType": "string"},
                "autor": {"bsonType": "string"},
                "tags": {"bsonType": "array", "items": {"bsonType": "string", "minLength": 1}},
                "imagenes_relacionadas": {
                    "bsonType": "array",
                    "items": {"bsonType": "objectId"},
                },
            },
        }
    },
    "imagenes": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["url", "categoria"],
            "properties": {
                "url": {"bsonType": "string", "minLength": 1},
                "categoria": {"bsonType": "string", "minLength": 1},
                "clave": {"bsonType": "string"},
                "descripcion": {"bsonType": "string"},
                "fuente": {"bsonType": "string"},
                "licencia": {"bsonType": "string"},
                "atribucion": {"bsonType": "string"},
                # Opcional al insertar: la ingesta lo genera después de descargar la imagen.
                "embedding": embedding_schema(IMAGE_VECTOR_DIMENSIONS),
                "modelo_embedding": {"bsonType": "string"},
            },
        }
    },
    "chunks": {
        "$jsonSchema": {
            "bsonType": "object",
            # idioma y fecha son obligatorios: un chunk sin ellos quedaría fuera de toda
            # búsqueda filtrada. Se copian del artículo (patrón extended reference).
            "required": [
                "doc_id",
                "chunk_index",
                "estrategia_chunking",
                "chunk_texto",
                "num_tokens",
                "embedding",
                "idioma",
                "fecha",
                "modelo",
                "fecha_ingesta",
            ],
            "properties": {
                "doc_id": {"bsonType": "objectId"},
                "chunk_index": {"bsonType": "int", "minimum": 0},
                "estrategia_chunking": {"enum": ESTRATEGIAS},
                "parametros_chunking": {"bsonType": "object"},
                "chunk_texto": {"bsonType": "string", "minLength": 1},
                "num_tokens": {"bsonType": "int", "minimum": 1},
                "embedding": embedding_schema(VECTOR_DIMENSIONS),
                "idioma": {"enum": IDIOMAS},
                "fecha": {"bsonType": "date"},
                "categoria": {"bsonType": "string", "minLength": 1},
                "modelo": {"bsonType": "string"},
                "fecha_ingesta": {"bsonType": "date"},
            },
        }
    },
    "consultas": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": [
                "pregunta",
                "fecha",
                "filtros",
                "estrategia_chunking",
                "k",
                "modelo_embeddings",
                "temperatura",
                "recuperados",
                "respuesta",
            ],
            "properties": {
                "usuario_id": {"bsonType": "string", "minLength": 1},
                "pregunta": {"bsonType": "string", "minLength": 1},
                "fecha": {"bsonType": "date"},
                "filtros": {
                    "bsonType": "object",
                    "properties": {
                        "idioma": {"enum": IDIOMAS},
                        "fecha_desde": {"bsonType": "date"},
                        "fecha_hasta": {"bsonType": "date"},
                        "categoria": {"bsonType": "string"},
                    },
                },
                "estrategia_chunking": {"enum": ESTRATEGIAS},
                "k": {"bsonType": "int", "minimum": 1},
                "modelo_embeddings": {"bsonType": "string"},
                "modelo_llm": {"bsonType": ["string", "null"]},
                "temperatura": {"bsonType": "double", "minimum": 0},
                "recuperados": {
                    "bsonType": "array",
                    "items": {
                        "bsonType": "object",
                        "required": ["rank", "chunk_id", "doc_id", "chunk_index", "score"],
                        "properties": {
                            "rank": {"bsonType": "int", "minimum": 1},
                            "chunk_id": {"bsonType": "objectId"},
                            "doc_id": {"bsonType": "objectId"},
                            "chunk_index": {"bsonType": "int", "minimum": 0},
                            "score": {"bsonType": "double"},
                        },
                    },
                },
                "respuesta": {"bsonType": "string"},
            },
        }
    },
    "evaluaciones": {
        "$jsonSchema": {
            "bsonType": "object",
            # Un documento por pregunta y estrategia evaluada con RAGAS (nota extra).
            "required": [
                "lote",
                "par_id",
                "pregunta",
                "ground_truth",
                "estrategia_chunking",
                "faithfulness",
                "answer_relevancy",
                "context_recall",
                "modelo_eval",
                "modelo_juez",
                "fecha",
            ],
            "properties": {
                "lote": {"bsonType": "string", "minLength": 1},
                "par_id": {"bsonType": "string", "minLength": 1},
                "consulta_id": {"bsonType": "objectId"},
                "pregunta": {"bsonType": "string", "minLength": 1},
                "ground_truth": {"bsonType": "string", "minLength": 1},
                "estrategia_chunking": {"enum": ESTRATEGIAS},
                "num_contextos": {"bsonType": "int", "minimum": 0},
                # null cuando RAGAS no pudo calcular la métrica (por ejemplo, cuota agotada).
                "faithfulness": METRIC_SCHEMA,
                "answer_relevancy": METRIC_SCHEMA,
                "context_recall": METRIC_SCHEMA,
                "modelo_eval": {"bsonType": "string"},
                "modelo_juez": {"bsonType": "string"},
                "modelo_embeddings": {"bsonType": "string"},
                "fecha": {"bsonType": "date"},
            },
        }
    },
    "usuarios": {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["usuario_id"],
            "properties": {
                "usuario_id": {"bsonType": "string", "minLength": 1},
                "nombre": {"bsonType": "string"},
                "email": {"bsonType": "string", "pattern": "^[^@\\s]+@[^@\\s]+$"},
                # Resumen de las últimas consultas; el registro completo está en `consultas`.
                "historial": {
                    "bsonType": "array",
                    "items": {
                        "bsonType": "object",
                        "required": ["consulta_id", "consulta", "fecha"],
                        "properties": {
                            "consulta_id": {"bsonType": "objectId"},
                            "consulta": {"bsonType": "string"},
                            "fecha": {"bsonType": "date"},
                        },
                    },
                },
            },
        }
    },
}

# Campos `filter` del índice vectorial de chunks: los que acepta el prefiltro de $vectorSearch.
CHUNK_VECTOR_FILTERS = ["estrategia_chunking", "idioma", "fecha", "categoria"]
IMAGE_VECTOR_FILTERS = ["categoria"]


UNAUTHORIZED_CODE = 13  # Código de MongoDB para operaciones sin permiso.


# Valores que Atlas agrega a la definición guardada aunque no se hayan pedido.
VECTOR_FIELD_DEFAULTS = {"quantization": "none"}


def vector_fields_key(definition: dict) -> list:
    """Normaliza los campos de un índice vectorial para compararlos sin importar el orden."""
    def normalize(field: dict) -> dict:
        return {k: v for k, v in field.items() if VECTOR_FIELD_DEFAULTS.get(k) != v}

    return sorted(
        json.dumps(normalize(field), sort_keys=True) for field in definition.get("fields", [])
    )


def vector_definition(dimensions: int, filters: list[str]) -> dict:
    return {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": dimensions, "similarity": "cosine"},
            *({"type": "filter", "path": path} for path in filters),
        ]
    }


def ensure_vector_index(collection, name: str, definition: dict) -> None:
    """Crea o actualiza un índice de Atlas Vector Search; si no se puede, imprime la definición."""
    try:
        existing = list(collection.list_search_indexes(name))
        if existing:
            current = existing[0].get("latestDefinition", {})
            if vector_fields_key(current) != vector_fields_key(definition):
                collection.update_search_index(name, definition)
                print(f"Índice vectorial actualizado: {name}")
            else:
                print(f"Índice vectorial ya existente: {name}")
        else:
            collection.create_search_index(
                model=SearchIndexModel(definition=definition, name=name, type="vectorSearch")
            )
            print(f"Índice vectorial solicitado: {name}")
    except PyMongoError as exc:
        print(f"No se pudo crear el índice vectorial '{name}' desde el driver:", exc)
        print("Si el cluster es Atlas M0, créalo desde Atlas > Search & Vector Search.")
        print(f"Colección: {collection.name} | nombre del índice: {name}")
        print("Pega esta definición en el editor JSON de Vector Search:")
        print(json.dumps(definition, indent=2))


TEXT_INDEX_NAME = "articulos_text_idx"
TEXT_INDEX_LANGUAGE = "spanish"  # Idioma por defecto si un artículo no indica el suyo.
TEXT_LANGUAGE_OVERRIDE = "idioma"  # Cada artículo se indexa con las reglas de su idioma (es/en).


def ensure_text_index(collection) -> None:
    """Crea el índice de texto bilingüe; si existía con otra configuración, lo recrea."""
    existing = collection.index_information().get(TEXT_INDEX_NAME)
    if existing is not None and (
        existing.get("default_language") != TEXT_INDEX_LANGUAGE
        or existing.get("language_override") != TEXT_LANGUAGE_OVERRIDE
    ):
        collection.drop_index(TEXT_INDEX_NAME)
        print("Índice de texto recreado con language_override 'idioma'.")
    collection.create_index(
        [("titulo", "text"), ("contenido_texto", "text")],
        name=TEXT_INDEX_NAME,
        default_language=TEXT_INDEX_LANGUAGE,
        language_override=TEXT_LANGUAGE_OVERRIDE,
    )


def ensure_indexes(database) -> None:
    """Índices convencionales, cada uno ligado a un patrón de acceso."""
    articulos, chunks = database.articulos, database.chunks
    articulos.create_index([("fecha", ASCENDING), ("idioma", ASCENDING)], name="fecha_idioma_idx")
    articulos.create_index([("categoria", ASCENDING)], name="categoria_idx")
    articulos.create_index([("tags", ASCENDING)], name="tags_idx")  # Multikey: tags es un arreglo.
    articulos.create_index([("titulo", ASCENDING), ("fuente", ASCENDING)], name="titulo_fuente_idx")
    ensure_text_index(articulos)
    # Reemplazo de los chunks de un artículo por estrategia y lectura en orden.
    chunks.create_index(
        [("doc_id", ASCENDING), ("estrategia_chunking", ASCENDING), ("chunk_index", ASCENDING)],
        name="chunks_documento_estrategia_idx",
    )
    # Conteo de chunks por estrategia (estadísticas del experimento).
    chunks.create_index(
        [("estrategia_chunking", ASCENDING), ("doc_id", ASCENDING)], name="chunks_estrategia_doc_idx"
    )
    database.consultas.create_index(
        [("usuario_id", ASCENDING), ("fecha", DESCENDING)], name="consultas_usuario_fecha_idx"
    )
    # Resultados de una ejecución de RAGAS por estrategia, y evaluación de una consulta.
    database.evaluaciones.create_index(
        [("lote", ASCENDING), ("estrategia_chunking", ASCENDING)], name="evaluaciones_lote_estrategia_idx"
    )
    database.evaluaciones.create_index([("consulta_id", ASCENDING)], name="evaluaciones_consulta_idx")
    database.usuarios.create_index([("usuario_id", ASCENDING)], unique=True, name="usuario_id_unique_idx")
    database.usuarios.create_index(
        [("email", ASCENDING)],
        unique=True,
        name="email_unique_idx",
        partialFilterExpression={"email": {"$type": "string"}},  # Solo usuarios con email.
    )
    database.imagenes.create_index([("url", ASCENDING)], unique=True, name="imagenes_url_unique_idx")
    print("Índices convencionales listos.")


def migrate_history(database) -> None:
    """Quita del historial embebido las entradas antiguas sin consulta_id.

    Antes el historial solo guardaba la pregunta, sin forma de reconstruir qué chunks se
    recuperaron; con el validador nuevo esas entradas impedirían actualizar al usuario.
    """
    result = database.usuarios.update_many(
        {"historial": {"$elemMatch": {"consulta_id": {"$exists": False}}}},
        {"$pull": {"historial": {"consulta_id": {"$exists": False}}}},
    )
    if result.modified_count:
        print(f"Historial migrado: {result.modified_count} usuarios sin entradas antiguas.")


def main() -> None:
    settings = get_settings()
    client = MongoClient(settings["mongodb_uri"], serverSelectionTimeoutMS=5000)
    database = client[settings["database_name"]]
    try:
        client.admin.command("ping")
        existing = set(database.list_collection_names())
        if "usuarios" in existing:
            migrate_history(database)
        for name, validator in VALIDATORS.items():
            if name not in existing:
                database.create_collection(
                    name,
                    validator=validator,
                    validationLevel="strict",
                    validationAction="error",
                )
            else:
                try:
                    database.command(
                        {
                            "collMod": name,
                            "validator": validator,
                            "validationLevel": "strict",
                            "validationAction": "error",
                        }
                    )
                except OperationFailure as exc:
                    if exc.code != UNAUTHORIZED_CODE:
                        raise
                    print(f"Sin permiso para actualizar el validador de '{name}' (collMod).")
                    print(
                        "  Asigna al usuario de Atlas el rol 'Atlas admin' o 'dbAdmin' sobre "
                        f"'{settings['database_name']}' y vuelve a ejecutar el script."
                    )
                    print("  Se continúa con el validador que la colección ya tenía.")
                    continue
            print(f"Colección lista: {name}")

        ensure_indexes(database)

        ensure_vector_index(
            database.chunks,
            settings["vector_index_name"],
            vector_definition(VECTOR_DIMENSIONS, CHUNK_VECTOR_FILTERS),
        )
        ensure_vector_index(
            database.imagenes,
            settings["image_vector_index_name"],
            vector_definition(IMAGE_VECTOR_DIMENSIONS, IMAGE_VECTOR_FILTERS),
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
