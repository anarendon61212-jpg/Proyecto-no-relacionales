"""Verifica el estado de la base: colecciones, validadores, índices y su estado en Atlas.

Sirve como evidencia de ejecución para la entrega: imprime un resumen y lo guarda en
resultados/verificacion_<fecha>.json.

Ejemplo (desde la raíz del repositorio):
    python backend/scripts/verificar_indices.py

Termina con código 1 si falta una colección o un índice, o si un índice vectorial no está
en estado READY (por ejemplo, aún se está construyendo: espera un minuto y vuelve a ejecutar).
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from app.config import PROJECT_ROOT, get_settings
from init_db import CHUNK_VECTOR_FILTERS, IMAGE_VECTOR_FILTERS, VALIDATORS

EXPECTED_INDEXES = {
    "articulos": [
        "fecha_idioma_idx", "categoria_idx", "tags_idx", "titulo_fuente_idx", "articulos_text_idx",
    ],
    "chunks": ["chunks_documento_estrategia_idx", "chunks_estrategia_doc_idx"],
    "consultas": ["consultas_usuario_fecha_idx"],
    "evaluaciones": ["evaluaciones_lote_estrategia_idx", "evaluaciones_consulta_idx"],
    "usuarios": ["usuario_id_unique_idx", "email_unique_idx"],
    "imagenes": ["imagenes_url_unique_idx"],
}


def search_index_report(collection, name: str, expected_filters: list[str]) -> dict:
    """Estado de un índice de Atlas Vector Search y sus campos filter."""
    found = list(collection.list_search_indexes(name))
    if not found:
        return {"nombre": name, "existe": False, "ok": False}
    index = found[0]
    fields = index.get("latestDefinition", {}).get("fields", [])
    filters = sorted(f["path"] for f in fields if f.get("type") == "filter")
    vector = next((f for f in fields if f.get("type") == "vector"), {})
    missing = sorted(set(expected_filters) - set(filters))
    status = index.get("status")
    return {
        "nombre": name,
        "existe": True,
        "tipo": index.get("type"),
        "estado": status,
        "consultable": index.get("queryable"),
        "dimensiones": vector.get("numDimensions"),
        "similitud": vector.get("similarity"),
        "filtros": filters,
        "filtros_faltantes": missing,
        "ok": status == "READY" and bool(index.get("queryable")) and not missing,
    }


def build_report(database, settings) -> dict:
    collections = set(database.list_collection_names())
    report: dict = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "base_de_datos": database.name,
        "modelo_embeddings": settings["embedding_model"],
        "colecciones": {},
    }
    for name in VALIDATORS:
        if name not in collections:
            report["colecciones"][name] = {"existe": False, "ok": False}
            continue
        info = database.command("listCollections", filter={"name": name})["cursor"]["firstBatch"][0]
        options = info.get("options", {})
        indexes = sorted(database[name].index_information())
        missing = sorted(set(EXPECTED_INDEXES.get(name, [])) - set(indexes))
        report["colecciones"][name] = {
            "existe": True,
            "documentos": database[name].estimated_document_count(),
            "validador": "$jsonSchema" in options.get("validator", {}),
            "validationLevel": options.get("validationLevel"),
            "validationAction": options.get("validationAction"),
            "indices": indexes,
            "indices_faltantes": missing,
            "ok": "$jsonSchema" in options.get("validator", {}) and not missing,
        }

    report["indices_vectoriales"] = [
        search_index_report(database.chunks, settings["vector_index_name"], CHUNK_VECTOR_FILTERS),
        search_index_report(database.imagenes, settings["image_vector_index_name"], IMAGE_VECTOR_FILTERS),
    ]
    # Chunks por estrategia y por modelo: detecta chunks de un modelo anterior sin re-ingerir.
    report["chunks_por_estrategia_y_modelo"] = [
        {"estrategia": row["_id"]["estrategia"], "modelo": row["_id"]["modelo"], "chunks": row["chunks"]}
        for row in database.chunks.aggregate([
            {"$group": {
                "_id": {"estrategia": "$estrategia_chunking", "modelo": "$modelo"},
                "chunks": {"$sum": 1},
            }},
            {"$sort": {"_id.estrategia": 1}},
        ])
    ]
    report["ok"] = all(c["ok"] for c in report["colecciones"].values()) and all(
        i["ok"] for i in report["indices_vectoriales"]
    )
    return report


def print_report(report: dict) -> None:
    print(f"Base de datos: {report['base_de_datos']} | {report['fecha']}")
    for name, info in report["colecciones"].items():
        if not info["existe"]:
            print(f"  [FALTA] colección {name}: ejecuta backend/scripts/init_db.py")
            continue
        mark = "OK" if info["ok"] else "REVISAR"
        print(f"  [{mark}] {name}: {info['documentos']} documentos, validador "
              f"{info['validationLevel']}/{info['validationAction']}, índices: {', '.join(info['indices'])}")
        if info["indices_faltantes"]:
            print(f"      faltan índices: {', '.join(info['indices_faltantes'])}")
    for index in report["indices_vectoriales"]:
        if not index["existe"]:
            print(f"  [FALTA] índice vectorial {index['nombre']}")
            continue
        mark = "OK" if index["ok"] else "REVISAR"
        print(f"  [{mark}] {index['nombre']}: estado {index['estado']}, {index['dimensiones']} dims, "
              f"filtros: {', '.join(index['filtros']) or '(ninguno)'}")
        if index["filtros_faltantes"]:
            print(f"      faltan filtros: {', '.join(index['filtros_faltantes'])} (ejecuta init_db.py)")
    for row in report["chunks_por_estrategia_y_modelo"]:
        aviso = "" if row["modelo"] == report["modelo_embeddings"] else "  <- otro modelo: re-ingiere"
        print(f"  chunks {row['estrategia']} ({row['modelo']}): {row['chunks']}{aviso}")
    print("Resultado:", "todo listo" if report["ok"] else "hay elementos por revisar")


def main() -> int:
    settings = get_settings()
    client = MongoClient(settings["mongodb_uri"], serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        report = build_report(client[settings["database_name"]], settings)
    except PyMongoError as exc:
        print(f"No se pudo consultar MongoDB: {exc}")
        return 1
    finally:
        client.close()

    print_report(report)
    output = PROJECT_ROOT / "resultados"
    output.mkdir(exist_ok=True)
    path = output / f"verificacion_{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Guardado: {path.relative_to(PROJECT_ROOT)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
