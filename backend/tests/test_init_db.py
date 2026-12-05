import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from bson import ObjectId

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ingest  # noqa: E402
import init_db  # noqa: E402
import verificar_indices  # noqa: E402

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "articulos_ejemplo.json"


def schema(collection):
    return init_db.VALIDATORS[collection]["$jsonSchema"]


def test_chunks_exigen_idioma_y_fecha():
    assert {"idioma", "fecha", "num_tokens"} <= set(schema("chunks")["required"])
    assert schema("chunks")["properties"]["idioma"] == {"enum": ["es", "en"]}


def test_chunk_generado_cumple_campos_y_tipos_del_validador():
    article, _ = ingest.normalize_article(ingest.load_articles(DATA_FILE)[0])
    doc = ingest.build_chunk_documents(
        ObjectId(), article, "sentence-aware", lambda t: [[1.0] + [0.0] * 383 for _ in t],
        "modelo", datetime.now(timezone.utc),
    )[0]
    assert set(schema("chunks")["required"]) <= set(doc)
    assert set(doc) <= set(schema("chunks")["properties"])


def test_indice_vectorial_declara_los_filtros_del_prefiltro():
    definition = init_db.vector_definition(384, init_db.CHUNK_VECTOR_FILTERS)
    filters = {f["path"] for f in definition["fields"] if f["type"] == "filter"}
    assert filters == {"estrategia_chunking", "idioma", "fecha", "categoria"}
    vector = next(f for f in definition["fields"] if f["type"] == "vector")
    assert vector["numDimensions"] == 384 and vector["similarity"] == "cosine"


def test_consultas_registran_chunks_recuperados():
    recuperado = schema("consultas")["properties"]["recuperados"]["items"]
    assert {"chunk_id", "doc_id", "score", "rank"} <= set(recuperado["required"])
    historial = schema("usuarios")["properties"]["historial"]["items"]
    assert "consulta_id" in historial["required"]


def test_indice_de_texto_usa_el_idioma_de_cada_articulo():
    collection = mock.MagicMock()
    collection.index_information.return_value = {
        init_db.TEXT_INDEX_NAME: {"default_language": "spanish"}  # versión anterior, sin override
    }
    init_db.ensure_text_index(collection)
    collection.drop_index.assert_called_once_with(init_db.TEXT_INDEX_NAME)
    assert collection.create_index.call_args.kwargs["language_override"] == "idioma"


def test_ensure_indexes_crea_los_indices_esperados():
    database = mock.MagicMock()
    database.articulos.index_information.return_value = {}
    init_db.ensure_indexes(database)
    names = {
        call.kwargs["name"]
        for collection in ("articulos", "chunks", "consultas", "evaluaciones", "usuarios", "imagenes")
        for call in getattr(database, collection).create_index.call_args_list
    }
    for expected in verificar_indices.EXPECTED_INDEXES.values():
        assert set(expected) <= names


def test_search_index_report_detecta_estado_y_filtros_faltantes():
    collection = mock.MagicMock()
    collection.list_search_indexes.return_value = [{
        "name": "chunks_vector_index", "type": "vectorSearch", "status": "READY", "queryable": True,
        "latestDefinition": init_db.vector_definition(384, ["estrategia_chunking", "idioma"]),
    }]
    report = verificar_indices.search_index_report(collection, "chunks_vector_index", init_db.CHUNK_VECTOR_FILTERS)
    assert report["estado"] == "READY" and report["dimensiones"] == 384
    assert report["filtros_faltantes"] == ["categoria", "fecha"] and report["ok"] is False

    collection.list_search_indexes.return_value = []
    assert verificar_indices.search_index_report(collection, "x", [])["existe"] is False


def test_documento_del_esquema_coincide_con_el_codigo():
    """docs/esquema-implementado.md debe mostrar exactamente los validadores e índices del código."""
    import json

    doc = (Path(__file__).resolve().parents[2] / "docs" / "esquema-implementado.md").read_text(encoding="utf-8")
    for name, validator in init_db.VALIDATORS.items():
        assert json.dumps(validator, indent=2, ensure_ascii=False) in doc, name
    for dims, filters in ((384, init_db.CHUNK_VECTOR_FILTERS), (512, init_db.IMAGE_VECTOR_FILTERS)):
        assert json.dumps(init_db.vector_definition(dims, filters), indent=2) in doc


def test_no_reconstruye_el_indice_si_atlas_agrega_valores_por_defecto():
    definition = init_db.vector_definition(384, init_db.CHUNK_VECTOR_FILTERS)
    stored = {"fields": [
        {**f, "quantization": "none"} if f["type"] == "vector" else f
        for f in reversed(definition["fields"])
    ]}
    collection = mock.MagicMock()
    collection.list_search_indexes.return_value = [{"latestDefinition": stored}]
    init_db.ensure_vector_index(collection, "chunks_vector_index", definition)
    collection.update_search_index.assert_not_called()

    stored["fields"][0] = {"type": "filter", "path": "otro"}
    init_db.ensure_vector_index(collection, "chunks_vector_index", definition)
    collection.update_search_index.assert_called_once()
