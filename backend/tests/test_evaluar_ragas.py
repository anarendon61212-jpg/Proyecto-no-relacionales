import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from bson import ObjectId

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluar_ragas as ev  # noqa: E402
import init_db  # noqa: E402
from conftest import ART_1, chunk  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"


def test_plantillas_de_pares():
    pares, omitidos = ev.load_pairs(DATA / "evaluacion_ragas.json")
    assert len(pares) == 20 and omitidos == []  # 10 consultas de C + 10 preguntas puntuales
    pares, omitidos = ev.load_pairs(DATA / "evaluacion_ragas_ejemplo.json")
    assert len(pares) == 6 and omitidos == []


def test_build_query_usa_los_filtros_del_par():
    query = ev.build_query(
        {"id": "R1", "pregunta": " ¿Qué? ", "filtros": {"idioma": "en", "fecha_hasta": "2024-12-31"}},
        "semantic", 5,
    )
    assert query.question == "¿Qué?" and query.estrategia_chunking == "semantic" and query.limit == 5
    assert query.idioma == "en" and query.fecha_hasta.hour == 23


def test_documentos_cumplen_el_validador():
    samples = [{"par_id": "E01", "consulta_id": ObjectId(), "user_input": "¿Qué?",
                "retrieved_contexts": ["c1", "c2"], "response": "r", "reference": "g"}]
    scores = [{"faithfulness": 0.912345, "answer_relevancy": float("nan"), "context_recall": 1}]
    settings = {"embedding_model": "modelo"}
    docs = ev.build_documents(samples, scores, "semantic", settings, "gemini-x", "lote-1",
                              datetime.now(timezone.utc))
    doc = docs[0]
    assert doc["faithfulness"] == 0.9123 and doc["answer_relevancy"] is None
    assert doc["context_recall"] == 1.0 and isinstance(doc["context_recall"], float)
    schema = init_db.VALIDATORS["evaluaciones"]["$jsonSchema"]
    assert set(schema["required"]) <= set(doc) and set(doc) <= set(schema["properties"])
    assert doc["num_contextos"] == 2


def test_resumen_promedia_ignorando_nulos():
    docs = [
        {"estrategia_chunking": "semantic", "faithfulness": 1.0, "answer_relevancy": None, "context_recall": 0.5},
        {"estrategia_chunking": "semantic", "faithfulness": 0.5, "answer_relevancy": 0.8, "context_recall": 0.5},
    ]
    row = ev.summarize(docs, ["semantic", "fixed-size"])
    assert row[0]["faithfulness"] == 0.75 and row[0]["answer_relevancy"] == 0.8
    assert row[0]["answer_relevancy_n"] == 1
    assert row[1]["pares"] == 0 and row[1]["faithfulness"] is None


def test_main_evalua_guarda_en_mongo_y_en_resultados(tmp_path):
    pares = tmp_path / "pares.json"
    pares.write_text(json.dumps({"pares": [
        {"id": "P1", "pregunta": "¿Uno?", "ground_truth": "Uno."},
        {"id": "P2", "pregunta": "¿Sin contexto?", "ground_truth": "Nada.", "filtros": {"idioma": "en"}},
        {"id": "P3", "pregunta": "¿Sin referencia?", "ground_truth": ""},
    ]}), encoding="utf-8")

    database = mock.MagicMock()
    consulta_id = ObjectId()
    database.consultas.insert_one.return_value.inserted_id = consulta_id

    def aggregate(pipeline):
        filtro = json.dumps(pipeline[0]["$vectorSearch"].get("filter", {}), default=str)
        return [] if '"en"' in filtro else [chunk(ART_1, "Uno", 0.9)]

    database.chunks.aggregate.side_effect = aggregate
    client = mock.MagicMock()
    client.__getitem__.return_value = database
    ragas_scores = [{"faithfulness": 1.0, "answer_relevancy": 0.9, "context_recall": math.nan}]

    with mock.patch.object(ev, "MongoClient", return_value=client), \
         mock.patch.object(ev, "embed_query", return_value=[0.1] * 384), \
         mock.patch.object(ev, "generate_answer", return_value="Uno [1]."), \
         mock.patch.object(ev, "run_ragas", return_value=ragas_scores) as run:
        code = ev.main([
            "--pares", str(pares), "--estrategias", "sentence-aware", "--salida", str(tmp_path / "out"),
            "--pausa", "0",
        ])

    assert code == 0
    sample = run.call_args.args[0]
    assert [s["par_id"] for s in sample] == ["P1"]  # P2 sin chunks y P3 sin ground_truth se omiten
    assert sample[0]["retrieved_contexts"] == ["Texto del chunk 0 de Uno"]
    assert sample[0]["response"] == "Uno [1]."
    stored = database.evaluaciones.insert_many.call_args.args[0]
    assert stored[0]["consulta_id"] == consulta_id and stored[0]["context_recall"] is None
    assert database.consultas.insert_one.call_count == 2  # cada respuesta queda registrada
    csv_file = next((tmp_path / "out").glob("ragas_*.csv"))
    assert "sentence-aware" in csv_file.read_text(encoding="utf-8-sig")


def test_main_sin_pares_validos(tmp_path):
    pares = tmp_path / "pares.json"
    pares.write_text(json.dumps({"pares": [{"id": "P1", "pregunta": "¿?", "ground_truth": ""}]}), encoding="utf-8")
    assert ev.main(["--pares", str(pares)]) == 1


def test_error_de_ragas_se_reporta(tmp_path):
    pares = tmp_path / "pares.json"
    pares.write_text(json.dumps({"pares": [{"id": "P1", "pregunta": "¿Uno?", "ground_truth": "Uno."}]}),
                     encoding="utf-8")
    database = mock.MagicMock()
    database.chunks.aggregate.return_value = [chunk(ART_1, "Uno", 0.9)]
    client = mock.MagicMock()
    client.__getitem__.return_value = database
    with mock.patch.object(ev, "MongoClient", return_value=client), \
         mock.patch.object(ev, "embed_query", return_value=[0.1] * 384), \
         mock.patch.object(ev, "generate_answer", return_value="Uno."), \
         mock.patch.object(ev, "run_ragas", side_effect=ev.RagasError("cuota agotada")):
        assert ev.main(["--pares", str(pares), "--estrategias", "semantic", "--salida", str(tmp_path)]) == 1
    database.evaluaciones.insert_many.assert_not_called()


MINUTO = (
    "Gemini devolvió un error (429): You exceeded your current quota. * Quota exceeded for metric: "
    "generate_content_free_tier_requests, limit: 15, description: Generate content requests per minute "
    "limit exceeded on Free Tier. Please retry in 18.654223736s."
)
DIA = (
    "Gemini devolvió un error (429): Generate content requests per day limit exceeded on Free Tier. "
    "Please retry in 2h17m17.039363127s."
)


def test_retry_delay_lee_el_tiempo_que_pide_gemini():
    assert round(ev.retry_delay(MINUTO), 1) == 20.7
    assert ev.retry_delay(DIA) == 2 * 3600 + 17 * 60 + 17.039363127 + 2
    assert ev.retry_delay("sin tiempo") == 30.0


def test_reintenta_el_429_por_minuto():
    esperas = []
    llamadas = mock.Mock(side_effect=[ev.LLMError(MINUTO), "Respuesta"])
    generate = ev.with_rate_limit_retry(llamadas, sleep=esperas.append)
    assert generate("p", [], "k", "m", temperature=0.0) == "Respuesta"
    assert llamadas.call_count == 2 and len(esperas) == 1


def test_no_reintenta_la_cuota_diaria_ni_otros_errores():
    generate = ev.with_rate_limit_retry(mock.Mock(side_effect=ev.LLMError(DIA)), sleep=lambda s: None)
    try:
        generate()
    except ev.LLMError as exc:
        assert "DIARIA" in str(exc)
    else:
        raise AssertionError("debía fallar")
    otro = mock.Mock(side_effect=ev.LLMError("Gemini devolvió un error (503): high demand"))
    generate = ev.with_rate_limit_retry(otro, sleep=lambda s: None)
    try:
        generate()
    except ev.LLMError:
        assert otro.call_count == 1
