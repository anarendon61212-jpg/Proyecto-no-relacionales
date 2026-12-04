import csv
import json
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import comparar_estrategias as comp  # noqa: E402
from conftest import ART_1, ART_2, chunk  # noqa: E402


def test_fecha_hasta_incluye_todo_el_dia():
    assert comp.parse_date("2024-12-31", end_of_day=True).hour == 23
    assert comp.parse_date("2024-12-31").hour == 0
    assert comp.parse_date(None) is None


def test_plantilla_tiene_diez_consultas_validas():
    queries = comp.load_queries(comp.DEFAULT_QUERIES)
    assert len(queries) == 10 and len({q["id"] for q in queries}) == 10
    assert comp.query_filters(queries[1], "semantic") == {"$and": [
        {"estrategia_chunking": {"$eq": "semantic"}},
        {"idioma": {"$eq": "en"}},
        {"fecha": {"$gte": comp.parse_date("2024-01-01")}},
        {"fecha": {"$lte": comp.parse_date("2024-12-31", end_of_day=True)}},
    ]}


def test_metricas_hit_y_mrr():
    assert comp.ranking_metrics([
        {"rank": 1, "relevante_referencia": False}, {"rank": 2, "relevante_referencia": True},
    ]) == {"hit": 1, "reciprocal_rank": 0.5}
    assert comp.ranking_metrics([{"rank": 1, "relevante_referencia": False}]) == {
        "hit": 0, "reciprocal_rank": 0.0
    }
    results = [
        {"por_estrategia": {"semantic": {"hit": 1, "reciprocal_rank": 1.0}}},
        {"por_estrategia": {"semantic": {"hit": 0, "reciprocal_rank": 0.0}}},
        {"por_estrategia": {"semantic": {"recuperados": []}}},  # sin referencia: no cuenta
    ]
    assert comp.summarize_metrics(results, ["semantic"], 5) == [
        {"estrategia": "semantic", "k": 5, "consultas_evaluadas": 2, "hit_at_5": 0.5, "mrr": 0.5}
    ]


def test_main_compara_con_las_mismas_condiciones(tmp_path):
    queries = tmp_path / "consultas.json"
    queries.write_text(json.dumps({"consultas": [
        {"id": "C01", "consulta": "agua", "filtros": {"idioma": "es"}, "relevantes": ["Uno"]},
        {"id": "C02", "consulta": "nada", "filtros": {}},
    ]}), encoding="utf-8")

    database = mock.MagicMock()
    stats = [{"_id": "sentence-aware", "chunks": 10, "articulos": [ART_1, ART_2],
              "palabras_promedio": 80.0, "palabras_min": 20, "palabras_max": 150}]

    def aggregate(pipeline):
        if "$group" in pipeline[-1]:
            return stats
        query_is_empty = pipeline[0]["$vectorSearch"]["queryVector"] == [0.0] * 384
        return [] if query_is_empty else [chunk(ART_1, "Uno", 0.9), chunk(ART_2, "Dos", 0.7)]

    database.chunks.aggregate.side_effect = aggregate
    client = mock.MagicMock()
    client.__getitem__.return_value = database
    vectors = {"agua": [0.1] * 384, "nada": [0.0] * 384}

    with mock.patch.object(comp, "MongoClient", return_value=client), mock.patch.object(
        comp, "embed_query", side_effect=lambda text, model: vectors[text]
    ) as embed:
        code = comp.main(["--consultas", str(queries), "--limite", "2", "--salida", str(tmp_path / "out")])

    assert code == 0
    assert embed.call_count == 2  # un embedding por consulta, compartido por las tres estrategias
    search_calls = [c.args[0] for c in database.chunks.aggregate.call_args_list if "$vectorSearch" in c.args[0][0]]
    assert len(search_calls) == 6
    assert all(c[0]["$vectorSearch"]["limit"] == 2 for c in search_calls)  # mismo k

    def estrategia(pipeline):
        filtro = pipeline[0]["$vectorSearch"]["filter"]
        conditions = filtro.get("$and", [filtro])
        return next(c["estrategia_chunking"]["$eq"] for c in conditions if "estrategia_chunking" in c)

    assert {estrategia(c) for c in search_calls} == {"fixed-size", "sentence-aware", "semantic"}

    output = sorted((tmp_path / "out").iterdir())
    data = json.loads(next(p for p in output if p.suffix == ".json").read_text(encoding="utf-8"))
    sa = data["resultados"][0]["por_estrategia"]["sentence-aware"]
    assert sa["precision_en_k"] == 0.5 and sa["articulos_relevantes_encontrados"] == "1/1"
    assert sa["hit"] == 1 and sa["reciprocal_rank"] == 1.0
    assert sa["recuperados"][0]["chunk_id"]
    assert data["metricas"][0]["estrategia"] == "fixed-size" and data["metricas"][0]["hit_at_2"] == 1.0
    assert "Sin evidencia" in data["resultados"][1]["por_estrategia"]["semantic"]["nota"]

    comparacion = next(p for p in output if p.name.startswith("comparacion_") and p.suffix == ".csv")
    rows = list(csv.DictReader(comparacion.open(encoding="utf-8-sig")))
    assert {"relevancia", "cobertura", "precision"} <= set(rows[0])
    assert len(rows) == 2 * 3 + 3  # C01: 2 chunks x 3 estrategias; C02: una fila "sin evidencia" por estrategia
    assert rows[0]["chunk_id"]

    metricas = next(p for p in output if p.name.startswith("metricas_"))
    metric_rows = list(csv.DictReader(metricas.open(encoding="utf-8-sig")))
    assert [r["estrategia"] for r in metric_rows] == ["fixed-size", "sentence-aware", "semantic"]
    assert all(r["consultas_evaluadas"] == "1" for r in metric_rows)

    estadisticas = next(p for p in output if p.name.startswith("estadisticas_"))
    stat_rows = list(csv.DictReader(estadisticas.open(encoding="utf-8-sig")))
    assert stat_rows[1]["estrategia"] == "sentence-aware" and stat_rows[1]["chunks_por_articulo"] == "5.0"
    assert stat_rows[2]["estrategia"] == "semantic" and stat_rows[2]["chunks"] == "0"
