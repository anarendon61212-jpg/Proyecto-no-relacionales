import json
import sys
from pathlib import Path
from unittest import mock

from bson import ObjectId

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import demostracion as demo  # noqa: E402
from app import main  # noqa: E402


def test_plantilla_cubre_los_casos_obligatorios():
    cases = demo.load_cases(demo.DEFAULT_CASES)
    endpoints = {case["endpoint"] for case in cases}
    assert {"/search", "/rag", "/imagenes/similares", "/imagenes/buscar"} <= endpoints
    comparativo = next(case for case in cases if case.get("variar"))
    assert comparativo["variar"]["estrategia_chunking"] == ["fixed-size", "sentence-aware", "semantic"]
    assert [run["payload"]["estrategia_chunking"] for run in demo.expand(comparativo)] == [
        "fixed-size", "sentence-aware", "semantic"
    ]


def test_ejecuta_los_casos_contra_la_api_y_guarda_evidencia(client, database, tmp_path):
    database.imagenes.aggregate.return_value = [
        {"_id": ObjectId(), "url": "https://img/1.jpg", "categoria": "arquitectura", "score": 0.9, "articulos": []}
    ]
    database.imagenes.find_one.return_value = {"_id": ObjectId(), "embedding": [0.1] * 512}
    cases = tmp_path / "casos.json"
    cases.write_text(json.dumps({"casos": [
        {"id": "D1", "nombre": "Semántica", "tipo": "texto-texto", "endpoint": "/search",
         "payload": {"query": "agua", "modo": "vector"}},
        {"id": "D3", "nombre": "Imagen", "tipo": "imagen-imagen", "endpoint": "/imagenes/similares",
         "payload": {"clave": "CAMBIAR-clave"}},
        {"id": "D4", "nombre": "Texto-imagen", "tipo": "multimodal", "endpoint": "/imagenes/buscar",
         "payload": {"texto": "techos verdes"}},
        {"id": "D6", "nombre": "Comparativo", "tipo": "chunking", "endpoint": "/rag",
         "payload": {"question": "¿Qué pasó?"},
         "variar": {"estrategia_chunking": ["fixed-size", "semantic"]}},
    ]}), encoding="utf-8")

    with mock.patch.object(main, "generate_answer", return_value="Respuesta [1]"), mock.patch.object(
        main, "embed_image_query", return_value=[0.1] * 512
    ):
        code = demo.main(["--casos", str(cases), "--salida", str(tmp_path / "out")], client=client)

    assert code == 0
    data = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    by_id = {case["id"]: case for case in data["casos"]}
    assert "omitido" in by_id["D3"]  # tiene CAMBIAR: no se ejecuta
    assert by_id["D1"]["ejecuciones"][0]["status"] == 200
    runs = by_id["D6"]["ejecuciones"]
    assert [r["variante"] for r in runs] == ["fixed-size", "semantic"]
    assert all(r["respuesta"]["respuesta"] == "Respuesta [1]" for r in runs)

    summary = next((tmp_path / "out").glob("*.md")).read_text(encoding="utf-8")
    assert "## D6 — Comparativo" in summary and "### semantic" in summary
    assert "Respuesta [1]" in summary and "https://img/1.jpg" in summary
    assert "Omitido" in summary


def test_api_caida_termina_con_error(tmp_path):
    import httpx

    def handler(request):
        raise httpx.ConnectError("conexión rechazada")

    client = httpx.Client(base_url="http://api", transport=httpx.MockTransport(handler))
    assert demo.main(["--salida", str(tmp_path)], client=client) == 1


def test_caso_con_error_http_se_reporta(client, database, tmp_path):
    cases = tmp_path / "casos.json"
    cases.write_text(json.dumps({"casos": [
        {"id": "D1", "nombre": "Malo", "tipo": "x", "endpoint": "/search", "payload": {"query": "a"}},
    ]}), encoding="utf-8")
    assert demo.main(["--casos", str(cases), "--salida", str(tmp_path / "out")], client=client) == 1
    summary = next((tmp_path / "out").glob("*.md")).read_text(encoding="utf-8")
    assert "HTTP 422" in summary and "**Error:**" in summary
