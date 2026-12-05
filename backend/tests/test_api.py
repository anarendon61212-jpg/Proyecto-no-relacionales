from unittest import mock

from bson import ObjectId
from pymongo.errors import OperationFailure

from app import main
from app.llm import LLMError, build_prompt
from app.rag import HISTORIAL_MAXIMO
from conftest import ART_1, ART_2, ART_3, chunk


def test_search_texto_no_usa_embeddings(client, database):
    with mock.patch.object(main, "embed_query") as embed:
        response = client.post("/search", json={"query": "agua", "modo": "texto"})
    assert response.status_code == 200
    assert [r["titulo"] for r in response.json()["results"]] == ["Uno", "Dos"]
    embed.assert_not_called()
    database.chunks.aggregate.assert_not_called()


def test_search_vector_agrupa_por_articulo(client, database):
    response = client.post(
        "/search",
        json={"query": "agua", "modo": "vector", "idioma": "es", "estrategia_chunking": "fixed-size"},
    )
    body = response.json()
    assert response.status_code == 200
    assert [r["_id"] for r in body["results"]] == [str(ART_2), str(ART_3)]
    assert body["results"][0]["fragmento"]["chunk_index"] == 0  # el chunk con mejor score

    pipeline = database.chunks.aggregate.call_args.args[0]
    vector_stage = pipeline[0]["$vectorSearch"]
    # Prefiltro: idioma y estrategia se filtran dentro de $vectorSearch, no después del $lookup.
    assert vector_stage["filter"] == {"$and": [
        {"estrategia_chunking": {"$eq": "fixed-size"}}, {"idioma": {"$eq": "es"}},
    ]}
    assert vector_stage["numCandidates"] >= vector_stage["limit"]
    assert not any("$match" in stage for stage in pipeline)
    assert {"$project": {"embedding": 0}} in pipeline


def test_search_filtra_fecha_y_categoria_en_vector_search(client, database):
    response = client.post("/search", json={
        "query": "agua", "modo": "hibrido", "idioma": "en", "categoria": "solar",
        "fecha_desde": "2024-01-01T00:00:00Z", "fecha_hasta": "2024-12-31T23:59:59Z",
    })
    assert response.status_code == 200
    conditions = database.chunks.aggregate.call_args.args[0][0]["$vectorSearch"]["filter"]["$and"]
    fields = [next(iter(c)) for c in conditions]
    assert fields == ["idioma", "categoria", "fecha", "fecha"]
    assert "$gte" in conditions[2]["fecha"] and "$lte" in conditions[3]["fecha"]
    # La búsqueda textual usa las reglas del idioma pedido y los mismos filtros.
    text_query = database.articulos.find.call_args.args[0]
    assert text_query["$text"] == {"$search": "agua", "$language": "en"}
    assert text_query["categoria"] == "solar" and set(text_query["fecha"]) == {"$gte", "$lte"}


def test_search_rechaza_idioma_no_soportado(client):
    response = client.post("/search", json={"query": "agua", "idioma": "fr"})
    assert response.status_code == 422


def test_search_hibrido_combina_con_rrf(client):
    response = client.post("/search", json={"query": "agua"})
    results = response.json()["results"]
    assert response.json()["modo"] == "hibrido"
    # El artículo 2 aparece en ambos rankings, así que debe quedar primero.
    assert results[0]["_id"] == str(ART_2)
    assert results[0]["score_texto"] == 3.0 and results[0]["score_vector"] == 0.91
    assert {r["_id"] for r in results} == {str(ART_1), str(ART_2), str(ART_3)}


def test_search_sin_indice_vectorial_responde_503(client, database):
    database.chunks.aggregate.side_effect = OperationFailure("index not found")
    response = client.post("/search", json={"query": "agua", "modo": "vector"})
    assert response.status_code == 503
    assert "chunks_vector_index" in response.json()["detail"]


def test_rag_responde_con_fuentes_y_registra_la_consulta(client, database):
    database.chunks.aggregate.return_value = database.chunks.aggregate.return_value[:2]
    consulta_id = ObjectId()
    database.consultas.insert_one.return_value.inserted_id = consulta_id
    with mock.patch.object(main, "generate_answer", return_value="Respuesta [1]") as llm:
        response = client.post(
            "/rag", json={"question": "¿Qué pasó?", "limit": 2, "usuario_id": "u1", "idioma": "es"}
        )
    body = response.json()
    assert response.status_code == 200
    assert body["respuesta"] == "Respuesta [1]" and body["consulta_id"] == str(consulta_id)
    assert [f["numero"] for f in body["fuentes"]] == [1, 2]
    assert all(f["chunk_id"] for f in body["fuentes"])
    assert len(llm.call_args.args[1]) == 2  # solo `limit` chunks van como contexto
    assert llm.call_args.kwargs["temperature"] == 0.0
    vector_stage = database.chunks.aggregate.call_args.args[0][0]["$vectorSearch"]
    assert vector_stage["limit"] == 2
    assert vector_stage["filter"] == {"$and": [
        {"estrategia_chunking": {"$eq": "sentence-aware"}}, {"idioma": {"$eq": "es"}},
    ]}

    # Registro completo en `consultas`: permite reconstruir qué contexto recibió el LLM.
    consulta = database.consultas.insert_one.call_args.args[0]
    assert consulta["usuario_id"] == "u1" and consulta["k"] == 2
    assert consulta["filtros"] == {"idioma": "es"} and consulta["temperatura"] == 0.0
    assert consulta["modelo_embeddings"] and consulta["modelo_llm"]
    recuperados = consulta["recuperados"]
    assert [r["rank"] for r in recuperados] == [1, 2]
    assert all(isinstance(r["chunk_id"], ObjectId) and isinstance(r["score"], float) for r in recuperados)

    # El usuario guarda solo el resumen, con la referencia al registro completo.
    update = database.usuarios.update_one.call_args
    assert update.kwargs["upsert"] is True
    push = update.args[1]["$push"]["historial"]
    assert push["$slice"] == -HISTORIAL_MAXIMO
    assert push["$each"][0]["consulta_id"] == consulta_id


def test_rag_anonimo_registra_consulta_sin_historial(client, database):
    with mock.patch.object(main, "generate_answer", return_value="Respuesta"):
        response = client.post("/rag", json={"question": "¿Qué pasó?"})
    assert response.status_code == 200
    assert "usuario_id" not in database.consultas.insert_one.call_args.args[0]
    database.usuarios.update_one.assert_not_called()


def test_rag_si_falla_el_registro_igual_responde(client, database):
    database.consultas.insert_one.side_effect = OperationFailure("sin permiso")
    with mock.patch.object(main, "generate_answer", return_value="Respuesta"):
        response = client.post("/rag", json={"question": "¿Qué pasó?", "usuario_id": "u1"})
    assert response.status_code == 200
    assert response.json()["consulta_id"] is None
    database.usuarios.update_one.assert_not_called()


def test_get_consulta(client, database):
    consulta_id = ObjectId()
    database.consultas.find_one.return_value = {"_id": consulta_id, "pregunta": "¿Qué pasó?"}
    response = client.get(f"/consultas/{consulta_id}")
    assert response.status_code == 200 and response.json()["_id"] == str(consulta_id)

    database.consultas.find_one.return_value = None
    assert client.get(f"/consultas/{ObjectId()}").status_code == 404
    assert client.get("/consultas/no-es-un-id").status_code == 422


def test_consultas_de_un_usuario_ordenadas_por_fecha(client, database):
    database.consultas.find.return_value.sort.return_value.limit.return_value = [
        {"_id": ObjectId(), "pregunta": "segunda"}, {"_id": ObjectId(), "pregunta": "primera"},
    ]
    response = client.get("/usuarios/u1/consultas?limit=5")
    assert response.status_code == 200 and response.json()["count"] == 2
    assert database.consultas.find.call_args.args[0] == {"usuario_id": "u1"}
    database.consultas.find.return_value.sort.assert_called_with([("fecha", -1)])
    database.consultas.find.return_value.sort.return_value.limit.assert_called_with(5)


def test_rag_sin_chunks_no_llama_a_gemini(client, database):
    database.chunks.aggregate.return_value = []
    with mock.patch.object(main, "generate_answer") as llm:
        response = client.post("/rag", json={"question": "¿Qué pasó?"})
    assert response.status_code == 200
    assert response.json()["fuentes"] == []
    llm.assert_not_called()


def test_rag_error_de_gemini_responde_502(client):
    with mock.patch.object(main, "generate_answer", side_effect=LLMError("cuota agotada")):
        response = client.post("/rag", json={"question": "¿Qué pasó?"})
    assert response.status_code == 502
    assert "cuota agotada" in response.json()["detail"]


def test_prompt_numera_los_fragmentos():
    prompt = build_prompt("¿Pregunta?", [chunk(ART_1, "Uno", 0.9), chunk(ART_2, "Dos", 0.8, 3)])
    assert "[1] Uno · Fuente · 2024-05-01" in prompt
    assert "[2] Dos" in prompt and "Texto del chunk 3 de Dos" in prompt
    assert prompt.endswith("Pregunta: ¿Pregunta?")
