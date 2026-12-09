"""Evaluación automática del pipeline RAG con RAGAS (nota extra del enunciado).

Para cada par (pregunta, ground_truth) ejecuta el mismo flujo que POST /rag (recuperación con
prefiltro, respuesta de Gemini con temperatura 0 y registro en `consultas`) y mide:
- faithfulness: la respuesta es consistente con el contexto recuperado (no inventa).
- answer_relevancy: la respuesta es pertinente a la pregunta.
- context_recall: el contexto recuperado cubre la respuesta esperada (usa ground_truth).

El LLM juez es Gemini (gratuito, mismo GEMINI_API_KEY) y los embeddings de answer_relevancy
son los del proyecto (EMBEDDING_MODEL), así no se necesita una cuenta de OpenAI.

Instalación (aparte, porque es opcional):
    pip install -r backend/requirements-ragas.txt

Ejemplos (desde la raíz del repositorio):
    python backend/scripts/evaluar_ragas.py                                   # 20+ pares del corpus real
    python backend/scripts/evaluar_ragas.py --pares data/evaluacion_ragas_ejemplo.json --estrategias sentence-aware

Guarda un documento por par y estrategia en la colección `evaluaciones` (con consulta_id
hacia `consultas`) y en resultados/ ragas_<fecha>.json y ragas_<fecha>.csv con el promedio
por estrategia. Con la cuota gratuita de Gemini conviene evaluar una estrategia a la vez.
"""

import argparse
import csv
import json
import math
import re
import sys
import time as time_module
from datetime import datetime, time, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from app.chunking import ESTRATEGIAS
from app.config import PROJECT_ROOT, get_settings
from app.embeddings import EmbeddingError, embed_query, embed_texts
from app.llm import LLMError, generate_answer
from app.rag import RagQuery, answer_question

DEFAULT_PAIRS = PROJECT_ROOT / "data" / "evaluacion_ragas.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "resultados"
METRICAS = ("faithfulness", "answer_relevancy", "context_recall")
MINIMO_PARES = 20  # mínimo que pide el enunciado
# Capa gratuita de Gemini: pocas solicitudes por minuto. Se espera entre respuestas y, si Gemini
# responde 429 por minuto, se reintenta tras el tiempo que indica. El límite diario no se reintenta.
PAUSA_POR_DEFECTO = 4.5  # segundos entre respuestas (~13 por minuto)
REINTENTOS_429 = 6
_RETRY_IN = re.compile(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", re.IGNORECASE)


class RagasError(RuntimeError):
    """RAGAS no está instalado o la evaluación falló."""


def parse_date(value: str | None, end_of_day: bool = False) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if len(value) == 10 and end_of_day:
        parsed = datetime.combine(parsed.date(), time.max)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def load_pairs(path: Path) -> tuple[list[dict], list[str]]:
    """Pares con ground_truth y los ids omitidos por no tenerlo."""
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = data["pares"] if isinstance(data, dict) else data
    valid, skipped = [], []
    for pair in pairs:
        if not pair.get("id") or not str(pair.get("pregunta", "")).strip():
            raise ValueError("cada par necesita 'id' y 'pregunta'")
        if str(pair.get("ground_truth", "")).strip():
            valid.append(pair)
        else:
            skipped.append(pair["id"])
    return valid, skipped


def build_query(pair: dict, estrategia: str, k: int) -> RagQuery:
    filtros = pair.get("filtros") or {}
    return RagQuery(
        question=pair["pregunta"].strip(),
        estrategia_chunking=estrategia,
        limit=k,
        idioma=filtros.get("idioma"),
        fecha_desde=parse_date(filtros.get("fecha_desde")),
        fecha_hasta=parse_date(filtros.get("fecha_hasta"), end_of_day=True),
        categoria=filtros.get("categoria"),
    )


def retry_delay(message: str, default: float = 30.0) -> float:
    """Segundos que Gemini pide esperar ("Please retry in 18.6s" / "2h17m3s"), con margen."""
    match = _RETRY_IN.search(message)
    if not match:
        return default
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds) + 2


def with_rate_limit_retry(generate, sleep=time_module.sleep, retries: int = REINTENTOS_429):
    """Envuelve generate_answer: ante un 429 por minuto espera y reintenta; por día, se detiene."""

    def wrapped(*args, **kwargs):
        for attempt in range(retries + 1):
            try:
                return generate(*args, **kwargs)
            except LLMError as exc:
                message = str(exc)
                if "(429)" not in message or attempt == retries:
                    raise
                if "per day" in message.lower():
                    raise LLMError(
                        "Se agotó la cuota DIARIA de Gemini para este modelo. Usa otro modelo "
                        f"(GEMINI_MODEL) o espera a que se reinicie. Detalle: {message}"
                    ) from exc
                delay = retry_delay(message)
                print(f"    Gemini pidió esperar (límite por minuto): reintento en {delay:.0f} s")
                sleep(delay)
        raise AssertionError("inalcanzable")

    return wrapped


def generate_samples(
    database, settings, pairs, estrategia: str, k: int, pausa: float = 0.0, sleep=time_module.sleep
) -> list[dict]:
    """Ejecuta el flujo RAG para cada par. Devuelve una muestra por par (con o sin contexto)."""
    samples = []
    generate = with_rate_limit_retry(generate_answer, sleep=sleep)
    for position, pair in enumerate(pairs):
        if position and pausa:
            sleep(pausa)
        query = build_query(pair, estrategia, k)
        vector = embed_query(query.question, settings["embedding_model"])
        result = answer_question(database, settings, query, vector, generate=generate)
        samples.append({
            "par_id": pair["id"],
            "consulta_id": result.consulta_id,
            "user_input": query.question,
            "retrieved_contexts": [chunk["chunk_texto"] for chunk in result.chunks],
            "response": result.answer,
            "reference": pair["ground_truth"].strip(),
        })
        print(f"  {pair['id']} [{estrategia}]: {len(result.chunks)} chunks recuperados")
    return samples


def run_ragas(samples: list[dict], settings: dict, judge_model: str, max_workers: int) -> list[dict]:
    """Evalúa las muestras con RAGAS. Devuelve una fila de puntajes por muestra."""
    try:
        from langchain_core.embeddings import Embeddings
        from langchain_google_genai import ChatGoogleGenerativeAI
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, context_recall, faithfulness
        from ragas.run_config import RunConfig
    except ImportError as exc:
        raise RagasError(
            f"Falta instalar RAGAS ({exc}). Ejecuta: pip install -r backend/requirements-ragas.txt"
        ) from exc

    class ProjectEmbeddings(Embeddings):
        """Embeddings del proyecto (multilingües) para answer_relevancy."""

        def embed_documents(self, texts):
            return embed_texts(list(texts), settings["embedding_model"])

        def embed_query(self, text):
            return embed_texts([text], settings["embedding_model"])[0]

    judge = ChatGoogleGenerativeAI(
        model=judge_model, google_api_key=settings["gemini_api_key"], temperature=0
    )
    dataset = EvaluationDataset.from_list([
        {key: sample[key] for key in ("user_input", "retrieved_contexts", "response", "reference")}
        for sample in samples
    ])
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_recall],
            llm=LangchainLLMWrapper(judge),
            embeddings=LangchainEmbeddingsWrapper(ProjectEmbeddings()),
            # Reintentos amplios: con la cuota gratuita el juez recibe 429 por minuto con frecuencia.
            run_config=RunConfig(max_workers=max_workers, timeout=180, max_retries=15, max_wait=90),
            show_progress=True,
        )
    except Exception as exc:  # Errores de red o de cuota del juez.
        raise RagasError(f"La evaluación con RAGAS falló: {exc}") from exc
    return list(result.scores)


def clean_score(value) -> float | None:
    """NaN (métrica que no se pudo calcular) se guarda como null."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else round(value, 4)


def ragas_version() -> str:
    try:
        from importlib.metadata import version

        return f"ragas-{version('ragas')}"
    except Exception:
        return "ragas"


def build_documents(samples, scores, estrategia, settings, judge_model, lote, fecha) -> list[dict]:
    documents = []
    for sample, row in zip(samples, scores):
        doc = {
            "lote": lote,
            "par_id": sample["par_id"],
            "pregunta": sample["user_input"],
            "ground_truth": sample["reference"],
            "estrategia_chunking": estrategia,
            "num_contextos": len(sample["retrieved_contexts"]),
            **{metric: clean_score(row.get(metric)) for metric in METRICAS},
            "modelo_eval": ragas_version(),
            "modelo_juez": judge_model,
            "modelo_embeddings": settings["embedding_model"],
            "fecha": fecha,
        }
        if sample["consulta_id"] is not None:
            doc["consulta_id"] = sample["consulta_id"]
        documents.append(doc)
    return documents


def summarize(documents: list[dict], estrategias) -> list[dict]:
    rows = []
    for estrategia in estrategias:
        docs = [d for d in documents if d["estrategia_chunking"] == estrategia]
        row = {"estrategia": estrategia, "pares": len(docs)}
        for metric in METRICAS:
            values = [d[metric] for d in docs if d[metric] is not None]
            row[metric] = round(sum(values) / len(values), 4) if values else None
            row[f"{metric}_n"] = len(values)
        rows.append(row)
    return rows


def write_outputs(output_dir: Path, documents, summary, metadata) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = metadata["fecha"].strftime("%Y%m%d-%H%M%S")
    json_path = output_dir / f"ragas_{stamp}.json"
    csv_path = output_dir / f"ragas_{stamp}.csv"
    json_path.write_text(
        json.dumps({**metadata, "resumen": summary, "evaluaciones": documents},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return [json_path, csv_path]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pares", type=Path, default=DEFAULT_PAIRS, help="JSON con los pares pregunta/ground_truth.")
    parser.add_argument("--estrategias", nargs="+", choices=ESTRATEGIAS, default=list(ESTRATEGIAS))
    parser.add_argument("--k", type=int, default=5, help="Chunks recuperados por pregunta (igual para todas).")
    parser.add_argument("--modelo-juez", default=None, help="Modelo de Gemini que actúa como juez (por defecto GEMINI_MODEL).")
    parser.add_argument("--workers", type=int, default=1, help="Llamadas simultáneas al juez (bajo por la cuota gratuita).")
    parser.add_argument(
        "--pausa", type=float, default=PAUSA_POR_DEFECTO,
        help="Segundos entre respuestas generadas, para no pasar el límite por minuto de Gemini.",
    )
    parser.add_argument("--salida", type=Path, default=DEFAULT_OUTPUT, help="Carpeta de resultados.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    pairs, skipped = load_pairs(args.pares)
    if skipped:
        print(f"Pares sin ground_truth (omitidos): {', '.join(skipped)}")
    if not pairs:
        print("No hay pares con ground_truth: complétalos en", args.pares)
        return 1
    if len(pairs) < MINIMO_PARES:
        print(f"Aviso: {len(pairs)} pares con ground_truth; el enunciado pide al menos {MINIMO_PARES}.")
    if not settings["gemini_api_key"]:
        print("Falta GEMINI_API_KEY en .env: Gemini genera las respuestas y actúa como juez.")
        return 1
    judge_model = args.modelo_juez or settings["gemini_model"]
    fecha = datetime.now(timezone.utc)
    lote = fecha.strftime("ragas-%Y%m%d-%H%M%S")

    client = MongoClient(settings["mongodb_uri"], serverSelectionTimeoutMS=5000)
    documents: list[dict] = []
    try:
        database = client[settings["database_name"]]
        client.admin.command("ping")
        for estrategia in args.estrategias:
            print(f"Estrategia {estrategia}: generando respuestas...")
            samples = generate_samples(database, settings, pairs, estrategia, args.k, pausa=args.pausa)
            sin_contexto = [s["par_id"] for s in samples if not s["retrieved_contexts"]]
            if sin_contexto:
                print(f"  Sin chunks que cumplan los filtros (se omiten): {', '.join(sin_contexto)}")
            samples = [s for s in samples if s["retrieved_contexts"]]
            if not samples:
                continue
            print(f"Estrategia {estrategia}: evaluando {len(samples)} respuestas con RAGAS ({judge_model})...")
            scores = run_ragas(samples, settings, judge_model, args.workers)
            batch = build_documents(samples, scores, estrategia, settings, judge_model, lote, fecha)
            database.evaluaciones.insert_many([dict(doc) for doc in batch])
            documents.extend(batch)
    except (EmbeddingError, LLMError, RagasError) as exc:
        print(f"Error: {exc}")
        return 1
    except PyMongoError as exc:
        print(f"No se pudo consultar MongoDB (¿índice vectorial en estado READY?): {exc}")
        return 1
    finally:
        client.close()

    if not documents:
        print("No se evaluó ninguna respuesta.")
        return 1
    summary = summarize(documents, args.estrategias)
    metadata = {
        "fecha": fecha, "lote": lote, "pares": str(args.pares), "k": args.k,
        "modelo_juez": judge_model, "modelo_respuesta": settings["gemini_model"],
        "modelo_embeddings": settings["embedding_model"], "modelo_eval": ragas_version(),
    }
    for path in write_outputs(args.salida, documents, summary, metadata):
        print(f"Guardado: {path}")
    for row in summary:
        print(f"{row['estrategia']}: " + ", ".join(f"{m}={row[m]}" for m in METRICAS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
