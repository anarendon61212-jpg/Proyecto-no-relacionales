"""Ejecuta los casos de la demostración contra la API y guarda la evidencia (entregable 7).

Con la API corriendo (uvicorn app.main:app --app-dir backend), desde la raíz del repositorio:
    python backend/scripts/demostracion.py
    python backend/scripts/demostracion.py --api http://127.0.0.1:8000 --casos data/demostracion.json

Guarda en resultados/:
- demostracion_<fecha>.json: petición, código HTTP, tiempo y respuesta completa de cada caso.
- demostracion_<fecha>.md: resumen legible de cada caso (resultados, respuesta, fuentes e
  imágenes), listo para pegar en el informe.

Un caso con "CAMBIAR" en su payload se omite: hay que adaptarlo al dataset real primero.
Termina con código 1 si la API no responde o algún caso falla.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from app.config import PROJECT_ROOT

DEFAULT_CASES = PROJECT_ROOT / "data" / "demostracion.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "resultados"
PLACEHOLDER = "CAMBIAR"
FRAGMENTO_MAX = 220  # caracteres de cada fragmento en el resumen


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["casos"] if isinstance(data, dict) else data
    ids = [case.get("id") for case in cases]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("cada caso necesita un 'id' único")
    for case in cases:
        if not case.get("endpoint", "").startswith("/") or not isinstance(case.get("payload"), dict):
            raise ValueError(f"caso {case['id']}: necesita 'endpoint' (/...) y 'payload' (objeto)")
    return cases


def expand(case: dict) -> list[dict]:
    """Un caso con 'variar' se convierte en una ejecución por cada valor."""
    variar = case.get("variar") or {}
    if not variar:
        return [{"etiqueta": case["id"], "payload": case["payload"]}]
    (campo, valores), = variar.items()
    return [
        {"etiqueta": f"{case['id']} [{valor}]", "variante": valor, "payload": {**case["payload"], campo: valor}}
        for valor in valores
    ]


def is_pending(case: dict) -> bool:
    return PLACEHOLDER in json.dumps(case["payload"], ensure_ascii=False)


def run_case(client: httpx.Client, case: dict) -> dict:
    entry = {key: case.get(key) for key in ("id", "nombre", "tipo", "endpoint")}
    if is_pending(case):
        entry["omitido"] = "El caso tiene valores 'CAMBIAR': adáptalo al dataset real."
        return entry
    entry["ejecuciones"] = []
    for run in expand(case):
        started = time.perf_counter()
        try:
            response = client.post(case["endpoint"], json=run["payload"])
            body = response.json() if response.content else None
            status = response.status_code
        except (httpx.HTTPError, ValueError) as exc:
            body, status = {"detail": str(exc)}, None
        entry["ejecuciones"].append({
            "etiqueta": run["etiqueta"],
            "variante": run.get("variante"),
            "payload": run["payload"],
            "status": status,
            "tiempo_ms": round((time.perf_counter() - started) * 1000),
            "respuesta": body,
        })
    return entry


def _short(text, limit=FRAGMENTO_MAX) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize_run(endpoint: str, body: dict) -> list[str]:
    """Líneas Markdown con lo esencial de una respuesta."""
    lines: list[str] = []
    if endpoint == "/search":
        for n, r in enumerate(body.get("results", []), start=1):
            fragmento = (r.get("fragmento") or {}).get("texto")
            lines.append(
                f"{n}. **{r.get('titulo')}** ({r.get('idioma')}, {str(r.get('fecha', ''))[:10]}, "
                f"{r.get('categoria', 's/c')}) · score {r.get('score')}"
                + (f"\n   > {_short(fragmento)}" if fragmento else "")
            )
    elif endpoint == "/rag":
        lines.append(f"**Respuesta** ({body.get('modelo')}):\n\n> {_short(body.get('respuesta'), 2000)}\n")
        lines.append(f"`consulta_id`: {body.get('consulta_id')}\n")
        lines.append("| # | Artículo | chunk | score | Fragmento |\n|---|---|---|---|---|")
        for f in body.get("fuentes", []):
            lines.append(
                f"| {f.get('numero')} | {f.get('titulo')} | {f.get('chunk_index')} | "
                f"{round(f.get('score') or 0, 4)} | {_short(f.get('fragmento'), 120).replace('|', '/')} |"
            )
        if body.get("imagenes"):
            lines.append("\n**Imágenes de los artículos fuente:** " + ", ".join(
                i.get("url", "") for i in body["imagenes"]
            ))
    else:  # imágenes
        for n, r in enumerate(body.get("results", []), start=1):
            articulos = ", ".join(a.get("titulo", "") for a in r.get("articulos", [])) or "ninguno"
            lines.append(
                f"{n}. {r.get('url')} ({r.get('categoria')}) · score {round(r.get('score') or 0, 4)} "
                f"· artículos: {articulos}"
            )
    if len(lines) == 0:
        lines.append("_Sin resultados._")
    return lines


def write_markdown(path: Path, results: list[dict], metadata: dict) -> None:
    out = [
        "# Evidencia de la demostración",
        "",
        f"Fecha: {metadata['fecha']} · API: {metadata['api']} · Casos: {metadata['archivo_casos']}",
        "",
    ]
    for entry in results:
        out += [f"## {entry['id']} — {entry['nombre']}", "", f"Tipo: {entry['tipo']} · `POST {entry['endpoint']}`", ""]
        if "omitido" in entry:
            out += [f"_Omitido: {entry['omitido']}_", ""]
            continue
        for run in entry["ejecuciones"]:
            if run.get("variante"):
                out += [f"### {run['variante']}", ""]
            out += [
                "```json", json.dumps(run["payload"], ensure_ascii=False, indent=2), "```", "",
                f"HTTP {run['status']} · {run['tiempo_ms']} ms", "",
            ]
            if run["status"] == 200 and isinstance(run["respuesta"], dict):
                out += summarize_run(entry["endpoint"], run["respuesta"])
            else:
                detail = (run["respuesta"] or {}).get("detail") if isinstance(run["respuesta"], dict) else run["respuesta"]
                out.append(f"**Error:** {detail}")
            out.append("")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="URL base de la API.")
    parser.add_argument("--casos", type=Path, default=DEFAULT_CASES, help="JSON con los casos.")
    parser.add_argument("--salida", type=Path, default=DEFAULT_OUTPUT, help="Carpeta de resultados.")
    parser.add_argument("--timeout", type=float, default=120, help="Segundos máximos por petición.")
    return parser.parse_args(argv)


def main(argv=None, client: httpx.Client | None = None) -> int:
    args = parse_args(argv)
    cases = load_cases(args.casos)
    client = client or httpx.Client(base_url=args.api, timeout=args.timeout)
    try:
        try:
            health = client.get("/health")
        except httpx.HTTPError as exc:
            print(f"La API no responde en {args.api}: {exc}")
            print("Arráncala con: uvicorn app.main:app --app-dir backend")
            return 1
        if health.status_code != 200:
            print(f"La API responde pero MongoDB no está disponible: {health.text}")
            return 1
        results = []
        for case in cases:
            entry = run_case(client, case)
            results.append(entry)
            if "omitido" in entry:
                print(f"{case['id']}: OMITIDO ({entry['omitido']})")
            for run in entry.get("ejecuciones", []):
                print(f"{run['etiqueta']}: HTTP {run['status']} en {run['tiempo_ms']} ms")
    finally:
        client.close()

    fecha = datetime.now(timezone.utc)
    metadata = {
        "fecha": fecha.isoformat(timespec="seconds"),
        "api": args.api,
        "archivo_casos": str(args.casos.relative_to(PROJECT_ROOT) if args.casos.is_relative_to(PROJECT_ROOT) else args.casos),
    }
    args.salida.mkdir(parents=True, exist_ok=True)
    stamp = fecha.strftime("%Y%m%d-%H%M%S")
    json_path = args.salida / f"demostracion_{stamp}.json"
    md_path = args.salida / f"demostracion_{stamp}.md"
    json_path.write_text(
        json.dumps({**metadata, "casos": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(md_path, results, metadata)
    for path in (json_path, md_path):
        print(f"Guardado: {path}")

    failed = [run["etiqueta"] for e in results for run in e.get("ejecuciones", []) if run["status"] != 200]
    if failed:
        print(f"Casos con error: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
