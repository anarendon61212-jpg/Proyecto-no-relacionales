"""Genera data/dataset.json multifuente (ES/EN) con metadatos heterogéneos y 60 imágenes N:M.

Fuentes reutilizables:
- OpenAlex API (ES/EN): artículos científicos de acceso abierto (2022-2024, CC BY / OA).
- Banco Mundial Documents & Reports API (ES/EN): informes de agencia pública (CC BY 3.0 IGO).
- The Guardian Open Platform API (EN): noticias de energía, clima y tecnología (si responde la API).
- Wikipedia API (ES/EN): artículos enciclopédicos de referencia (CC BY-SA 4.0).
- Wikimedia Commons API: 60 imágenes libres con atribución en relación N:M.
"""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
HEADERS = {
    "User-Agent": "UCaldasNoSQLRAG/2.1 (https://github.com/anarendon61212-jpg/Proyecto-no-relacionales; academic-project@ucaldas.edu.co)"
}

# --- 1. The Guardian (EN, noticias 2022-2024) ---
GUARDIAN_QUERIES = [
    ("energia_solar", "solar power", 3),
    ("energia_eolica", "wind power", 3),
    ("movilidad_electrica", "electric vehicle", 3),
    ("arquitectura_sostenible", "green building", 3),
    ("cambio_climatico", "paris agreement emissions", 3),
    ("tecnologia_verde", "green hydrogen battery storage", 3),
]

# --- 2. Banco Mundial (ES/EN, informes de agencias públicas) ---
WORLDBANK_QUERIES = [
    ("energia_solar", "solar", "Spanish", 4),
    ("cambio_climatico", "climatico", "Spanish", 4),
    ("movilidad_electrica", "transporte", "Spanish", 4),
    ("tecnologia_verde", "renovable", "Spanish", 4),
    ("arquitectura_sostenible", "urbano sostenible", "Spanish", 4),
    ("energia_eolica", "wind energy", "English", 4),
    ("tecnologia_verde", "energy storage", "English", 4),
    ("cambio_climatico", "climate policy", "English", 4),
]

# --- 3. OpenAlex (ES y EN, artículos científicos de acceso abierto 2022-2024) ---
OPENALEX_QUERIES = [
    # Español (24 artículos)
    ("energia_solar", "energía solar fotovoltaica eficiencia", "es", 4),
    ("energia_eolica", "energía eólica aerogeneradores renovable", "es", 4),
    ("movilidad_electrica", "vehículos eléctricos movilidad sostenible baterías", "es", 4),
    ("arquitectura_sostenible", "arquitectura sostenible bioclimática eficiencia energética", "es", 4),
    ("cambio_climatico", "cambio climático transición energética descarbonización", "es", 4),
    ("tecnologia_verde", "hidrógeno verde redes inteligentes almacenamiento energía", "es", 4),
    # Inglés (24 artículos, incluye 2024 para C02)
    ("energia_solar", "solar photovoltaic efficiency perovskite", "en", 4),
    ("energia_eolica", "offshore wind turbine renewable energy", "en", 4),
    ("movilidad_electrica", "electric vehicle battery sustainable transport", "en", 4),
    ("arquitectura_sostenible", "sustainable architecture green building energy efficiency", "en", 4),
    ("cambio_climatico", "climate policy net zero carbon emissions cities", "en", 4),
    ("tecnologia_verde", "smart grid green hydrogen energy storage technology", "en", 4),
]

# --- 4. Wikipedia (ES/EN, base enciclopédica balanceada) ---
WIKI_ES = {
    "energia_solar": ["Energía solar", "Energía solar fotovoltaica", "Célula solar de perovskita", "Energía termosolar"],
    "energia_eolica": ["Energía eólica", "Aerogenerador", "Energía eólica marina", "Energía renovable"],
    "movilidad_electrica": ["Vehículo eléctrico", "Batería de iones de litio", "Movilidad sostenible", "Autobús eléctrico"],
    "arquitectura_sostenible": ["Arquitectura sustentable", "Arquitectura bioclimática", "Edificio de energía cero", "Techo verde"],
    "cambio_climatico": ["Cambio climático", "Acuerdo de París", "Neutralidad de carbono", "Economía circular"],
    "tecnologia_verde": ["Red eléctrica inteligente", "Hidrógeno verde", "Almacenamiento de energía", "Energía geotérmica"],
}

WIKI_EN = {
    "energia_solar": ["Solar energy", "Photovoltaics", "Perovskite solar cell", "Agrivoltaics"],
    "energia_eolica": ["Wind power", "Offshore wind power", "Wind turbine", "Renewable energy"],
    "movilidad_electrica": ["Electric vehicle", "Solid-state battery", "Vehicle-to-grid", "Sustainable transport"],
    "arquitectura_sostenible": ["Sustainable architecture", "Zero-energy building", "Passive house", "Green roof"],
    "cambio_climatico": ["Climate change", "Paris Agreement", "Direct air capture", "Circular economy"],
    "tecnologia_verde": ["Smart grid", "Green hydrogen", "Grid energy storage", "Flow battery"],
}

# --- 5. Imágenes Wikimedia Commons ---
IMAGE_QUERIES = {
    "energia_solar": ("solar panels farm", 15),
    "energia_eolica": ("wind turbine renewable energy", 15),
    "movilidad_electrica": ("electric car charging station", 15),
    "arquitectura_sostenible": ("green building sustainable architecture", 15),
}

LICENSE_BY_SOURCE = {
    "The Guardian": "The Guardian Open Platform (uso académico no comercial)",
    "Banco Mundial (Documents & Reports)": "CC BY 3.0 IGO (Banco Mundial)",
    "OpenAlex (Acceso Abierto)": "CC BY / Open Access",
    "Wikipedia (ES)": "CC BY-SA 4.0",
    "Wikipedia (EN)": "CC BY-SA 4.0",
}


def fetch_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries - 1:
                wait = int(exc.headers.get("Retry-After", 4 * (attempt + 1)))
                print(f"  Rate limit (429), esperando {wait}s...")
                time.sleep(wait)
                continue
            raise
    return {}


def clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", (text or "")).strip()


def clean_tags(items: list[str], limit: int = 6) -> list[str]:
    cleaned = []
    for item in items:
        if isinstance(item, str):
            val = re.sub(r"\s+", " ", item).strip().lower()
            if val and val not in cleaned:
                cleaned.append(val)
        if len(cleaned) >= limit:
            break
    return cleaned


def parse_iso_date(raw: str | None, fallback: str = "2024-06-15") -> str:
    if raw and len(raw) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", raw):
        return raw[:10]
    return fallback


def fetch_guardian() -> list[dict]:
    articles = []
    api_key = os.getenv("GUARDIAN_API_KEY", "test")
    print("1/5 Descargando noticias de The Guardian Open Platform (EN)...")
    for categoria, query, limit in GUARDIAN_QUERIES:
        params = urllib.parse.urlencode({
            "api-key": api_key,
            "q": query,
            "from-date": "2022-01-01",
            "to-date": "2024-12-31",
            "show-fields": "bodyText,trailText,byline,standfirst,wordcount",
            "show-tags": "keyword",
            "order-by": "relevance",
            "page-size": limit + 4,
        })
        url = f"https://content.guardianapis.com/search?{params}"
        try:
            data = fetch_json(url)
            added = 0
            for item in data.get("response", {}).get("results", []):
                fields = item.get("fields", {})
                body = clean_text(fields.get("bodyText", "")) or clean_html(fields.get("trailText", ""))
                if len(body) < 250:
                    continue
                tags = clean_tags([t.get("webTitle", "") for t in item.get("tags", [])] + [categoria.replace("_", " ")])
                doc = {
                    "titulo": item.get("webTitle", "").strip(),
                    "contenido_texto": body[:4500],
                    "idioma": "en",
                    "fecha": parse_iso_date(item.get("webPublicationDate")),
                    "fuente": "The Guardian",
                    "categoria": categoria,
                    "url": item.get("webUrl", ""),
                    "licencia": LICENSE_BY_SOURCE["The Guardian"],
                    "tipo_fuente": "noticia",
                    "seccion": item.get("sectionName", "Environment"),
                    "subseccion": item.get("pillarName", "News"),
                    "imagenes": [],
                }
                if fields.get("byline"):
                    doc["autor"] = fields["byline"].strip()
                standfirst = clean_html(fields.get("standfirst", ""))
                if standfirst:
                    doc["resumen_editorial"] = standfirst[:300]
                if str(fields.get("wordcount", "")).isdigit():
                    doc["conteo_palabras"] = int(fields["wordcount"])
                if tags:
                    doc["tags"] = tags
                articles.append(doc)
                added += 1
                if added >= limit:
                    break
        except Exception as exc:
            print(f"  Aviso The Guardian ('{query}'): {exc}")
        time.sleep(1.2)
    print(f"  -> The Guardian recuperados: {len(articles)}")
    return articles


def fetch_worldbank() -> list[dict]:
    articles = []
    print("2/5 Descargando informes del Banco Mundial (ES/EN)...")
    for categoria, query, lang_name, limit in WORLDBANK_QUERIES:
        lang_code = "es" if lang_name == "Spanish" else "en"
        params = urllib.parse.urlencode({
            "format": "json",
            "qterm": query,
            "lang_exact": lang_name,
            "strdate": "2018-01-01",
            "enddate": "2024-12-31",
            "rows": 25,
            "fl": "id,display_title,abstracts,docdt,docty,count,admreg,authr,repnb,url,majtheme,theme",
        })
        url = f"https://search.worldbank.org/api/v2/wds?{params}"
        try:
            data = fetch_json(url)
            docs_dict = data.get("documents", {})
            added = 0
            for doc_id, item in docs_dict.items():
                if doc_id == "facets" or not isinstance(item, dict):
                    continue
                abs_raw = item.get("abstracts")
                if isinstance(abs_raw, dict):
                    text = clean_html(abs_raw.get("cdata!", ""))
                elif isinstance(abs_raw, str):
                    text = clean_html(abs_raw)
                else:
                    text = ""
                if len(text) < 220:
                    continue
                title = clean_html(item.get("display_title", ""))
                if not title:
                    continue
                raw_themes = []
                for field_name in ("majtheme", "theme"):
                    val = item.get(field_name)
                    if isinstance(val, str):
                        raw_themes.extend(re.split(r"[,;]", val))
                    elif isinstance(val, list):
                        raw_themes.extend(val)
                tags = clean_tags(raw_themes + [categoria.replace("_", " "), "banco mundial"])
                doc = {
                    "titulo": title,
                    "contenido_texto": text[:4500],
                    "idioma": lang_code,
                    "fecha": parse_iso_date(item.get("docdt")),
                    "fuente": "Banco Mundial (Documents & Reports)",
                    "categoria": categoria,
                    "url": item.get("url", ""),
                    "licencia": LICENSE_BY_SOURCE["Banco Mundial (Documents & Reports)"],
                    "tipo_fuente": "informe_agencia",
                    "organizacion": "Banco Mundial",
                    "imagenes": [],
                }
                if isinstance(item.get("docty"), str) and item["docty"].strip():
                    doc["tipo_documento"] = item["docty"].strip()
                if isinstance(item.get("admreg"), str) and item["admreg"].strip():
                    doc["region"] = item["admreg"].strip()
                if isinstance(item.get("count"), str) and item["count"].strip():
                    doc["pais"] = item["count"].strip()
                if isinstance(item.get("repnb"), str) and item["repnb"].strip():
                    doc["numero_informe"] = item["repnb"].strip()
                if isinstance(item.get("authr"), str) and item["authr"].strip():
                    doc["autor"] = item["authr"].strip()
                if tags:
                    doc["tags"] = tags
                articles.append(doc)
                added += 1
                if added >= limit:
                    break
        except Exception as exc:
            print(f"  Aviso Banco Mundial ('{query}'): {exc}")
        time.sleep(0.5)
    print(f"  -> Banco Mundial recuperados: {len(articles)}")
    return articles


def reconstruct_abstract(inv_index: dict | None) -> str:
    if not isinstance(inv_index, dict):
        return ""
    positions = {}
    for word, idxs in inv_index.items():
        if isinstance(idxs, list):
            for idx in idxs:
                positions[idx] = word
    return " ".join(positions[i] for i in sorted(positions)).strip()


def fetch_openalex() -> list[dict]:
    articles = []
    print("3/5 Descargando artículos científicos abiertos de OpenAlex (ES/EN)...")
    for categoria, query, lang, limit in OPENALEX_QUERIES:
        params = urllib.parse.urlencode({
            "search": query,
            "filter": f"language:{lang},publication_year:2022-2024,open_access.is_oa:true,has_abstract:true",
            "per-page": limit + 8,
            "mailto": "academic-project@ucaldas.edu.co",
        })
        url = f"https://api.openalex.org/works?{params}"
        try:
            data = fetch_json(url)
            added = 0
            for work in data.get("results", []):
                title = clean_html(work.get("display_name") or work.get("title") or "")
                abstract = clean_text(reconstruct_abstract(work.get("abstract_inverted_index")))
                if not title or len(abstract) < 300:
                    continue
                primary = work.get("primary_location") or {}
                source = primary.get("source") or {}
                authorships = work.get("authorships") or []
                autores = [
                    a.get("author", {}).get("display_name", "")
                    for a in authorships[:3]
                    if a.get("author", {}).get("display_name")
                ]
                institucion = ""
                if authorships and authorships[0].get("institutions"):
                    institucion = authorships[0]["institutions"][0].get("display_name", "")
                concepts = [c.get("display_name", "") for c in (work.get("concepts") or [])[:5]]
                tags = clean_tags(concepts + [categoria.replace("_", " ")])
                lic = primary.get("license") or "Open Access"
                doc = {
                    "titulo": title,
                    "contenido_texto": abstract[:4500],
                    "idioma": lang,
                    "fecha": parse_iso_date(work.get("publication_date")),
                    "fuente": "OpenAlex (Acceso Abierto)",
                    "categoria": categoria,
                    "url": work.get("doi") or primary.get("landing_page_url") or work.get("id", ""),
                    "licencia": f"{str(lic).upper()} (Open Access)",
                    "tipo_fuente": "articulo_academico",
                    "anio_publicacion": int(work.get("publication_year") or 2024),
                    "citas": int(work.get("cited_by_count") or 0),
                    "imagenes": [],
                }
                if work.get("doi"):
                    doc["doi"] = work["doi"]
                if autores:
                    doc["autor"] = ", ".join(autores)
                if institucion:
                    doc["institucion"] = institucion
                if source.get("display_name"):
                    doc["revista"] = source["display_name"]
                if tags:
                    doc["tags"] = tags
                articles.append(doc)
                added += 1
                if added >= limit:
                    break
        except Exception as exc:
            print(f"  Aviso OpenAlex ('{query}' {lang}): {exc}")
        time.sleep(0.4)
    print(f"  -> OpenAlex recuperados: {len(articles)}")
    return articles


def fetch_wikipedia_batch(titles: list[str], lang: str, cat_map: dict[str, str]) -> list[dict]:
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "titles": "|".join(titles),
        "prop": "extracts|info|revisions",
        "explaintext": 1,
        "exintro": 1,
        "exlimit": len(titles),
        "inprop": "url",
        "rvprop": "ids|timestamp",
        "redirects": 1,
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    results = []
    try:
        data = fetch_json(url)
        query = data.get("query", {})
        redir_map = {r["to"]: r["from"] for r in query.get("redirects", [])}
        norm_map = {n["to"]: n["from"] for n in query.get("normalized", [])}

        for page_id, page in query.get("pages", {}).items():
            if int(page_id) < 0:
                continue
            extract = clean_text(page.get("extract", ""))
            if len(extract) < 250:
                continue
            title = page.get("title", "").strip()
            orig = norm_map.get(redir_map.get(title, title), redir_map.get(title, title))
            categoria = cat_map.get(orig, cat_map.get(title, "tecnologia_verde"))
            rev = (page.get("revisions") or [{}])[0]
            fuente = f"Wikipedia ({lang.upper()})"
            doc = {
                "titulo": title,
                "contenido_texto": extract[:4500],
                "idioma": lang,
                "fecha": parse_iso_date(rev.get("timestamp")),
                "fuente": fuente,
                "categoria": categoria,
                "url": page.get("fullurl", ""),
                "licencia": LICENSE_BY_SOURCE[fuente],
                "tipo_fuente": "enciclopedia",
                "wiki_page_id": int(page_id),
                "tags": clean_tags([categoria.replace("_", " "), "wikipedia", "enciclopedia"]),
                "imagenes": [],
            }
            if rev.get("revid"):
                doc["revision_id"] = int(rev["revid"])
            results.append(doc)
    except Exception as exc:
        print(f"  Aviso Wikipedia ({lang}): {exc}")
    return results


def fetch_wikipedia() -> list[dict]:
    articles = []
    print("4/5 Descargando artículos de Wikipedia (ES/EN)...")
    for lang, topics_dict in [("es", WIKI_ES), ("en", WIKI_EN)]:
        cat_map = {t: cat for cat, titles in topics_dict.items() for t in titles}
        all_titles = list(cat_map.keys())
        for i in range(0, len(all_titles), 20):
            batch = all_titles[i : i + 20]
            articles.extend(fetch_wikipedia_batch(batch, lang, cat_map))
            time.sleep(2.0)
    print(f"  -> Wikipedia recuperados: {len(articles)}")
    return articles


def fetch_wikimedia_images(query: str, categoria: str, limit: int) -> list[dict]:
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit + 10,
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    results = []
    try:
        data = fetch_json(url)
        for _, page in data.get("query", {}).get("pages", {}).items():
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            if info.get("mime", "") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            meta = info.get("extmetadata", {})
            desc = clean_html(meta.get("ImageDescription", {}).get("value", page.get("title", "")))[:250]
            lic = clean_html(meta.get("LicenseShortName", {}).get("value", "Wikimedia Commons"))
            artist = clean_html(meta.get("Artist", {}).get("value", "Wikimedia Commons contributor"))[:120]
            results.append({
                "url": info.get("url", ""),
                "categoria": categoria,
                "descripcion": desc or page.get("title", ""),
                "fuente": "Wikimedia Commons",
                "licencia": lic or "Wikimedia Commons",
                "atribucion": artist or "Wikimedia Commons",
            })
            if len(results) >= limit:
                break
    except Exception as exc:
        print(f"  Aviso Wikimedia ('{query}'): {exc}")
    return results


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_all = []
    raw_all.extend(fetch_guardian())
    raw_all.extend(fetch_worldbank())
    raw_all.extend(fetch_openalex())
    raw_all.extend(fetch_wikipedia())

    articulos, seen = [], set()
    for art in raw_all:
        key = (art["titulo"].casefold(), art["fuente"].casefold())
        if key in seen or not art["titulo"] or not art["contenido_texto"]:
            continue
        seen.add(key)
        articulos.append(art)

    print("5/5 Descargando imágenes de Wikimedia Commons (relación N:M)...")
    imagenes, seen_urls = [], set()
    img_counter = 1
    img_usage = Counter()
    for categoria, (query, limit) in IMAGE_QUERIES.items():
        docs_cat = [a for a in articulos if a["categoria"] == categoria]
        for idx, img in enumerate(fetch_wikimedia_images(query, categoria, limit)):
            if not img["url"] or img["url"] in seen_urls:
                continue
            seen_urls.add(img["url"])
            clave = f"img_{img_counter:03d}"
            img["clave"] = clave
            imagenes.append(img)
            if docs_cat:
                first_doc = docs_cat[idx % len(docs_cat)]
                if clave not in first_doc["imagenes"]:
                    first_doc["imagenes"].append(clave)
                    img_usage[clave] += 1
                if len(docs_cat) > 1 and idx % 3 == 0:
                    second_doc = docs_cat[(idx + 1) % len(docs_cat)]
                    if clave not in second_doc["imagenes"]:
                        second_doc["imagenes"].append(clave)
                        img_usage[clave] += 1
            img_counter += 1
        time.sleep(1.5)

    (DATA_DIR / "dataset.json").write_text(
        json.dumps({"articulos": articulos, "imagenes": imagenes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Índice legible de títulos/fechas para llenar C4 (relevantes y respuesta_esperada)
    lines = [
        f"[{a['idioma']} | {a['fecha']} | {a['categoria']} | {a['fuente']}] {a['titulo']}"
        for a in articulos
    ]
    (DATA_DIR / "titulos_dataset.txt").write_text("\n".join(lines), encoding="utf-8")

    base_fields = {"titulo", "contenido_texto", "idioma", "fecha", "fuente", "categoria", "url", "licencia", "imagenes"}
    extra_por_fuente: dict[str, set] = {}
    for a in articulos:
        extra_por_fuente.setdefault(a["fuente"], set()).update(set(a.keys()) - base_fields)

    licencias_usadas = {
        fuente: LICENSE_BY_SOURCE.get(fuente, "Licencia abierta / uso académico")
        for fuente in sorted({a["fuente"] for a in articulos})
    }
    licencias_usadas["Wikimedia Commons"] = "Creative Commons / Dominio Público con atribución"

    manifest = {
        "generado_en": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archivo_dataset": "data/dataset.json",
        "total_articulos": len(articulos),
        "por_idioma": dict(Counter(a["idioma"] for a in articulos)),
        "en_2024": sum(1 for a in articulos if a["idioma"] == "en" and a["fecha"].startswith("2024")),
        "por_fuente": dict(Counter(a["fuente"] for a in articulos)),
        "por_tipo_fuente": dict(Counter(a.get("tipo_fuente", "otro") for a in articulos)),
        "por_categoria": dict(Counter(a["categoria"] for a in articulos)),
        "metadatos_variables_por_fuente": {k: sorted(v) for k, v in extra_por_fuente.items()},
        "total_imagenes": len(imagenes),
        "imagenes_compartidas_nm": sum(1 for c in img_usage.values() if c > 1),
        "licencias": licencias_usadas,
    }
    (DATA_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nResumen final del dataset multifuente:")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()