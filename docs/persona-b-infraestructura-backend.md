# Persona B — Infraestructura y Backend

## Objetivo

Dejar reproducible la preparación técnica de la Entrega 1 del Sistema RAG NoSQL: conexión a MongoDB Atlas, colecciones con validación, índices requeridos y una API documentada con búsqueda textual, vectorial e híbrida, búsqueda de imágenes y respuestas RAG con Google Gemini. Los planes de las Personas A y C están en `docs/persona-a-analisis-y-modelado.md` y `docs/persona-c-dataset-y-chunking.md`.

## Qué quedó implementado

- Configuración mediante `.env` para URI de MongoDB, base de datos, índices vectoriales, modelos de embeddings de texto e imagen y Gemini (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_TEMPERATURE`). El archivo `.env` está excluido de Git.
- Script de prueba de conexión mediante `ping` y script `verificar_indices.py` que comprueba colecciones, validadores, índices y el estado READY de los índices vectoriales, y guarda la salida como evidencia.
- Inicializador idempotente de las colecciones `articulos`, `imagenes`, `chunks`, `consultas`, `evaluaciones` y `usuarios`, con validadores `$jsonSchema` (strict/error). El esquema completo, con los validadores en JSON y las decisiones de modelado, está en `docs/esquema-implementado.md`, que una prueba mantiene igual al código.
- Chunks con `idioma`, `fecha` y `categoria` copiados del artículo (patrón extended reference); `idioma` y `fecha` son obligatorios. La ingesta los resincroniza cuando cambian en el artículo (`--solo-metadatos` lo hace sin regenerar embeddings).
- Índice vectorial `chunks_vector_index` (384 dimensiones, coseno) con filtros `estrategia_chunking`, `idioma`, `fecha` y `categoria`: los filtros de `/search`, `/rag` y del experimento se aplican dentro de `$vectorSearch` (prefiltro). Índice `imagenes_vector_index` (512 dimensiones, filtro `categoria`).
- Índices convencionales: fecha/idioma, categoría, tags (multikey), título/fuente, chunks por documento/estrategia/orden, chunks por estrategia/documento, consultas por usuario/fecha, `usuario_id` único, email único parcial y URL de imagen única. Índice de texto con `language_override: "idioma"` (cada artículo se indexa en su idioma) y `$language` en la consulta cuando se filtra por idioma.
- Modelo de texto multilingüe `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensiones, entrada máxima de 128 tokens). El chunking mide con el tokenizador real del modelo para que ningún chunk se trunque, y guarda `num_tokens`.
- API FastAPI con `GET /health`, `POST /search` (modos `texto`, `vector` e `hibrido` con RRF), `POST /rag` (Gemini con temperatura 0, citas `[n]`, fuentes con `chunk_id` e imágenes relacionadas), `GET /consultas/{consulta_id}`, `GET /usuarios/{usuario_id}/consultas`, búsqueda de imágenes por texto y por similitud, y documentación en `/docs`.
- Historial híbrido: cada llamada a `/rag` se registra completa en `consultas` (filtros, k, modelos, temperatura, chunks recuperados con `chunk_id` y puntaje, respuesta); el usuario guarda embebido solo un resumen de sus últimas 20 consultas con `consulta_id`.
- Ingesta `backend/scripts/ingest.py`: valida artículos (idioma `es`/`en`) e imágenes, conserva los metadatos propios de cada fuente (`autor`, `tags`, `seccion`…), genera por defecto las tres estrategias (`fixed-size` como línea base, `sentence-aware` y `semantic`) y los embeddings CLIP de las imágenes. Es idempotente.
- Experimento `backend/scripts/comparar_estrategias.py`: mismas consultas, filtros, k y modelo para las tres estrategias; calcula Hit@k y MRR por estrategia, registra `chunk_id` y puntaje de cada chunk recuperado y genera la respuesta con temperatura 0.
- Demostración `backend/scripts/demostracion.py`: ejecuta contra la API los casos de `data/demostracion.json` (los casos de prueba obligatorios del enunciado: semántica, filtros híbridos, imagen→imagen, texto→imagen, RAG y comparativo de chunking) y guarda la evidencia en JSON y en un resumen Markdown para el informe.
- Evaluación con RAGAS (nota extra) `backend/scripts/evaluar_ragas.py`: faithfulness, answer relevancy y context recall por estrategia, con Gemini como juez; resultados en la colección `evaluaciones` y en `resultados/`. Dependencias aparte en `backend/requirements-ragas.txt`.
- Pruebas automatizadas con pytest (`backend/tests`), con base de datos y modelos simulados.

## Cómo ponerlo en marcha

1. En MongoDB Atlas, crea un cluster M0, crea un usuario de base de datos y autoriza la IP del equipo en Network Access. Para ejecutar el inicializador más de una vez, el usuario necesita el rol **Atlas admin** (o `dbAdmin` sobre la base): actualizar validadores de colecciones existentes usa `collMod`, que el rol de solo lectura/escritura no permite. Si falta el permiso, el script lo avisa y continúa.
2. En la raíz del proyecto, instala dependencias en un entorno virtual:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```

3. Copia `.env.example` como `.env` y coloca allí la URI copiada desde Atlas y la API key de Gemini (gratuita en Google AI Studio). No compartas ni subas ese archivo. Si la contraseña contiene símbolos reservados, codifícalos para URL.
4. Ejecuta y confirma la conexión:

   ```powershell
   python backend/scripts/check_connection.py
   ```

5. Inicializa las colecciones e índices:

   ```powershell
   python backend/scripts/init_db.py
   python backend/scripts/verificar_indices.py
   ```

   Si `verificar_indices.py` dice que un índice vectorial no está READY, espera un minuto y vuelve a ejecutarlo. Guarda su salida y una captura de Atlas como evidencia.

   Luego carga artículos y genera sus chunks (la primera vez descarga el modelo de embeddings):

   ```powershell
   python backend/scripts/ingest.py data/articulos_ejemplo.json
   ```

6. Arranca la API y abre `/docs`:

   ```powershell
   uvicorn app.main:app --app-dir backend --reload
   ```

## Esquema e índices

El detalle (validadores en JSON, índices con su patrón de acceso, ejemplos de documentos y justificación de cada decisión) está en `docs/esquema-implementado.md`. Resumen:

| Colección | Uso | Reglas e índices principales |
|---|---|---|
| `articulos` | Artículos y metadatos variables por fuente | Obligatorios `titulo`, `contenido_texto`, `idioma` (`es`/`en`), `fecha`, `fuente`; índices fecha/idioma, categoría, tags, texto bilingüe |
| `imagenes` | Imágenes y embedding CLIP | `url` y `categoria` obligatorios; URL única; índice vectorial de 512 dimensiones |
| `chunks` | Fragmentos con embedding y metadatos copiados | `idioma`, `fecha`, `num_tokens` obligatorios; 384 dimensiones; índice vectorial con filtros estrategia/idioma/fecha/categoría |
| `consultas` | Registro completo de cada llamada a `/rag` | `chunk_id`, `doc_id`, `score` por chunk recuperado; índice usuario/fecha |
| `usuarios` | Usuario y resumen de consultas recientes | `usuario_id` único; email único si existe; historial con `consulta_id` |

Si el equipo cambia el modelo de embeddings, debe cambiar `EMBEDDING_MODEL` en `.env` y, si cambia la dimensión, `VECTOR_DIMENSIONS` en `backend/app/config.py`; luego ejecutar `init_db.py` y regenerar los chunks con `ingest.py --desde-mongo`.

## Probar la API

Con el servidor corriendo, `GET http://127.0.0.1:8000/health` debe responder estado `ok` cuando MongoDB está accesible y `503` cuando no lo está. `POST http://127.0.0.1:8000/search` recibe un JSON como:

```json
{
  "query": "sostenibilidad ambiental",
  "modo": "hibrido",
  "idioma": "es",
  "categoria": "energía solar",
  "fecha_desde": "2024-01-01T00:00:00Z",
  "fecha_hasta": "2024-12-31T23:59:59Z",
  "limit": 10
}
```

El modo `texto` requiere artículos cargados y el índice de texto; los modos `vector` e `hibrido` requieren además chunks con embeddings y el índice vectorial en estado READY. Si falta el índice vectorial, la API responde `503` indicando qué revisar.

`POST http://127.0.0.1:8000/rag` recibe:

```json
{
  "question": "¿Qué medidas de sostenibilidad se anunciaron en 2024?",
  "idioma": "es",
  "estrategia_chunking": "sentence-aware",
  "limit": 5,
  "usuario_id": "estudiante-1"
}
```

La respuesta trae `consulta_id`; con él, `GET /consultas/{consulta_id}` devuelve el registro completo (qué chunks recibió Gemini y con qué puntaje).

Códigos de error: `503` si MongoDB, el índice vectorial o el modelo de embeddings no están disponibles; `502` si falta `GEMINI_API_KEY` o Gemini devuelve un error (por ejemplo, cuota agotada).

Para correr las pruebas: `pip install -r backend/requirements-dev.txt` y luego `pytest backend/tests`.

## Pendientes externos y siguiente fase

- Ejecutar en Atlas `init_db.py`, la ingesta y `verificar_indices.py`, y guardar la salida y una captura de los índices en estado READY (evidencia que pidió la revisión). Quien tenga datos de la versión anterior debe regenerar los chunks (`ingest.py --desde-mongo`), porque cambió el modelo de embeddings.
- Cargar el dataset real de C con `ingest.py` y ejecutar `comparar_estrategias.py` cuando C haya completado `relevantes` en las consultas.
- El nombre del modelo de Gemini (`GEMINI_MODEL`) puede cambiar con el tiempo; si Google lo retira, basta con actualizarlo en `.env`.

## Coordinación con A y C

Acuerdos que B deja implementados y que A y C deben confirmar o pedir cambiar antes de la ingesta final:

| Tema | Qué dejó B | Qué falta confirmar |
|---|---|---|
| Contrato de datos (A2) | Esquema del código en `docs/esquema-implementado.md` (validadores generados desde `init_db.py`). | A usa esos nombres en su documento: `articulos` (no `documentos`), sin `articulo_id`/`documento_id` en imágenes, sin `num_chunks`, índice tipo `vectorSearch` (no `knnVector`), colección `consultas`. |
| Dataset (C1) | `ingest.py` lee `data/<archivo>.json` con `articulos` e `imagenes`; idioma `es`/`en`; metadatos propios de cada fuente se conservan. | C entrega el dataset con fuentes reutilizables en español e inglés (Wikipedia, API abierta de The Guardian, agencias públicas) y decide si las imágenes van como archivos o URLs. |
| Chunking (C2, C3) | `backend/app/chunking.py` (versión 3.0): `fixed-size` (línea base), `sentence-aware` y `semantic`, con tope de tokens del modelo. | C revisa casos reales y ajusta parámetros en ese módulo; la versión queda registrada en cada chunk. |
| Modelos | Texto: `paraphrase-multilingual-MiniLM-L12-v2` (384, 128 tokens). Imágenes: `clip-ViT-B-32` (512) y `clip-ViT-B-32-multilingual-v1` para texto → imagen. Gemini con temperatura 0. | Todo el equipo usa estos modelos; A los actualiza en su documento. |
| Experimento (C4, C5) | `comparar_estrategias.py` con Hit@k y MRR por estrategia, mismo k y temperatura 0; filtros como parámetros de cada consulta (incluida `categoria`). | C completa `relevantes` (y la respuesta esperada) para cada consulta y reemplaza la consulta de imagen → imagen por una textual. |
| Demostración (entregable 7) | `demostracion.py` y los casos en `data/demostracion.json`. | A elige las 5 consultas finales; C indica la `clave` de una foto de arquitectura y las categorías reales. |
| RAGAS (nota extra) | `evaluar_ragas.py`, colección `evaluaciones` y `data/evaluacion_ragas.json` con 20 pares listos (10 consultas de C + 10 preguntas puntuales sobre artículos del corpus). | Ejecutar `evaluar_ragas.py` sobre el corpus real y reportar las métricas. |
| Índices (A3) | Ver tabla de índices en `docs/esquema-implementado.md`. | Confirmar con `verificar_indices.py` que los índices vectoriales estén en estado READY. |
