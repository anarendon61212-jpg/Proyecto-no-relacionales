# Sistema RAG NoSQL con MongoDB - backend

Backend del Sistema RAG NoSQL (Persona B: Infraestructura y Backend): MongoDB Atlas, ingesta con chunking, búsqueda textual, vectorial e híbrida, búsqueda de imágenes con CLIP y respuestas RAG generadas con Google Gemini.

Los planes de cada integrante están en `docs/`: Persona A (análisis y modelado), Persona B (infraestructura y backend) y Persona C (dataset y chunking). El esquema tal como está en el código (colecciones, validadores, índices y decisiones de modelado) está en `docs/esquema-implementado.md`.

## Requisitos

- Python 3.10 o superior.
- Un cluster MongoDB Atlas y un usuario de base de datos con rol **Atlas admin** (o `dbAdmin` sobre la base) para poder reejecutar el inicializador.
- La IP desde la que se ejecutará el backend autorizada en Network Access de Atlas.
- Una API key de Google Gemini (gratuita en [Google AI Studio](https://aistudio.google.com/apikey)) para usar `/rag`.

## Preparación

Desde la raíz del repositorio, crea y activa un entorno virtual e instala las dependencias:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

La primera instalación tarda varios minutos porque `sentence-transformers` descarga PyTorch.

Copia `.env.example` a `.env` y completa:

- `MONGODB_URI`: la cadena de conexión de Atlas. Si tu contraseña tiene caracteres reservados en una URL, codifícala antes de usarla.
- `GEMINI_API_KEY`: la API key de Gemini. Sin ella la API funciona, pero `/rag` responde `502`.
- `GEMINI_MODEL`, `GEMINI_TEMPERATURE` (0 por defecto), `EMBEDDING_MODEL`, `IMAGE_MODEL` e `IMAGE_TEXT_MODEL`: opcionales; los valores del ejemplo sirven.

No subas `.env` al repositorio.

## Verificar e inicializar

```powershell
python backend/scripts/check_connection.py
python backend/scripts/init_db.py
python backend/scripts/verificar_indices.py
```

El inicializador crea o actualiza las colecciones `articulos`, `imagenes`, `chunks`, `consultas`, `evaluaciones` y `usuarios`, aplica los validadores, crea los índices convencionales (fecha/idioma, categoría, tags, chunks por documento y por estrategia, historial por usuario, email único) y el de texto (con `language_override: "idioma"`, así cada artículo se indexa en su idioma), y solicita dos índices vectoriales de Atlas: `chunks_vector_index` sobre `chunks.embedding` (384 dimensiones, similitud coseno, filtros `estrategia_chunking`, `idioma`, `fecha` y `categoria`) e `imagenes_vector_index` sobre `imagenes.embedding` (512 dimensiones, filtro `categoria`). Atlas Free permite hasta tres índices de este tipo. Si Atlas M0 no permite crearlos desde el driver, el script imprime la definición JSON para crearlos desde **Search & Vector Search** en Atlas.

`verificar_indices.py` comprueba que todo exista y que los índices vectoriales estén en estado **READY** (Atlas tarda un momento en construirlos), avisa si hay chunks de un modelo anterior y guarda la salida en `resultados/verificacion_<fecha>.json` como evidencia de ejecución.

> **Si ya tenías datos de la versión anterior:** el modelo de embeddings cambió y los chunks ahora requieren `fecha` y `num_tokens`. Ejecuta `init_db.py` y luego `ingest.py --desde-mongo` para regenerar todos los chunks.

## Cargar artículos y generar chunks

```powershell
python backend/scripts/ingest.py data/articulos_ejemplo.json
```

El script de ingesta valida cada artículo, lo guarda en `articulos` (y sus imágenes en `imagenes`), lo divide en chunks con las tres estrategias (`fixed-size`, `sentence-aware` y `semantic`) y guarda cada chunk con su embedding, su número de tokens y una copia de `idioma`, `fecha` y `categoria` del artículo en `chunks`. Después genera el embedding CLIP de las imágenes que aún no lo tienen. Se puede ejecutar varias veces: un artículo se identifica por `titulo` + `fuente`, una imagen por su `url`, y los chunks se reemplazan, no se duplican.

- `data/articulos_ejemplo.json` trae 4 artículos de prueba (3 en español y 1 en inglés) para probar la API de punta a punta.
- Acepta un `.json` con una lista de artículos, un `.json` con `{"articulos": [...], "imagenes": [...]}` o un `.jsonl` con un artículo por línea.
- `--estrategias sentence-aware fixed-size` elige las estrategias; `--limite 10` procesa solo los primeros artículos.
- `--sin-imagenes` omite los embeddings de imágenes; `--reprocesar-imagenes` los regenera todos.
- `--desde-mongo` vuelve a generar los chunks de los artículos que ya están en Atlas (por ejemplo, después de cambiar de modelo de embeddings).
- `--solo-metadatos` actualiza los artículos y copia `idioma`, `fecha` y `categoria` a sus chunks sin regenerar embeddings (por ejemplo, si se corrigió la fecha de un artículo).

### Formato del dataset

| Campo | Artículo | Imagen |
|---|---|---|
| Obligatorios | `titulo`, `contenido_texto`, `idioma` (`es` o `en`), `fecha` (`2024-05-01` o ISO 8601), `fuente` | `url`, `categoria` |
| Opcionales | `categoria`, `url`, `licencia`, `autor`, `tags` (lista de textos), `imagenes` y cualquier otro metadato de la fuente (`seccion`…), que se conserva tal cual | `clave`, `descripcion`, `fuente`, `licencia`, `atribucion` |

La `url` de una imagen puede ser `https://...` o una ruta **relativa a la raíz del repositorio** (por ejemplo `data/imagenes/panel.jpg`), nunca una ruta absoluta de un computador. Un artículo enlaza sus imágenes en `imagenes`, como objetos completos o como la `clave` de una imagen de la lista `imagenes`:

```json
{
  "articulos": [
    {
      "titulo": "Paneles solares en colegios",
      "contenido_texto": "...",
      "idioma": "es",
      "fecha": "2024-05-01",
      "fuente": "Nombre del medio",
      "categoria": "energía solar",
      "url": "https://medio.example/articulo",
      "licencia": "CC BY 4.0",
      "imagenes": ["panel-colegio"]
    }
  ],
  "imagenes": [
    {
      "clave": "panel-colegio",
      "url": "data/imagenes/panel-colegio.jpg",
      "categoria": "energía solar",
      "descripcion": "Paneles solares en el techo de un colegio",
      "fuente": "Wikimedia Commons",
      "licencia": "CC BY-SA 4.0",
      "atribucion": "Autor de la foto"
    }
  ]
}
```

Las imágenes de la lista se cargan aunque ningún artículo las referencie. Un artículo duplicado (mismo título y fuente) o con una clave de imagen inexistente se omite con un aviso.

### Estrategias de chunking

Parámetros del plan de la Persona C (`backend/app/chunking.py`, versión 3.0). Cada chunk guarda su estrategia y sus parámetros en `parametros_chunking`, y su tamaño en `num_tokens`.

| Estrategia | Cómo divide el texto |
|---|---|
| `fixed-size` | Ventanas del máximo de tokens del modelo con 24 tokens de solapamiento, sin mirar dónde terminan las oraciones. Es la **línea base** del experimento. |
| `sentence-aware` | Hasta 5 oraciones por chunk; la última oración se repite al inicio del siguiente (solapamiento de 1). |
| `semantic` | Calcula el embedding de cada oración y corta cuando la similitud coseno entre dos oraciones consecutivas es menor que 0.80; cada chunk tiene entre 2 y 8 oraciones. |

El modelo `paraphrase-multilingual-MiniLM-L12-v2` procesa como máximo 128 tokens y trunca el resto sin avisar, así que ningún chunk pasa de ese límite (menos los 2 tokens especiales): la ingesta mide cada chunk con el tokenizador real del modelo y cierra el chunk antes de excederlo, aunque no haya llegado a 5 u 8 oraciones. Los títulos y elementos de listas se separan por línea, y una oración demasiado larga se divide en ventanas. El umbral 0.80 es el valor inicial del enunciado; la comparación debe mostrar si conviene ajustarlo.

## Ejecutar la API

```powershell
uvicorn app.main:app --app-dir backend --reload
```

- `GET /health`: comprueba la conexión a MongoDB (`503` si no está disponible; la API arranca de todos modos).
- `POST /search`: busca artículos en modo `texto`, `vector` o `hibrido` (por defecto), con filtros de idioma (`es`/`en`), fechas, categoría y estrategia de chunking. En los modos vectoriales los filtros se aplican dentro de `$vectorSearch` (prefiltro).
- `POST /rag`: recupera los chunks más parecidos a la pregunta y genera con Gemini (temperatura 0) una respuesta que cita sus fuentes. Incluye las imágenes de los artículos usados y registra la consulta.
- `GET /consultas/{consulta_id}`: registro completo de una consulta a `/rag` (filtros, k, modelos, chunks recuperados con su puntaje y respuesta).
- `GET /usuarios/{usuario_id}/consultas?limit=20`: consultas de un usuario, de la más reciente a la más antigua.
- `POST /imagenes/buscar`: imágenes que coinciden con una descripción en texto (español o inglés), con filtro opcional por `categoria`.
- `POST /imagenes/similares`: imágenes visualmente parecidas a una ya guardada (por `imagen_id` o por su `clave` del catálogo) o a una URL `http(s)`.
- Cada imagen devuelta incluye los artículos que la referencian.
- `GET /docs`: documentación interactiva de FastAPI.

La primera búsqueda vectorial, pregunta RAG o búsqueda de imágenes tarda unos segundos más porque se descarga y carga el modelo correspondiente; las siguientes son rápidas.

Ejemplo de `POST /search`:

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

Ejemplo de `POST /rag`:

```json
{
  "question": "¿Qué medidas de sostenibilidad se anunciaron en 2024?",
  "idioma": "es",
  "estrategia_chunking": "sentence-aware",
  "limit": 5,
  "usuario_id": "estudiante-1"
}
```

Si no se indica `estrategia_chunking`, `/rag` usa `sentence-aware`, para no mezclar fragmentos repetidos de dos estrategias; conviene cambiarlo a la que gane la comparación. La respuesta incluye `consulta_id`, `respuesta` (con citas como `[1]`), `modelo`, `fuentes` (los chunks usados, con `chunk_id`, título, fuente, fecha, score y fragmento) e `imagenes` (las imágenes enlazadas a esos artículos).

Cada llamada queda registrada completa en la colección `consultas`, con los `chunk_id` y puntajes recuperados, para poder reconstruir qué contexto recibió el LLM. Si se envía `usuario_id`, además se agrega un resumen (`consulta_id`, pregunta y fecha) al historial embebido del usuario, que guarda solo las 20 más recientes; el historial completo se consulta en `GET /usuarios/{usuario_id}/consultas`.

Ejemplos de imágenes:

```json
{ "texto": "turbinas eólicas en el mar", "categoria": "energía eólica", "limit": 8 }
```

```json
{ "imagen_id": "665f1c2e8b3a4d0012345678", "limit": 8 }
```

## Comparar estrategias de chunking

```powershell
python backend/scripts/comparar_estrategias.py --limite 5 --con-respuesta
```

Ejecuta las consultas de `data/consultas_experimentales.json` contra los chunks de las tres estrategias con las mismas condiciones: mismo embedding de la consulta, mismos filtros, mismo k (`--limite`), mismo modelo y temperatura 0 para Gemini. `fixed-size` es la línea base. Los filtros (`idioma`, `fecha_desde`, `fecha_hasta`, `categoria`) se declaran como parámetros de cada consulta, no se deducen del texto. La plantilla trae las diez preguntas semilla del plan de la Persona C: hay que adaptarlas al dataset real **antes** de ejecutar y llenar `relevantes` con los títulos de los artículos que contienen la respuesta.

Para las consultas con `relevantes`, calcula por estrategia:

- **Hit@k**: 1 si algún chunk recuperado pertenece a un artículo relevante.
- **MRR**: promedio de 1/posición del primer chunk relevante (0 si no aparece).

Guarda en `resultados/`:

- `comparacion_<fecha>.json`: lo recuperado por consulta y estrategia (`chunk_id`, puntaje, posición), Hit@k, MRR y la respuesta de Gemini con `--con-respuesta`.
- `comparacion_<fecha>.csv`: una fila por chunk recuperado, con columnas vacías `relevancia`, `cobertura` y `precision` para calificar con la rúbrica.
- `metricas_<fecha>.csv`: Hit@k y MRR promedio por estrategia.
- `estadisticas_<fecha>.csv`: chunks por estrategia, chunks por artículo y longitud promedio en tokens y palabras.

Las consultas sin chunks que cumplan los filtros quedan marcadas como "sin evidencia".

## Demostración (evidencia de las consultas)

Con la API corriendo, en otra terminal:

```powershell
python backend/scripts/demostracion.py
```

Ejecuta contra la API los casos de `data/demostracion.json`, que cubren los casos de prueba obligatorios del enunciado: búsqueda semántica, filtros híbridos (inglés, tecnología, 2024), imágenes similares a una foto (imagen→imagen), imágenes a partir de una descripción (texto→imagen), RAG complejo con fuentes e imágenes, y el comparativo de chunking (la misma pregunta con cada estrategia). Guarda en `resultados/`:

- `demostracion_<fecha>.json`: petición, código HTTP, tiempo y respuesta completa de cada caso.
- `demostracion_<fecha>.md`: resumen legible (resultados, respuesta, fuentes con `chunk_id` y puntaje, imágenes), listo para el informe.

Antes de la demostración final hay que adaptar los casos al dataset real (textos, `categoria` y la `clave` de una foto de arquitectura). Un caso con `CAMBIAR` en sus valores se omite.

## Evaluación con RAGAS (nota extra)

```powershell
pip install -r backend/requirements-ragas.txt
python backend/scripts/evaluar_ragas.py --pares data/evaluacion_ragas_ejemplo.json --estrategias sentence-aware
```

Para cada par pregunta / respuesta esperada (`ground_truth`) ejecuta el mismo flujo que `/rag` y mide con RAGAS:

| Métrica | Qué mide |
|---|---|
| `faithfulness` | Si la respuesta es consistente con el contexto recuperado (no inventa). |
| `answer_relevancy` | Si la respuesta es pertinente a la pregunta. |
| `context_recall` | Si el contexto recuperado cubre la respuesta esperada. |

El juez es Gemini (la misma `GEMINI_API_KEY`, temperatura 0) y `answer_relevancy` usa los embeddings del proyecto, así que no hace falta una cuenta de OpenAI. Cada resultado se guarda en la colección `evaluaciones` con `consulta_id` hacia la consulta evaluada, y en `resultados/ragas_<fecha>.json` y `.csv` con el promedio por estrategia.

- `data/evaluacion_ragas_ejemplo.json`: 6 pares sobre los artículos de ejemplo, para probar el flujo.
- `data/evaluacion_ragas.json`: 20 pares sobre el corpus real (el enunciado pide al menos 20): las 10 consultas experimentales de la Persona C con su respuesta esperada (C01–C10) y 10 preguntas puntuales con la respuesta tomada del artículo indicado en `articulo_fuente` (R01–R10). Los pares sin `ground_truth` se omiten.
- `--estrategias` elige qué estrategias evaluar (por defecto las tres) y `--workers` cuántas llamadas simultáneas hace el juez. Con la cuota gratuita de Gemini conviene evaluar una estrategia por ejecución.
- Con la capa gratuita de Gemini el script espera `--pausa` segundos entre respuestas (4.5 por defecto) y, si Gemini responde 429 por límite por minuto, espera lo que indica y reintenta. Si se agota la cuota diaria se detiene: usa un modelo con más cuota, por ejemplo `$env:GEMINI_MODEL="gemini-3.5-flash-lite"` en PowerShell solo para esa ejecución.

## Resultados

El resumen de la ejecución sobre el dataset real (estado de la base, demostración, experimento de chunking y RAGAS, con sus limitaciones) está en [`docs/resultados.md`](docs/resultados.md). Los archivos completos de cada ejecución están en `resultados/`.

## Pruebas

```powershell
pip install -r backend/requirements-dev.txt
pytest backend/tests
```

Las pruebas usan una base de datos y modelos simulados; no necesitan Atlas, el modelo de embeddings ni la API key de Gemini. Cubren la API (incluidas las imágenes y el registro de consultas), las estrategias de chunking, la ingesta, la comparación de estrategias, la demostración, la evaluación con RAGAS, los validadores e índices, y que `docs/esquema-implementado.md` coincida con el código.

## Notas de alcance

Crear el cluster, el usuario y la regla de IP se hace en la cuenta Atlas del equipo. La búsqueda vectorial compara la consulta con los chunks usando el modelo configurado en `EMBEDDING_MODEL` (por defecto `paraphrase-multilingual-MiniLM-L12-v2`, multilingüe, 384 dimensiones); si se cambia el modelo, hay que regenerar los chunks con `python backend/scripts/ingest.py --desde-mongo`. Las imágenes usan CLIP (`clip-ViT-B-32`, 512 dimensiones) y las consultas de texto sobre imágenes usan su versión multilingüe alineada; los embeddings de texto y de imagen no son intercambiables y tienen índices separados.
