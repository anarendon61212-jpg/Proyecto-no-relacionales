# Resultados de la ejecución

Resumen de las ejecuciones sobre el dataset real (`data/dataset.json`) en MongoDB Atlas (Cluster0, M0, MongoDB 8.0). Los archivos completos, con cada petición y cada respuesta, están en `resultados/`.

## 1. Estado de la base de datos

Fuente: `resultados/verificacion_20261209-051636.json` (`backend/scripts/verificar_indices.py`). Resultado: **todo listo**.

| Colección | Documentos | Validador | Índices |
|---|---|---|---|
| articulos | 109 | strict/error | fecha_idioma_idx, categoria_idx, tags_idx, titulo_fuente_idx, articulos_text_idx |
| imagenes | 60 (todas con embedding CLIP) | strict/error | imagenes_url_unique_idx |
| chunks | 1557 | strict/error | chunks_documento_estrategia_idx, chunks_estrategia_doc_idx |
| consultas | registro de cada consulta RAG (crece con cada /rag) | strict/error | consultas_usuario_fecha_idx |
| evaluaciones | 0 al verificar; 20 después de RAGAS (sección 4) | strict/error | evaluaciones_lote_estrategia_idx, evaluaciones_consulta_idx |
| usuarios | historial embebido | strict/error | usuario_id_unique_idx, email_unique_idx |

| Índice vectorial | Estado | Dimensiones | Filtros |
|---|---|---|---|
| chunks_vector_index | READY | 384 (cosine) | estrategia_chunking, idioma, fecha, categoria |
| imagenes_vector_index | READY | 512 (cosine) | categoria |

Modelos: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (texto, 384 dims), `clip-ViT-B-32` (imágenes) y `clip-ViT-B-32-multilingual-v1` (texto→imagen). Generación con `gemini-3.8-flash`, temperatura 0.

## 2. Demostración (casos de prueba obligatorios)

Fuentes: `resultados/demostracion_20261209-051909.{json,md}` y `resultados/demostracion_20261206-022859.{json,md}` (`backend/scripts/demostracion.py`). Entre las dos ejecuciones, los 8 casos responden HTTP 200; los errores que aparecen en ellas son 503/429 de Gemini (saturación del modelo y cuota gratuita), no de la API.

| Caso | Tipo | Endpoint | Resultado | Ejecución |
|---|---|---|---|---|
| D1 | Búsqueda semántica | `/search` (vector) | HTTP 200 | 2026-12-09 |
| D2 | Filtros híbridos: inglés, tecnología, 2024 | `/search` (híbrido) | HTTP 200 | 2026-12-09 |
| D3 | Imagen → imágenes similares (`img_057`) | `/imagenes/similares` | HTTP 200 | 2026-12-09 |
| D4 | Texto → imágenes | `/imagenes/buscar` | HTTP 200 | 2026-12-09 |
| D5 | RAG con fuentes e imágenes | `/rag` | HTTP 200 | 2026-12-09 |
| D6 fixed-size | Comparativo de chunking | `/rag` | HTTP 200 | 2026-12-06 |
| D6 sentence-aware | Comparativo de chunking | `/rag` | HTTP 200 | 2026-12-06 |
| D6 semantic | Comparativo de chunking | `/rag` | HTTP 200 | 2026-12-09 |

## 3. Experimento de chunking

Fuentes: `resultados/metricas_20261209-051909.csv`, `estadisticas_…csv`, `comparacion_….{json,csv}` (`backend/scripts/comparar_estrategias.py`). 10 consultas fijas de la Persona C (`data/consultas_experimentales.json`) con artículos relevantes de referencia; k = 5 chunks por consulta, mismo modelo de embeddings para las tres estrategias.

| Estrategia | Chunks | Tokens promedio | Hit@5 | MRR |
|---|---|---|---|---|
| fixed-size (línea base) | 435 | 112.5 | **0.80** | **0.625** |
| sentence-aware | 527 | 100.9 | **0.80** | 0.608 |
| semantic | 595 | 69.4 | 0.60 | 0.500 |

- **fixed-size** y **sentence-aware** recuperan al menos un artículo relevante en el top 5 en 8 de 10 consultas; fixed-size lo ubica un poco más arriba (MRR 0.625 frente a 0.608).
- **semantic** genera chunks mucho más cortos (69 tokens en promedio): cada fragmento tiene menos contexto y coincide peor con preguntas amplias, por eso baja a Hit@5 0.60 y MRR 0.50.
- Con un modelo de 128 tokens de entrada, los chunks que aprovechan casi toda la ventana (fixed-size y sentence-aware) representan mejor cada artículo. sentence-aware tiene la ventaja de no cortar oraciones, lo que da fragmentos más legibles como contexto para el LLM con un costo mínimo en MRR.

## 4. Evaluación con RAGAS (nota extra)

Fuentes: `resultados/ragas_20261209-055334.{json,csv}` y colección `evaluaciones` (lote `ragas-20261209-055334`, 20 documentos con `consulta_id` hacia `consultas`).

- 20 pares (`data/evaluacion_ragas.json`): C01–C10 son las consultas de la Persona C con su respuesta esperada; R01–R10 son preguntas puntuales con la respuesta tomada del artículo indicado en `articulo_fuente`.
- Estrategia evaluada: **fixed-size** (la mejor del experimento), k = 5.
- Modelo generador y juez: **`gemini-3.5-flash-lite`**.

| Métrica | Promedio | Pares con valor |
|---|---|---|
| faithfulness | **0.899** | 20/20 |
| context_recall | **0.500** | 20/20 |
| answer_relevancy | no calculada | 0/20 |

- **faithfulness 0.90**: casi todo lo que afirman las respuestas está respaldado por los fragmentos recuperados; el modelo no inventa.
- **context_recall 0.50**: los 5 fragmentos recuperados cubren en promedio la mitad de la información de la respuesta de referencia. Es coherente con el Hit@5 de 0.80: la recuperación encuentra los artículos correctos, pero 5 fragmentos cortos no alcanzan a cubrir respuestas de referencia amplias (varias son resúmenes de varios artículos).

**Limitaciones de esta evaluación** (capa gratuita de Gemini):
- `gemini-3.8-flash` permite solo 20 solicitudes por día, y RAGAS necesita del orden de 100 por estrategia; por eso se usó `gemini-3.5-flash-lite` y se evaluó una sola estrategia.
- `gemini-3.5-flash-lite` ignora el parámetro de temperatura (usa valores de muestreo fijos), así que en esta evaluación no se pudo fijar en 0 como en la API.
- `answer_relevancy` no se pudo calcular: por cada respuesta pide al juez varias preguntas, y con el límite de 15 solicitudes por minuto cada cálculo superó el tiempo máximo (TimeoutError en los 20 casos). El script y los pares permiten repetirla con una cuota mayor.
