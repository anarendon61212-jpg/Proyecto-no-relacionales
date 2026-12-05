# Esquema implementado (referencia única para el documento de A)

Este documento describe el esquema **tal como está en el código**. La revisión de la primera entrega pidió un único nombre por colección y campo y un único validador, el del código: los validadores y las definiciones de índices de la sección 4 se generan desde `backend/scripts/init_db.py`, y una prueba automática (`backend/tests/test_init_db.py`) falla si este documento y el código dejan de coincidir. Si algo cambia, se cambia primero en `init_db.py` y luego aquí.

## 1. Colecciones y nombres

| Colección | Contenido | Referencia |
|---|---|---|
| `articulos` | Un documento por artículo: texto completo y metadatos de la fuente. | `imagenes_relacionadas`: arreglo de `_id` de `imagenes`. |
| `imagenes` | Una imagen por documento (URL o ruta del repositorio), metadatos y embedding CLIP. | No guarda referencia al artículo (ver 3.4). |
| `chunks` | Un fragmento de artículo por documento, con su embedding y metadatos copiados del artículo. | `doc_id`: `_id` del artículo. |
| `consultas` | Registro completo de cada llamada a `/rag`: filtros, k, modelos, temperatura, chunks recuperados con puntaje y respuesta. | `usuario_id` (opcional); `recuperados[].chunk_id` y `recuperados[].doc_id`. |
| `evaluaciones` | Puntajes de RAGAS (faithfulness, answer relevancy, context recall) por pregunta y estrategia. | `consulta_id`: `_id` de `consultas` (la respuesta evaluada). |
| `usuarios` | Usuario y resumen de sus últimas 20 consultas. | `historial[].consulta_id`: `_id` de `consultas`. |

Nombres que ya no se usan y deben salir del documento de A: `documentos` (es `articulos`), `documento_id` y `articulo_id` en imágenes (no existen), `knnVector` (el índice es de tipo `vectorSearch` con campos `type: "vector"`), `num_chunks` en artículos (cada estrategia genera una cantidad distinta; se cuenta con el índice `{estrategia_chunking, doc_id}`).

## 2. Ejemplos de documentos

Los vectores se muestran recortados a tres valores para que el ejemplo sea legible; en la base son arreglos de exactamente 384 (texto) o 512 (imagen) números `double`, y el validador rechaza cualquier otro largo o tipo.

`chunks`:

```json
{
  "_id": {"$oid": "66a0c1f2e4b0a1b2c3d4e5f6"},
  "doc_id": {"$oid": "66a0c1f2e4b0a1b2c3d4e000"},
  "chunk_index": 3,
  "estrategia_chunking": "sentence-aware",
  "parametros_chunking": {"version": "3.0", "max_oraciones": 5, "solapamiento_oraciones": 1, "max_tokens": 128},
  "chunk_texto": "Los techos de colegios y bibliotecas recogen el agua…",
  "num_tokens": 87,
  "embedding": [0.0123, -0.0456, 0.0789],
  "idioma": "es",
  "fecha": {"$date": "2024-03-12T00:00:00Z"},
  "categoria": "medio ambiente",
  "modelo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "fecha_ingesta": {"$date": "2026-12-04T15:00:00Z"}
}
```

`consultas`:

```json
{
  "_id": {"$oid": "66a0d0000000000000000001"},
  "usuario_id": "estudiante-1",
  "pregunta": "¿Cómo se reutiliza el agua lluvia en las ciudades?",
  "fecha": {"$date": "2026-12-04T15:10:00Z"},
  "filtros": {"idioma": "es", "fecha_desde": {"$date": "2024-01-01T00:00:00Z"}},
  "estrategia_chunking": "sentence-aware",
  "k": 5,
  "modelo_embeddings": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "modelo_llm": "gemini-3.8-flash",
  "temperatura": 0.0,
  "recuperados": [
    {"rank": 1, "chunk_id": {"$oid": "66a0c1f2e4b0a1b2c3d4e5f6"}, "doc_id": {"$oid": "66a0c1f2e4b0a1b2c3d4e000"}, "chunk_index": 3, "score": 0.8731}
  ],
  "respuesta": "Las ciudades instalan sistemas de captación en edificios públicos [1]…"
}
```

`usuarios`:

```json
{
  "usuario_id": "estudiante-1",
  "nombre": "Estudiante Uno",
  "email": "estudiante1@example.edu",
  "historial": [
    {"consulta_id": {"$oid": "66a0d0000000000000000001"}, "consulta": "¿Cómo se reutiliza el agua lluvia en las ciudades?", "fecha": {"$date": "2026-12-04T15:10:00Z"}}
  ]
}
```

`evaluaciones` (el enunciado llama `id_consulta` a la referencia; en el código es `consulta_id`, igual que en `usuarios.historial`):

```json
{
  "lote": "ragas-20261205-180000",
  "par_id": "R01",
  "consulta_id": {"$oid": "66a0d0000000000000000001"},
  "pregunta": "¿Qué factores han reducido el costo de la energía solar fotovoltaica?",
  "ground_truth": "La caída del precio de los módulos y la producción a gran escala.",
  "estrategia_chunking": "sentence-aware",
  "num_contextos": 5,
  "faithfulness": 0.91,
  "answer_relevancy": 0.87,
  "context_recall": 0.78,
  "modelo_eval": "ragas-0.4.4",
  "modelo_juez": "gemini-3.8-flash",
  "modelo_embeddings": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "fecha": {"$date": "2026-12-05T18:00:00Z"}
}
```

`articulos` (los campos `autor`, `tags`, `seccion`… dependen de cada fuente y se conservan tal cual llegan):

```json
{
  "titulo": "Ciudades que reutilizan el agua lluvia",
  "contenido_texto": "Varias ciudades medianas de la región…",
  "idioma": "es",
  "fecha": {"$date": "2024-03-12T00:00:00Z"},
  "fuente": "Datos de ejemplo",
  "categoria": "medio ambiente",
  "autor": "Redacción de ejemplo",
  "tags": ["agua", "ciudades", "infraestructura verde"],
  "imagenes_relacionadas": [{"$oid": "66a0b0000000000000000010"}]
}
```

## 3. Decisiones de embebido y referencia

### 3.1 Metadatos copiados en cada chunk (extended reference)

`idioma`, `fecha` y `categoria` se copian del artículo a cada chunk. Así el filtro va **dentro** de `$vectorSearch` (prefiltro): Atlas solo compara la consulta con los chunks que cumplen los filtros y siempre devuelve `k` resultados válidos, sin `$lookup` previo. El `$lookup` a `articulos` que sigue solo agrega título, fuente y URL para mostrar. En Atlas Vector Search un campo solo se puede usar en el `filter` si está declarado como `type: "filter"` en el índice, por eso `chunks_vector_index` declara `estrategia_chunking`, `idioma`, `fecha` y `categoria`.

Es duplicación controlada: si cambian esos metadatos del artículo, la ingesta los vuelve a copiar en todos sus chunks (`sync_chunk_metadata`, con `update_many` sobre `doc_id`); `ingest.py --solo-metadatos` lo hace sin regenerar embeddings. `idioma` y `fecha` son obligatorios en el validador de `chunks`: un chunk sin ellos quedaría fuera de toda búsqueda filtrada.

### 3.2 Chunks en su propia colección

No es por tamaño (unos 10 chunks por artículo y estrategia caben de sobra en un documento de 16 MB), sino porque `$vectorSearch` ordena documentos: para devolver los fragmentos individuales más parecidos, cada fragmento tiene que ser un documento con su propio vector. Además, cada estrategia regenera sus chunks de forma independiente (`delete_many` + `insert_many` por `doc_id` y estrategia) sin tocar el artículo.

### 3.3 Historial: modelo híbrido

La escritura de consultas es frecuente y la lectura del historial es poco frecuente, y el experimento y RF-12 necesitan el registro completo. Por eso:

- Cada llamada a `/rag` se guarda completa en `consultas` (insert, sin crecer ningún documento), con los `chunk_id` y puntajes recuperados, de modo que se puede reconstruir qué contexto recibió el LLM. No se pierde nada con el tiempo.
- `usuarios.historial` guarda solo un resumen de las últimas 20 (`$push` con `$slice`) con `consulta_id` hacia el registro completo, para mostrar "consultas recientes" en una sola lectura.
- El historial completo de un usuario se lee de `consultas` con el índice `{usuario_id: 1, fecha: -1}` (`GET /usuarios/{usuario_id}/consultas`).

### 3.4 Evaluaciones en su propia colección

Cada evaluación de RAGAS es un documento aparte que referencia la consulta evaluada (`consulta_id`), en lugar de embeberse en `consultas`: una misma consulta puede evaluarse varias veces (otro juez, otra versión de RAGAS) y las evaluaciones se leen agrupadas por ejecución (`lote`) y estrategia para comparar promedios, no junto con cada consulta. Las métricas que RAGAS no pudo calcular se guardan como `null`, no como 0, para no bajar el promedio con un fallo técnico.

### 3.5 Artículo ↔ imagen: N:M en un solo lado

Una misma foto (por ejemplo, de Wikimedia Commons) puede ilustrar varios artículos, así que la relación es N:M. Se guarda en un solo lado, `articulos.imagenes_relacionadas`, y la imagen **no** tiene `articulo_id`: no hay dos colecciones que sincronizar. Para saber qué artículos usan una imagen, `$lookup` sobre `imagenes_relacionadas` (que es multikey).

### 3.6 Metadatos heterogéneos

Solo `titulo`, `contenido_texto`, `idioma`, `fecha` y `fuente` son obligatorios en `articulos`. Los demás campos de cada fuente (`autor`, `tags`, `seccion`, …) se conservan sin uniformarlos; el validador tipa los conocidos (`tags` es un arreglo de textos) y no prohíbe los nuevos.

## 4. Validadores e índices (generados desde `init_db.py`)

Todos los validadores usan `validationLevel: "strict"` y `validationAction: "error"`.

### `articulos`

```json
{
  "$jsonSchema": {
    "bsonType": "object",
    "required": [
      "titulo",
      "contenido_texto",
      "idioma",
      "fecha",
      "fuente"
    ],
    "properties": {
      "titulo": {
        "bsonType": "string",
        "minLength": 1
      },
      "contenido_texto": {
        "bsonType": "string",
        "minLength": 1
      },
      "idioma": {
        "enum": [
          "es",
          "en"
        ]
      },
      "fecha": {
        "bsonType": "date"
      },
      "fuente": {
        "bsonType": "string",
        "minLength": 1
      },
      "categoria": {
        "bsonType": "string",
        "minLength": 1
      },
      "url": {
        "bsonType": "string"
      },
      "licencia": {
        "bsonType": "string"
      },
      "autor": {
        "bsonType": "string"
      },
      "tags": {
        "bsonType": "array",
        "items": {
          "bsonType": "string",
          "minLength": 1
        }
      },
      "imagenes_relacionadas": {
        "bsonType": "array",
        "items": {
          "bsonType": "objectId"
        }
      }
    }
  }
}
```

### `imagenes`

```json
{
  "$jsonSchema": {
    "bsonType": "object",
    "required": [
      "url",
      "categoria"
    ],
    "properties": {
      "url": {
        "bsonType": "string",
        "minLength": 1
      },
      "categoria": {
        "bsonType": "string",
        "minLength": 1
      },
      "clave": {
        "bsonType": "string"
      },
      "descripcion": {
        "bsonType": "string"
      },
      "fuente": {
        "bsonType": "string"
      },
      "licencia": {
        "bsonType": "string"
      },
      "atribucion": {
        "bsonType": "string"
      },
      "embedding": {
        "bsonType": "array",
        "minItems": 512,
        "maxItems": 512,
        "items": {
          "bsonType": "double"
        }
      },
      "modelo_embedding": {
        "bsonType": "string"
      }
    }
  }
}
```

### `chunks`

```json
{
  "$jsonSchema": {
    "bsonType": "object",
    "required": [
      "doc_id",
      "chunk_index",
      "estrategia_chunking",
      "chunk_texto",
      "num_tokens",
      "embedding",
      "idioma",
      "fecha",
      "modelo",
      "fecha_ingesta"
    ],
    "properties": {
      "doc_id": {
        "bsonType": "objectId"
      },
      "chunk_index": {
        "bsonType": "int",
        "minimum": 0
      },
      "estrategia_chunking": {
        "enum": [
          "fixed-size",
          "sentence-aware",
          "semantic"
        ]
      },
      "parametros_chunking": {
        "bsonType": "object"
      },
      "chunk_texto": {
        "bsonType": "string",
        "minLength": 1
      },
      "num_tokens": {
        "bsonType": "int",
        "minimum": 1
      },
      "embedding": {
        "bsonType": "array",
        "minItems": 384,
        "maxItems": 384,
        "items": {
          "bsonType": "double"
        }
      },
      "idioma": {
        "enum": [
          "es",
          "en"
        ]
      },
      "fecha": {
        "bsonType": "date"
      },
      "categoria": {
        "bsonType": "string",
        "minLength": 1
      },
      "modelo": {
        "bsonType": "string"
      },
      "fecha_ingesta": {
        "bsonType": "date"
      }
    }
  }
}
```

### `consultas`

```json
{
  "$jsonSchema": {
    "bsonType": "object",
    "required": [
      "pregunta",
      "fecha",
      "filtros",
      "estrategia_chunking",
      "k",
      "modelo_embeddings",
      "temperatura",
      "recuperados",
      "respuesta"
    ],
    "properties": {
      "usuario_id": {
        "bsonType": "string",
        "minLength": 1
      },
      "pregunta": {
        "bsonType": "string",
        "minLength": 1
      },
      "fecha": {
        "bsonType": "date"
      },
      "filtros": {
        "bsonType": "object",
        "properties": {
          "idioma": {
            "enum": [
              "es",
              "en"
            ]
          },
          "fecha_desde": {
            "bsonType": "date"
          },
          "fecha_hasta": {
            "bsonType": "date"
          },
          "categoria": {
            "bsonType": "string"
          }
        }
      },
      "estrategia_chunking": {
        "enum": [
          "fixed-size",
          "sentence-aware",
          "semantic"
        ]
      },
      "k": {
        "bsonType": "int",
        "minimum": 1
      },
      "modelo_embeddings": {
        "bsonType": "string"
      },
      "modelo_llm": {
        "bsonType": [
          "string",
          "null"
        ]
      },
      "temperatura": {
        "bsonType": "double",
        "minimum": 0
      },
      "recuperados": {
        "bsonType": "array",
        "items": {
          "bsonType": "object",
          "required": [
            "rank",
            "chunk_id",
            "doc_id",
            "chunk_index",
            "score"
          ],
          "properties": {
            "rank": {
              "bsonType": "int",
              "minimum": 1
            },
            "chunk_id": {
              "bsonType": "objectId"
            },
            "doc_id": {
              "bsonType": "objectId"
            },
            "chunk_index": {
              "bsonType": "int",
              "minimum": 0
            },
            "score": {
              "bsonType": "double"
            }
          }
        }
      },
      "respuesta": {
        "bsonType": "string"
      }
    }
  }
}
```

### `evaluaciones`

```json
{
  "$jsonSchema": {
    "bsonType": "object",
    "required": [
      "lote",
      "par_id",
      "pregunta",
      "ground_truth",
      "estrategia_chunking",
      "faithfulness",
      "answer_relevancy",
      "context_recall",
      "modelo_eval",
      "modelo_juez",
      "fecha"
    ],
    "properties": {
      "lote": {
        "bsonType": "string",
        "minLength": 1
      },
      "par_id": {
        "bsonType": "string",
        "minLength": 1
      },
      "consulta_id": {
        "bsonType": "objectId"
      },
      "pregunta": {
        "bsonType": "string",
        "minLength": 1
      },
      "ground_truth": {
        "bsonType": "string",
        "minLength": 1
      },
      "estrategia_chunking": {
        "enum": [
          "fixed-size",
          "sentence-aware",
          "semantic"
        ]
      },
      "num_contextos": {
        "bsonType": "int",
        "minimum": 0
      },
      "faithfulness": {
        "bsonType": [
          "double",
          "null"
        ],
        "minimum": 0,
        "maximum": 1
      },
      "answer_relevancy": {
        "bsonType": [
          "double",
          "null"
        ],
        "minimum": 0,
        "maximum": 1
      },
      "context_recall": {
        "bsonType": [
          "double",
          "null"
        ],
        "minimum": 0,
        "maximum": 1
      },
      "modelo_eval": {
        "bsonType": "string"
      },
      "modelo_juez": {
        "bsonType": "string"
      },
      "modelo_embeddings": {
        "bsonType": "string"
      },
      "fecha": {
        "bsonType": "date"
      }
    }
  }
}
```

### `usuarios`

```json
{
  "$jsonSchema": {
    "bsonType": "object",
    "required": [
      "usuario_id"
    ],
    "properties": {
      "usuario_id": {
        "bsonType": "string",
        "minLength": 1
      },
      "nombre": {
        "bsonType": "string"
      },
      "email": {
        "bsonType": "string",
        "pattern": "^[^@\\s]+@[^@\\s]+$"
      },
      "historial": {
        "bsonType": "array",
        "items": {
          "bsonType": "object",
          "required": [
            "consulta_id",
            "consulta",
            "fecha"
          ],
          "properties": {
            "consulta_id": {
              "bsonType": "objectId"
            },
            "consulta": {
              "bsonType": "string"
            },
            "fecha": {
              "bsonType": "date"
            }
          }
        }
      }
    }
  }
}
```

### Índices vectoriales

`chunks_vector_index` (colección `chunks`, tipo `vectorSearch`):

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 384,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "estrategia_chunking"
    },
    {
      "type": "filter",
      "path": "idioma"
    },
    {
      "type": "filter",
      "path": "fecha"
    },
    {
      "type": "filter",
      "path": "categoria"
    }
  ]
}
```

`imagenes_vector_index` (colección `imagenes`, tipo `vectorSearch`):

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 512,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "categoria"
    }
  ]
}
```

### Índices convencionales

| Colección | Índice | Patrón de acceso |
|---|---|---|
| `articulos` | `fecha_idioma_idx` `{fecha: 1, idioma: 1}` | Listar o filtrar artículos por fecha e idioma. |
| `articulos` | `categoria_idx` `{categoria: 1}` | Filtrar por categoría. |
| `articulos` | `tags_idx` `{tags: 1}` (multikey) | Buscar artículos por etiqueta. |
| `articulos` | `titulo_fuente_idx` `{titulo: 1, fuente: 1}` | Upsert idempotente de la ingesta. |
| `articulos` | `articulos_text_idx` (texto en `titulo` y `contenido_texto`, `default_language: "spanish"`, `language_override: "idioma"`) | Búsqueda textual y modo híbrido; cada artículo se indexa con las reglas de su idioma (`es`/`en`). |
| `chunks` | `chunks_documento_estrategia_idx` `{doc_id: 1, estrategia_chunking: 1, chunk_index: 1}` | Reemplazar los chunks de un artículo por estrategia y leerlos en orden. |
| `chunks` | `chunks_estrategia_doc_idx` `{estrategia_chunking: 1, doc_id: 1}` | Contar chunks por estrategia y por artículo (estadísticas del experimento). |
| `consultas` | `consultas_usuario_fecha_idx` `{usuario_id: 1, fecha: -1}` | Historial completo de un usuario. |
| `evaluaciones` | `evaluaciones_lote_estrategia_idx` `{lote: 1, estrategia_chunking: 1}` | Promedios de una ejecución de RAGAS por estrategia. |
| `evaluaciones` | `evaluaciones_consulta_idx` `{consulta_id: 1}` | Ver la evaluación de una consulta concreta. |
| `usuarios` | `usuario_id_unique_idx` (único) | Buscar al usuario al registrar su historial. |
| `usuarios` | `email_unique_idx` (único, parcial: solo si `email` existe) | Evitar dos cuentas con el mismo correo. |
| `imagenes` | `imagenes_url_unique_idx` (único) | Upsert idempotente de imágenes. |

## 5. Modelos

| Uso | Modelo | Dimensiones | Nota |
|---|---|---|---|
| Texto (chunks y consultas) | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Multilingüe (corpus español/inglés). Entrada máxima: 128 tokens; ningún chunk la supera porque el chunking mide con el tokenizador real del modelo y guarda `num_tokens`. |
| Imágenes | `clip-ViT-B-32` | 512 | |
| Texto → imagen | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | 512 | Vectores compatibles con los de `clip-ViT-B-32`. |
| Respuesta RAG | Google Gemini (`GEMINI_MODEL`) | — | Temperatura 0 por defecto (`GEMINI_TEMPERATURE`). |
| Juez de RAGAS | Google Gemini (por defecto el mismo `GEMINI_MODEL`, temperatura 0) | — | Answer relevancy usa los embeddings de texto del proyecto. |

## 6. Evidencia de ejecución

`python backend/scripts/verificar_indices.py` imprime colecciones, validadores, índices y el estado de los índices vectoriales en Atlas (debe decir `READY`), y guarda el resultado en `resultados/verificacion_<fecha>.json`. Esa salida, junto con una captura de **Atlas > Search & Vector Search** mostrando los índices en estado READY, es la evidencia que pidió la revisión.
