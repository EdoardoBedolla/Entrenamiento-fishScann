# Arquitectura del modelo `fish_classifier_v3` — Diagramas Mermaid y herramientas de visualización

Documento de apoyo para el reporte de Trabajo Terminal. Contiene los diagramas Mermaid del flujo de inferencia, las capas internas, el esquema de *transfer learning* y un apartado con las herramientas que permiten visualizar gráficamente la arquitectura y los pesos actualizados durante el entrenamiento.

Los diagramas se construyen a partir del resumen oficial del modelo (`model_summary.txt`):

- Entrada: tensor RGB de 320 × 320 × 3.
- *Backbone*: EfficientNetV2-B0 (5 919 312 parámetros, **no entrenables** — *transfer learning*).
- Cabeza compartida: `GlobalAveragePooling2D` → `Dropout` → `Dense(256)`.
- Dos cabezas de salida (*multi-task learning*):
  - **Especie** (5 clases): Huachinango, Otras, Robalo, Sierra, Tilapia.
  - **Comestibilidad** (2 clases): NoComestible, Comestible.
- Parámetros entrenables: 345 799 (≈ 5.5 % del total).

---

## 1. Diagrama 1 — Flujo de inferencia de alto nivel

Pensado para la sección *"Funcionamiento general del sistema"* del reporte. Muestra el recorrido de una imagen desde que entra a la aplicación hasta la presentación de los dos resultados al usuario.

```mermaid
flowchart TD
    A([Usuario captura o carga imagen del pescado]) --> B[Preprocesamiento de imagen]
    B --> B1[Resize a 320 x 320 px]
    B1 --> B2[Conversion a tensor float32]
    B2 --> B3["Normalizacion al rango [-1, 1]<br/>preprocess_input EfficientNetV2"]
    B3 --> C[Tensor de entrada 1 x 320 x 320 x 3]

    C --> D[[Red Neuronal Convolucional<br/>fish_classifier_v3]]

    D --> E1[Salida 1: vector softmax de 5 elementos<br/>probabilidades por especie]
    D --> E2[Salida 2: vector softmax de 2 elementos<br/>probabilidades de comestibilidad]

    E1 --> F1[argmax + class_names.txt]
    E2 --> F2[argmax + edible_names.txt]

    F1 --> G1[/Especie predicha/]
    F2 --> G2[/Estado: Comestible o NoComestible/]

    G1 --> H[Presentacion al usuario]
    G2 --> H

    classDef io fill:#e3f2fd,stroke:#1565c0,color:#0d47a1;
    classDef proc fill:#fff3e0,stroke:#ef6c00,color:#e65100;
    classDef nn fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20;
    classDef out fill:#fce4ec,stroke:#ad1457,color:#880e4f;
    class A,H io;
    class B,B1,B2,B3,C,F1,F2 proc;
    class D nn;
    class E1,E2,G1,G2 out;
```

---

## 2. Diagrama 2 — Arquitectura detallada capa por capa

Este es el diagrama central para la sección *"Diseño detallado del modelo"*. Cada nodo contiene **tipo de capa, forma de salida y número de parámetros** tal como aparecen en `model_summary.txt`.

```mermaid
flowchart TD
    IN["input_image (InputLayer)<br/>shape: (None, 320, 320, 3)<br/>params: 0"]

    IN --> BB["efficientnetv2-b0 (Functional)<br/>shape: (None, 10, 10, 1280)<br/>params: 5,919,312<br/><b>NO ENTRENABLE</b>"]

    BB --> GAP["gap (GlobalAveragePooling2D)<br/>shape: (None, 1280)<br/>params: 0"]
    GAP --> DB["dropout_backbone (Dropout)<br/>shape: (None, 1280)<br/>params: 0"]
    DB --> FV["feature_vector (Dense, ReLU)<br/>shape: (None, 256)<br/>params: 327,936<br/><b>ENTRENABLE</b>"]

    FV --> DSP["dropout_species (Dropout)<br/>shape: (None, 256)<br/>params: 0"]
    FV --> DED["dropout_edible (Dropout)<br/>shape: (None, 256)<br/>params: 0"]

    DSP --> SPE["species (Dense, Softmax)<br/>shape: (None, 5)<br/>params: 1,285<br/><b>ENTRENABLE</b>"]

    DED --> EDD["edible_dense (Dense, ReLU)<br/>shape: (None, 64)<br/>params: 16,448<br/><b>ENTRENABLE</b>"]
    EDD --> EDB["edible (Dense, Softmax)<br/>shape: (None, 2)<br/>params: 130<br/><b>ENTRENABLE</b>"]

    SPE --> OUT1[/"Salida 1: probabilidades por especie<br/>{Huachinango, Otras, Robalo, Sierra, Tilapia}"/]
    EDB --> OUT2[/"Salida 2: probabilidades de comestibilidad<br/>{NoComestible, Comestible}"/]

    classDef frozen fill:#eceff1,stroke:#455a64,color:#263238,stroke-dasharray: 5 3;
    classDef trainable fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20;
    classDef neutral fill:#fff8e1,stroke:#ff8f00,color:#e65100;
    classDef io fill:#e3f2fd,stroke:#1565c0,color:#0d47a1;
    class BB frozen;
    class FV,SPE,EDD,EDB trainable;
    class GAP,DB,DSP,DED neutral;
    class IN,OUT1,OUT2 io;
```

**Lectura académica del diagrama:**

El modelo implementa **aprendizaje multitarea (*multi-task learning*)** con dos cabezas que comparten un mismo *backbone* extractor de características. La capa `feature_vector` actúa como un *embedding* de 256 dimensiones que condensa la información visual relevante y, a partir de ella, dos ramas independientes resuelven problemas distintos pero correlacionados: la identificación de la especie y la evaluación cualitativa del estado de frescura/comestibilidad. Dado que ambas tareas comparten señales visuales (textura de la piel, color de las branquias y los ojos, integridad del tejido), el aprendizaje conjunto regulariza al modelo y mejora la generalización sin duplicar parámetros.

---

## 3. Diagrama 3 — *Transfer Learning* (capas congeladas vs. entrenables)

Útil para la sección *"Estrategia de entrenamiento — Aprendizaje por transferencia"*. Distingue visualmente qué pesos se actualizaron y cuáles permanecieron inalterados durante el ajuste fino.

```mermaid
flowchart LR
    subgraph PRE["FASE 1 (offline, ya realizada por Google)"]
        direction TB
        P1["EfficientNetV2-B0 entrenado en<br/>ImageNet-21k + ImageNet-1k<br/>14M+ imagenes, 21,841 clases"]
    end

    subgraph FROZEN["BACKBONE CONGELADO — 5,919,312 parametros (94.5%)"]
        direction TB
        F1["Stem: Conv2D 3x3 stride 2"]
        F2["Stage 1-3: Fused-MBConv blocks"]
        F3["Stage 4-6: MBConv + Squeeze-Excitation"]
        F4["Head conv 1x1 + BN + Swish"]
        F1 --> F2 --> F3 --> F4
    end

    subgraph TRAIN["CABEZA ENTRENADA EN ESTE TT — 345,799 parametros (5.5%)"]
        direction TB
        T1["GlobalAveragePooling2D"]
        T2["Dropout"]
        T3["Dense feature_vector (256)"]
        T4a["Cabeza Especie<br/>Dropout + Dense(5, softmax)"]
        T4b["Cabeza Comestibilidad<br/>Dropout + Dense(64) + Dense(2, softmax)"]
        T1 --> T2 --> T3
        T3 --> T4a
        T3 --> T4b
    end

    P1 -. "pesos preentrenados<br/>transferidos" .-> FROZEN
    FROZEN ==> TRAIN

    classDef pre fill:#f3e5f5,stroke:#6a1b9a,color:#4a148c;
    classDef frozen fill:#eceff1,stroke:#455a64,color:#263238,stroke-dasharray: 5 3;
    classDef trainable fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20;
    class P1 pre;
    class F1,F2,F3,F4 frozen;
    class T1,T2,T3,T4a,T4b trainable;
```

**Justificación académica:** El conjunto de datos disponible (≈ 2 300 imágenes recolectadas vía iNaturalist) es insuficiente para entrenar desde cero una red profunda con millones de parámetros sin caer en sobreajuste. La estrategia de *transfer learning* aprovecha las representaciones jerárquicas ya aprendidas por EfficientNetV2-B0 sobre ImageNet (bordes, texturas, formas y patrones visuales generales) y reutiliza esas características como punto de partida. Únicamente se entrena la cabeza específica del dominio, lo que reduce el costo computacional, acelera la convergencia y disminuye drásticamente el riesgo de sobreajuste.

---

## 4. Diagrama 4 — Flujo de inferencia paso a paso con tensores (vista secuencial)

Versión "didáctica" que sirve para narrar paso a paso qué le ocurre a una imagen. Útil para diapositivas de defensa.

```mermaid
sequenceDiagram
    autonumber
    participant U as Usuario
    participant App as Aplicacion
    participant Pre as Preprocesamiento
    participant CNN as EfficientNetV2-B0
    participant H as Cabeza compartida
    participant SH as Cabeza Especie
    participant EH as Cabeza Comestibilidad

    U->>App: Imagen del pescado
    App->>Pre: Imagen RGB original
    Pre->>Pre: Resize 320x320, float32, normalizacion [-1, 1]
    Pre->>CNN: Tensor (1, 320, 320, 3)
    Note over CNN: 5.9M parametros congelados
    CNN->>H: Mapa caracteristicas (1, 10, 10, 1280)
    H->>H: GAP -> (1, 1280)
    H->>H: Dropout -> Dense(256, ReLU)
    H->>SH: Embedding (1, 256)
    H->>EH: Embedding (1, 256)
    SH->>SH: Dropout -> Dense(5, Softmax)
    EH->>EH: Dropout -> Dense(64, ReLU) -> Dense(2, Softmax)
    SH-->>App: Vector p_especie (5)
    EH-->>App: Vector p_comestible (2)
    App->>App: argmax + tablas class_names / edible_names
    App-->>U: "Especie: X — Estado: Y (confianza %)"
```

---

## 5. ¿Existe una forma gráfica de ver las capas conectadas y los pesos actualizados?

**Sí**, y para el reporte conviene mencionar al menos tres herramientas complementarias que permiten visualizar tanto la **topología** como la **dinámica de los pesos** durante el entrenamiento:

### 5.1 Netron — visualizador estático de la arquitectura

Permite abrir directamente `best_model.keras`, `best_model.h5` o `fish_classifier.tflite` y obtener un grafo navegable en el que cada nodo es una capa y cada arista una conexión. Al hacer clic sobre una capa muestra: forma de entrada/salida, función de activación, número de parámetros y los **tensores de pesos** asociados (kernels, biases). Es la herramienta más usada en publicaciones académicas para incluir figuras de la arquitectura.

- Instalación: `pip install netron`
- Uso: `python -m netron best_model.keras` (abre el visor en el navegador).
- Web (sin instalar): https://netron.app/

### 5.2 `tf.keras.utils.plot_model` — diagrama oficial de Keras

Genera un PNG/PDF con la misma información que el `model.summary()` pero en forma de grafo. Es la figura clásica que se incluye en reportes y artículos.

```python
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

modelo = load_model("best_model.keras")
plot_model(
    modelo,
    to_file="arquitectura_modelo_keras.png",
    show_shapes=True,
    show_layer_names=True,
    show_layer_activations=True,
    expand_nested=True,   # despliega el interior de EfficientNetV2-B0
    dpi=200
)
```

Requiere `graphviz` y `pydot` instalados. La opción `expand_nested=True` es la que despliega las ~270 capas internas del *backbone*; sin ella, EfficientNetV2-B0 aparece como un único bloque.

### 5.3 TensorBoard — pesos, gradientes y curva de aprendizaje

Es la herramienta que responde directamente a tu segunda pregunta: **"qué pesos se fueron actualizando"**. TensorBoard registra histogramas de cada tensor de pesos en cada época, y permite ver:

- Cómo cambia la distribución de los pesos de `feature_vector`, `species`, `edible_dense` y `edible` a lo largo del entrenamiento (capas entrenables).
- Cómo los pesos del *backbone* EfficientNetV2-B0 permanecen constantes (capas congeladas) — esto valida visualmente el *transfer learning*.
- El grafo computacional completo (similar a Netron, pero con la información del entrenamiento).
- Las curvas de pérdida y exactitud para cada cabeza.

Para activarlo basta agregar el *callback* al `model.fit(...)`:

```python
import tensorflow as tf, datetime

logdir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tb_cb = tf.keras.callbacks.TensorBoard(
    log_dir=logdir,
    histogram_freq=1,        # histogramas de pesos por epoca
    write_graph=True,        # grafo computacional
    write_images=True,       # visualiza filtros como imagenes
    update_freq="epoch",
    profile_batch=0
)

modelo.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[tb_cb])
```

Y se lanza con:

```bash
tensorboard --logdir logs/fit
```

Tu carpeta `logs/` ya existe — si esos registros se generaron con `histogram_freq>=1`, abrir TensorBoard te mostrará los pesos actualizados sin necesidad de reentrenar.

### 5.4 Visualkeras — figuras "tipo bloques 3D" para portada/defensa

Produce ilustraciones estéticas estilo "rebanadas apiladas" útiles para diapositivas. No es tan informativa como Netron, pero comunica visualmente la profundidad de la red.

```python
import visualkeras
from tensorflow.keras.models import load_model

modelo = load_model("best_model.keras")
visualkeras.layered_view(
    modelo,
    to_file="arquitectura_visualkeras.png",
    legend=True,
    spacing=20
).show()
```

### 5.5 Resumen comparativo

| Herramienta | Topología | Pesos | Evolución durante entrenamiento | Mejor uso en el reporte |
|---|---|---|---|---|
| `plot_model` (Keras) | Sí | No | No | Figura formal de la arquitectura |
| Netron | Sí (interactivo) | Sí (tensor por capa) | No | Anexo técnico / inspección |
| TensorBoard | Sí | Sí | **Sí** (histogramas por época) | Sección de validación de *transfer learning* |
| Visualkeras | Parcial | No | No | Portada o diapositiva resumen |

Para tu TT la combinación recomendada es: **`plot_model` + Netron + TensorBoard**. La primera aporta la figura limpia para el capítulo de diseño, Netron permite incluir detalle de cualquier capa específica que se discuta y TensorBoard sustenta empíricamente la afirmación de que el *backbone* permaneció congelado mientras las capas de la cabeza se ajustaron.
