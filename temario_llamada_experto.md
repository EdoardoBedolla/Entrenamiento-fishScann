# Temario para Llamada con Experto en IA — Clasificador de Pescados

> Trabajo Terminal — ESCOM
> Modelo: EfficientNetV2B0 multi-output (especie + comestibilidad)
> Dataset: ~9.4k imágenes en 5 clases (Huachinango, Otras, Robalo, Sierra, Tilapia)

---

## 0. Resumen ejecutivo (1 minuto)

Estoy entrenando un clasificador de pescados en imágenes que cumple dos objetivos simultáneos:

1. **Identificar la especie** entre 4 clases objetivo (Huachinango, Robalo, Sierra, Tilapia), con una 5ª clase "Otras" que actúa como categoría de rechazo (atún, salmón y cualquier cosa que no quiero identificar).
2. **Clasificar si el pescado es comestible o no** (binario), aprendido a partir de una lista curada de imágenes "malas" (`malos.txt`).

La arquitectura es **EfficientNetV2B0** pre-entrenada en ImageNet, con dos cabezas densas (5 y 2 neuronas) sobre un vector de 256 features. Entrenamiento en 2 fases (feature extraction + fine-tuning de las últimas 60 capas), mixed precision FP16 en RTX 4050, y exportación a TFLite FP16 para Android.

---

## 1. Temario sugerido para la conversación

| # | Tema | Por qué importa |
|---|------|------|
| 1 | **Arquitectura elegida y transfer learning** | Justifica EfficientNetV2B0 vs MobileNet/ResNet en términos de trade-off accuracy/tamaño/velocidad |
| 2 | **Multi-task learning con dos cabezas** | Comparte features entre especie y comestibilidad — ¿es la decisión correcta? |
| 3 | **Estrategias contra overfitting con dataset pequeño (~2.3k/clase)** | El núcleo técnico del proyecto |
| 4 | **Estrategias contra underfitting** | Cuándo el problema es capacidad/datos vs regularización |
| 5 | **Open-set recognition: rechazo de imágenes fuera del dominio** | Por qué objetos random salen como "Tilapia con 99%" y cómo lo mitigo |
| 6 | **Class imbalance** | Sierra tiene ~1.1k imgs, Tilapia ~1.8k, Otras empezó con 200 |
| 7 | **Pipeline de evaluación y métricas más allá de accuracy** | Confusion matrix, recall por clase, calibración |
| 8 | **Despliegue móvil: cuantización y latencia** | TFLite FP16 vs INT8 vs full-FP32 |
| 9 | **Limpieza de datos: imágenes irrelevantes y el listado `malos.txt`** | Cómo decidí qué entra al dataset y qué se etiqueta como no-comestible |
| 10 | **Próximos pasos / pendientes** | Validación cruzada, mejor rechazo OOD, más datos |

---

## 2. Términos técnicos clave (los 5 que más se van a mencionar)

### 2.1 Transfer Learning + Fine-tuning de dos fases

Uso una red **pre-entrenada** (EfficientNetV2B0 sobre ImageNet, 1.4M parámetros). El conocimiento de "bordes, texturas, formas" ya está aprendido. Entreno en dos fases:

- **Fase 1 (head only)**: congelo todo el backbone, entreno solo las dos cabezas densas con LR alto (1e-3) durante 10 épocas. La red aprende a *combinar* features pre-existentes.
- **Fase 2 (fine-tuning)**: descongelo las últimas 60 capas del backbone y entreno con LR muy bajo (1e-5) por 30 épocas. La red ajusta las features de alto nivel a mis pescados específicos.

**Por qué dos fases**: si entreno todo desde el inicio con LR=1e-3, los gradientes ruidosos del cabezal random destruyen las features pre-entrenadas. Si entreno todo con LR=1e-5, el cabezal nunca aprende.

### 2.2 Multi-output / Multi-task Learning

El modelo tiene **dos salidas que comparten backbone**:

```
input (320×320×3)
     ↓
EfficientNetV2B0 backbone
     ↓
GlobalAveragePooling2D
     ↓
Dense 256 (feature_vector)  ← representación compartida
     ↓             ↓
   Dense 5      Dense 64 → Dense 2
   species       edible
```

**Loss compuesta**: `L_total = 1.0 · CE_species + 0.4 · CE_edible`. El peso 0.4 dice "la especie es la tarea principal; la comestibilidad la aprendes de paso". Si pongo `0.4 = 1.0`, la red empieza a comprometer accuracy de especie por aprender comestibilidad.

**Ventaja**: el backbone aprende features útiles para *ambas* tareas (forma del pez, color, estado de la piel/escamas). Esto es **regularización implícita** — la red no puede memorizar trucos específicos a una tarea.

### 2.3 Data Augmentation (online + offline)

Dos pipelines distintos:

- **Online (durante training)**: `RandomFlip`, `RandomRotation(0.08)`, `RandomZoom`, `RandomBrightness`, `RandomContrast`, `RandomTranslation`. Conservadora — no quiero destruir features finos como escamas o el ojo del pescado. Se aplica solo al training set, nunca a val/test.
- **Offline persistente para la clase "Otras"**: como solo tenía 200 imágenes (vs ~2000 en otras clases), pre-genero ~1600 variantes guardadas en disco con augmentaciones más agresivas (flips H+V, rotación ±25°, recorte + resize, jitter de color/saturación, ruido gaussiano, cutout/máscaras rectangulares). Esto **balancea el dataset** y le da diversidad a la clase de rechazo.

**Por qué dos pipelines**: el augmentation online cambia cada época (mayor diversidad efectiva), pero las augmentaciones agresivas pueden destruir información discriminativa entre las 4 especies. Para "Otras" no me importa preservar nada — es la clase "todo lo demás".

### 2.4 Class Imbalance y Class Weights

Tras la expansión, las cantidades son aproximadamente:

```
Huachinango : 2289
Otras       : ~1800 (con augmentación)
Robalo      : 2178
Sierra      : 1116    ← minoría
Tilapia     : 1785
```

Sin compensación, la red minimiza loss diciendo "Huachinango" para todo y aún saca ~25% accuracy. Uso `class_weight="balanced"` de sklearn que asigna a cada clase un peso = `n_samples / (n_classes · n_samples_clase)`. Sierra termina con peso ~1.5×, Huachinango con ~0.8×.

Análogo para la cabeza de comestibilidad — solo ~65 imágenes están marcadas como no-comestibles en `malos.txt`, contra miles de comestibles. El peso para "NoComestible" sale ~50×.

**Detalle técnico**: en Keras multi-output, `class_weight` (parámetro de `fit()`) **no funciona directamente** porque Keras no sabe a qué cabeza aplicarlo. La solución: convierto los pesos en `sample_weight` por cabeza dentro del `tf.data` pipeline.

### 2.5 Mixed Precision (FP16)

Por defecto Keras usa FP32 (4 bytes/peso). Con mixed precision FP16:
- Pesos en FP32 (estabilidad)
- Forward y backward en FP16 (2× más rápido en Tensor Cores de RTX 4050)
- Última capa **forzada a FP32** (`dtype="float32"` en `Dense(softmax)`) porque exp/log en FP16 explotan con valores extremos

Ganancia: ~1.6× speedup en mi setup, ~40% menos VRAM (permite BATCH_SIZE más grande). Sin pérdida medible de accuracy.

---

## 3. Preguntas profundas que el experto puede hacer (y cómo responderlas)

### 3.1 Overfitting

> **"¿Cómo sabes si tu modelo está sobreajustando?"**

Tres señales que monitoreo en tiempo real con `LivePlotCallback`:
1. **Brecha train-val accuracy creciendo**: si train sube a 99% pero val se queda en 85%, hay overfitting.
2. **Val loss empezando a subir** mientras train loss baja. Punto típico tras 15-20 épocas.
3. **Per-class recall colapsando** en alguna clase específica en val mientras train sigue perfecto.

> **"¿Qué estrategias usas para prevenirlo?"**

En orden de impacto:
- **Transfer learning**: el backbone ya está pre-entrenado, así que tengo *menos parámetros efectivos* que entrenar desde cero.
- **Data augmentation online**: cada época ve imágenes ligeramente distintas.
- **Dropout**: 0.30 después del pooling, 0.25 antes de cada cabeza.
- **Early stopping**: `patience=8` sobre `val_species_accuracy`, con `restore_best_weights=True`.
- **ReduceLROnPlateau**: si la val_loss se estanca 3 épocas, divido el LR a la mitad.
- **Class weights**: previenen que la red memorice la clase mayoritaria.
- **Mixed precision FP16**: no es directamente regularizador, pero el ruido numérico actúa como regularización débil.

> **"¿Por qué no usas L2 weight decay?"**

EfficientNetV2 ya viene con weight decay internalizado en sus capas. Agregarle L2 explícito a las cabezas Dense podría ayudar marginalmente; lo tengo pendiente como ablation.

### 3.2 Underfitting

> **"¿Cómo distingues underfitting de overfitting?"**

Underfitting: **train acc baja Y val acc baja** (ambas alrededor de 60-70%). El modelo no aprende ni el training set.
Overfitting: **train alta Y val baja** (train=99%, val=78%). El modelo memoriza pero no generaliza.

> **"¿Qué harías si vieras underfitting?"**

- Descongelar más capas del backbone (subir `FINE_TUNE_LAYERS` de 60 a 120 o más).
- Subir el LR de fine-tuning (de 1e-5 a 5e-5).
- Bajar el dropout (de 0.30 a 0.15).
- Aumentar la capacidad del head (Dense 256 → Dense 512).
- Entrenar más épocas (mi `EPOCHS_FINE=30` es conservador).
- Verificar que las imágenes están entrando bien (decoding correcto, resize sin distorsión).

### 3.3 Mejorar el entrenamiento con ~2300 imágenes/clase

> **"¿2300 imágenes es suficiente?"**

Para fine-tuning sobre una red pre-entrenada en ImageNet: **sí, suficiente para alcanzar >90% en una tarea fine-grained sencilla**. Sin transfer learning, sería marginal.

> **"¿Qué harías para mejorar más?"**

Por orden de costo-beneficio:
1. **Curación**: ya hicimos un pase manual quitando imágenes donde el pez está borroso, oculto en el agua, o el sujeto principal no es pescado. Estimo que esto sube val accuracy ~3-5 puntos.
2. **Más augmentación**: MixUp, CutMix, o RandAugment. MixUp combina linealmente dos imágenes y sus labels — fuerza decisiones más suaves.
3. **Label smoothing** (ε=0.1): en vez de target [1,0,0,0,0], uso [0.9, 0.025, 0.025, 0.025, 0.025]. Reduce sobre-confianza.
4. **Pseudo-labeling**: usar el modelo actual para etiquetar imágenes de iNaturalist no curadas, filtrar las de alta confianza, re-entrenar.
5. **Test-time augmentation (TTA)**: en inferencia, promediar predicciones sobre 5-10 augmentaciones de la misma imagen. Suele dar +1-2% accuracy "gratis" a costa de 5-10× latencia.
6. **Cross-validation estratificada**: mi flag `USE_KFOLD` lo soporta. Me da una estimación menos sesgada del val accuracy y detecta si mi split actual es afortunado/desafortunado.

### 3.4 Open-set recognition (por qué objetos random se clasifican como peces)

> **"Si le enseño una foto de una manzana, ¿qué predice tu modelo?"**

**Probablemente "Tilapia" o "Huachinango" con confianza ~40-60%.** Esto pasa porque **softmax es una función de partición cerrada**: siempre suma 1 sobre las clases conocidas. No tiene la opción "ninguna de estas". Aunque la imagen esté completamente fuera de distribución (OOD), softmax la fuerza a parecerse a la clase más cercana en feature space.

> **"¿Por qué con tanta confianza?"**

Las redes neuronales **están mal calibradas por naturaleza**: softmax produce probabilidades exageradamente altas en regiones del input space donde no vio datos. Esto se llama **the overconfidence problem of deep networks** (Guo et al., 2017).

> **"¿Cómo lo resuelves?"**

Combiné dos estrategias:

1. **Clase de rechazo explícita ("Otras")**: agregué una 5ª clase con imágenes de atún, salmón y otros peces que **no** quiero identificar. La red aprende un *decision boundary* que rodea las 4 especies de interés. Si la entrada cae fuera, va a "Otras".

2. **Confidence thresholding en la app**: aún así, si la confianza máxima es < 70%, rechazo la predicción mostrando "no identificado". Este threshold lo elijo viendo la distribución de confidence en val_set vs imágenes random.

> **"¿Por qué no usas técnicas más sofisticadas como ODIN, OpenMax o Energy-based OOD?"**

Sí las consideré. Para producción serían:
- **ODIN** (Liang et al., 2018): combina temperature scaling con input perturbations. Mejora separación in-distribution vs OOD pero requiere doble forward pass.
- **Energy-based OOD** (Liu et al., 2020): usa `-T·logsumexp(logits/T)` como score de OOD. Más principiado que softmax, no requiere entrenamiento adicional.
- **OpenMax**: ajusta una distribución Weibull a las distancias en feature space; rechaza si la entrada es estadísticamente lejana.

Lo dejé como mejora futura porque añade complejidad de inferencia en móvil (TFLite no soporta todo). La combinación "clase Otras + threshold" cubre el 90% del caso.

### 3.5 Curación de datos y la lista `malos.txt`

> **"¿Cómo decides qué imagen entra al dataset?"**

Inicialmente recolecté ~3000 imágenes de iNaturalist API por especie, filtrando por:
- `taxon_id` correcto
- `out_of_water` = true (no quiero peces nadando — la app es para pescado en mercado/mesa)
- `quality_grade=research` (verificadas por la comunidad)

Después hice **curación manual** con `limpiar_dataset.py` para quitar:
- Imágenes donde el pez está borroso o de espaldas
- Fotos donde el sujeto principal no es el pez (mano del pescador, paisajes)
- Duplicados aproximados

> **"¿Y el archivo `malos.txt`?"**

Listado manual de ~65 imágenes que **sí pertenecen a la especie correcta** pero el pescado está claramente deteriorado: ojos hundidos, color amarillento, branquias oscuras, marcas de descomposición. La regla del dataset es:

```
malos.txt contiene archivos NO COMESTIBLES.
El resto (no listados) se asume COMESTIBLE.
```

El script parsea `malos.txt` ignorando líneas en blanco y comentarios, y construye la etiqueta binaria por imagen. La cabeza `edible` aprende a detectar esos signos de deterioro.

> **"¿65 ejemplos negativos no es muy poco?"**

Sí — es la limitación más clara del modelo de comestibilidad ahora mismo. Por eso uso `class_weight` agresivo (~50× para no-comestible) y `loss_weight=0.4` para la cabeza edible (no quiero que arruine la cabeza species). En producción agregaría más ejemplos negativos vía:
- Aplicar filtros de color/blur a imágenes sanas para simular pescado en mal estado
- Buscar imágenes etiquetadas como "spoiled fish" en datasets de seguridad alimentaria
- Crowdsourcing con expertos en pesca

---

## 4. Detalles del pipeline (referencia rápida durante la llamada)

| Componente | Valor / Justificación |
|------------|----------------------|
| Resolución de entrada | **320×320** (vs 224 estándar). Las escamas y el ojo del pez son features finos; resolución mayor preserva discriminación entre especies similares. |
| Backbone | **EfficientNetV2B0**, 7.1M params. Mejor accuracy/params que MobileNetV2 a costa de un poco más de latencia. |
| Optimizador | **Adam** con LR diferenciado por fase (1e-3 head, 1e-5 fine-tune). |
| Loss | `sparse_categorical_crossentropy` ambas cabezas. |
| Batch size | **16** (limitado por VRAM en 320×320 con FP16). |
| Train/Val/Test | **80/10/10 estratificado por especie**. |
| Mixed precision | **FP16** (Tensor Cores RTX 4050). |
| Augmentation online | Flip H, rotación ±28°, zoom ±10%, brillo ±15%, contraste ±15%, translate ±8%. |
| Augmentation offline | Solo para "Otras": flips H+V, rotación ±25°, recorte+resize, jitter color, ruido gaussiano, cutout. ~1800 imgs sintéticas. |
| Early stopping | `patience=8`, monitor `val_species_accuracy`. |
| LR reduction | `factor=0.5`, `patience=3`, monitor `val_loss`, `min_lr=1e-7`. |
| Exportación | TFLite **FP16** (~12 MB) para Android. FP32 (~25 MB) como referencia. |
| Umbral en app | **CONF_THRESHOLD=0.70** sobre la especie + rechazo si predice "Otras". |

---

## 5. Lo que YO le voy a preguntar al experto

Preparadas para sacarle valor a la llamada (en orden de importancia):

1. **"¿El loss_weight 1.0/0.4 entre species/edible es razonable? ¿Cómo se afina sin grid search exhaustivo?"**
   *Estoy ponderando arbitrariamente. Quizás GradNorm o uncertainty weighting (Kendall et al.) sea mejor.*

2. **"Con 65 ejemplos negativos en la cabeza de comestibilidad, ¿es viable o estoy regalando la métrica? ¿Sugieres tratarla como anomaly detection en vez de classification?"**

3. **"Para el problema de rechazo OOD, ¿qué tan grande debe ser la clase 'Otras' relativamente al resto? ¿1800 vs ~2000 está bien o debería ser 2× para sesgar el rechazo?"**

4. **"¿Vale la pena pre-entrenar en un dataset de peces grande (Fish4Knowledge, NCFM) y luego fine-tune en mis 4 especies, en vez de partir desde ImageNet directamente?"**

5. **"En despliegue móvil con TFLite FP16, ¿he visto reportes de drift de accuracy >1% vs FP32? ¿Conviene cuantización INT8 con calibración o me arriesgo a pérdida grande?"**

6. **"¿Cómo evalúo formalmente la calibración del modelo? Tengo Expected Calibration Error (ECE) en mente pero no sé qué umbral es aceptable."**

7. **"Con multi-task learning, ¿conviene un curriculum: primero solo species, luego congelar y entrenar edible? ¿O simultáneo como ahora?"**

8. **"Para validar en producción sin etiquetas, ¿qué señales debería loggear desde la app? (confidence promedio, distribución de classes predichas, tasa de rechazo, etc.)"**

---

## 6. Anexo: glosario de términos por si los menciona

- **Backbone**: la parte convolucional pre-entrenada (EfficientNetV2B0 en mi caso). Saca features de alto nivel.
- **Head / cabeza**: las capas finales específicas a mi tarea (Dense 256 → softmax).
- **Logits**: las salidas de la última Dense antes de aplicar softmax.
- **Embedding / feature vector**: el vector intermedio (256-D) que captura la "esencia" de la imagen.
- **Fine-tuning**: re-entrenar capas del backbone con LR bajo.
- **Frozen layers**: capas que no se actualizan durante backprop.
- **Confusion matrix**: tabla N×N que muestra cuántas predicciones de la clase real i se mapearon a clase predicha j.
- **Recall / Sensitivity**: TP / (TP+FN). De los positivos reales, cuántos atrapé.
- **Precision**: TP / (TP+FP). De los que predije positivos, cuántos son realmente.
- **F1-score**: media armónica de precision y recall.
- **Macro vs Weighted average**: macro promedia por clase ignorando frecuencias (penaliza ignorar la minoría); weighted pondera por tamaño de clase.
- **Calibración**: si el modelo dice "85% de confianza", ¿es correcto el 85% de las veces?
- **OOD (Out-of-Distribution)**: imágenes que no provienen de la misma distribución que el training set.
- **EMA (Exponential Moving Average)**: técnica que mantiene un promedio movil de los pesos para inferencia más estable. EfficientNetV2 lo usa internamente.

---

## 7. Comandos de demostración

Si el experto quiere ver el modelo correr en vivo:

```bash
# Re-entrenar
python train_fish_classifier.py

# Probar una imagen
python prueba_modelo.py --imagen mi_pez.jpg --umbral 0.70

# Ver curvas de entrenamiento mientras corre
# Las imágenes se actualizan automáticamente:
#   - training_curves_live.png  (dashboard con KPIs)
#   - arquitectura_diagrama.png (capas)
#   - tabla_capas.png           (resumen)
```

Los plots se actualizan **después de cada época** sin necesidad de TensorBoard.
