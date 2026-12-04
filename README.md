# Clasificación de uso de suelo con imágenes satelitales (EuroSAT)

Proyecto final de **Redes Neuronales y Aprendizaje Profundo**
Alumno: Javier Martínez Hernández

## De qué trata

Quería que un modelo pudiera ver una foto satelital y decir qué hay en ella: cultivo, bosque, zona residencial, río, carretera, etc. Es un problema de clasificación de imágenes con 10 clases.

Probé tres técnicas, de la más simple a la más compleja, para ver cuál funcionaba mejor y qué clases se confundían más:

1. **CNN simple** (mi línea base)
2. **CNN con bloques residuales + BatchNorm + Dropout y L2**
3. **Transfer learning con ResNet-50** (preentrenada en ImageNet) con fine-tuning

Además hice un extra: probar ResNet-50 agrandando las imágenes a 224×224 en vez de 128×128, para ver si cambiaba algo.

## Dataset

Usé **EuroSAT RGB**: 27,000 imágenes de 64×64 píxeles, divididas en 10 clases (AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River y SeaLake).

- Descarga: https://github.com/phelber/EuroSAT
- No lo subí al repo porque pesa bastante, por eso dejo el enlace.

Dividí los datos 70 % entrenamiento, 15 % validación y 15 % prueba (estratificado). Revisé que no hubiera imágenes dañadas, vacías ni duplicadas.

## Resultados

| Modelo | Parámetros | Accuracy en prueba | F1 macro |
|---|---|---|---|
| 1. CNN simple | 1.14 M | 84.8 % | 0.839 |
| **2. CNN residual + regularización** | **0.48 M** | **97.3 %** | **0.972** |
| 3. ResNet-50 (128 px) | 23.6 M | 96.3 % | 0.962 |
| Extra: ResNet-50 (224 px) | 23.6 M | 96.8 % | 0.967 |

Lo que vi:

- El mejor fue el **modelo 2**, y con unas 49 veces menos parámetros que ResNet-50. Eso me sorprendió bastante.
- La CNN simple tenía sobreajuste y confundía sobre todo *PermanentCrop* y *Highway*. Con BatchNorm, L2 y Dropout se arregló casi todo.
- ResNet-50 también sobreajustó durante el fine-tuning, y agrandar a 224 px ayudó un poquito pero no le ganó al modelo 2.

## Qué hay en el repo

```
├── README.md
├── notebooks/
│   └── proyecto_eurosat.ipynb     # todo el código y el análisis (etapas 1, 2, 3 y extra)
└── presentacion/
    └── presentacion_final.pdf     # la presentación del proyecto
```

El notebook está hecho para Google Colab con GPU, usando TensorFlow/Keras.
