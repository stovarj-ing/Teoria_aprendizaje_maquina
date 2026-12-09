# Teoría Aprendizaje de Máquina

Implementaciones, talleres, parciales y proyecto final del curso **Teoría del Aprendizaje de Máquina** (TAM), Universidad Nacional de Colombia, Sede Manizales, semestre 2026-2.

Los notebooks de práctica son autocontenidos: cargan o generan sus propios datos y pueden ejecutarse de principio a fin. Los notebooks del proyecto final se entregan ejecutados; sus datos crudos no se publican en este repositorio.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## Contenido

| Carpeta | Notebook | Tema | Material adicional |
|---|---|---|---|
| `Implementaciones/` | [ActividadTAM.ipynb](Implementaciones/ActividadTAM.ipynb) | Perceptrón multicapa (784 → 64 → 16 → 10) sobre MNIST: arquitectura, compilación, entrenamiento y evaluación | — |
| `Implementaciones/` | [ActividadTAM_con_interfaz.ipynb](Implementaciones/ActividadTAM_con_interfaz.ipynb) | Extensión del anterior: `EarlyStopping`, matriz de confusión, guardado del modelo en `.keras`, preprocesamiento de imágenes propias e interfaz con Gradio | — |
| `Parciales/` | [Parcial_TAM_1.ipynb](Parciales/Parcial_TAM_1.ipynb) | **Ejercicio 1.5:** comparación de OLS, ML, Ridge y MAP en regresión lineal sobre características polinomiales. **Ejercicio 2.4:** estimación de MMD² con kernel RBF entre MNIST y Fashion-MNIST, con matrices de similitud por clase | [Parcial_TAM_1.pdf](Parciales/Parcial_TAM_1.pdf) |
| `Talleres/` | [Taller1.ipynb](Talleres/Taller1.ipynb) | Covarianza y correlación de Pearson sobre píxeles de MNIST, y su equivalente en el espacio del kernel mediante la matriz de Gram | — |
| `Talleres/` | [Taller_2_TAM.ipynb](Talleres/Taller_2_TAM.ipynb) | Señal senoidal con ruido gaussiano (AWGN), matriz de diseño polinomial y reconstrucción con LS, RLS, ML y MAP | — |
| `Talleres/` | [Taller_TAM_Alternativo.ipynb](Talleres/Taller_TAM_Alternativo.ipynb) | Solución computacional del Taller 1: clasificación lineal y perceptrón, k-NN con k = 1, 5, 15, matriz de confusión y métricas de evaluación | [Taller_TAM_Alternativo.pdf](Talleres/Taller_TAM_Alternativo.pdf) |
| `Talleres/` | [TAM_clase.ipynb](Talleres/TAM_clase.ipynb) | Demostración de clase: generación de una señal, adición de ruido y reconstrucción | — |

## Proyecto final

**[Pronóstico de potencia activa a 24 h](Proyecto/potencia_activa/README.md)** estima la curva horaria de las próximas 24 horas del edificio 200 con un híbrido de climatología por hora y tipo de día más un GBM sobre el residuo. Incluye la corrección del factor de potencia de la serie, la regla de feriado, variables exógenas (clima y ocupación de las salas), validación temporal, dashboard interactivo y avisos por Telegram.

| Entregable | Contenido |
|---|---|
| [01_forecast_potencia.ipynb](Proyecto/potencia_activa/01_forecast_potencia.ipynb) | Notebook ejecutado: serie corregida, híbrido, regla de feriado y backtest |
| [README.md](Proyecto/potencia_activa/README.md) | Documentación completa: modelo, resultados, límites y cómo correrlo |
| [EXOGENAS_Y_BENCHMARK.md](Proyecto/potencia_activa/EXOGENAS_Y_BENCHMARK.md) | Clima, ocupación, benchmark e interpretabilidad |
| [dashboard.py](Proyecto/potencia_activa/dashboard.py) | Dashboard Streamlit de cuatro pestañas |
| [alerts.py](Proyecto/potencia_activa/alerts.py) | Avisos diarios por Telegram |

Los ZIP con las mediciones originales no se publican. La serie corregida, los modelos, las tablas y las figuras sí están en el repositorio. Para regenerar la serie hacen falta los ZIP y la serie de 1 min de `Proyecto/data/processed/`.

## Temas cubiertos

- **Estimación y regresión lineal:** mínimos cuadrados, máxima verosimilitud, regularización Ridge y máximo a posteriori (MAP).
- **Métodos kernel:** matrices de Gram, covarianza y correlación en el espacio de características, máxima discrepancia media (MMD²).
- **Clasificación:** perceptrón, k-NN y fronteras de decisión.
- **Evaluación de modelos:** matriz de confusión, accuracy, precision, recall, F1 y limitaciones del accuracy con clases desbalanceadas.
- **Redes neuronales:** perceptrón multicapa en TensorFlow/Keras, entrenamiento, `EarlyStopping` e inferencia sobre imágenes propias.
- **Preprocesamiento:** normalización, redimensionamiento y adaptación de imágenes al formato de MNIST.

## Cómo ejecutar

### En Google Colab

1. Abre el notebook desde GitHub.
2. Usa **Open in Colab** o descárgalo y súbelo a [colab.research.google.com](https://colab.research.google.com/).
3. Ejecuta con **Runtime → Run all**.

Todos los notebooks funcionan en Colab. El único que importa `google.colab` es `ActividadTAM_con_interfaz`, como alternativa a la carga de archivos con Gradio.

### En local

Se recomienda un entorno virtual con Python 3.10 o superior:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow torch torchvision opencv-python pillow gradio jupyter
jupyter notebook
```

No es necesario descargar datasets: MNIST y Fashion-MNIST se obtienen automáticamente mediante `tensorflow.keras.datasets` y `torchvision`, y `make_moons` se genera con `scikit-learn`.

Para el proyecto final, instala las dependencias de `Proyecto/potencia_activa/requirements.txt` y sigue las instrucciones de [su README](Proyecto/potencia_activa/README.md). Recuerda que los ZIP originales no están incluidos.

## Estructura del repositorio

```
.
├── Implementaciones/
│   ├── ActividadTAM.ipynb
│   └── ActividadTAM_con_interfaz.ipynb
├── Parciales/
│   ├── Parcial_TAM_1.ipynb
│   └── Parcial_TAM_1.pdf
├── Proyecto/
│   ├── data/processed/medidor200_1min.csv
│   └── potencia_activa/
│       ├── 01_forecast_potencia.ipynb
│       ├── dashboard.py, alerts.py, forecast.py, occupancy.py
│       ├── analysis/, data/, models/, reports/
│       └── README.md
└── Talleres/
    ├── TAM_clase.ipynb
    ├── Taller1.ipynb
    ├── Taller_2_TAM.ipynb
    ├── Taller_TAM_Alternativo.ipynb
    └── Taller_TAM_Alternativo.pdf
```

## Notas

- Los notebooks conservan las salidas de ejecución (gráficas, métricas y matrices) como referencia de los resultados obtenidos.
- El entrenamiento del MLP puede tardar unos minutos según el hardware; en Colab se recomienda activar GPU.
- Los PDF adjuntos corresponden al enunciado o al informe entregado junto con el notebook.

## Autor

**Sebastián Tovar** — [@stovarj-ing](https://github.com/stovarj-ing)

Curso Teoría del Aprendizaje de Máquina, Universidad Nacional de Colombia, 2026-2.
