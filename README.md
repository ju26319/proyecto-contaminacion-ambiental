# Análisis y pronóstico de contaminación atmosférica: SO₂

Proyecto académico de análisis de series temporales para explorar el comportamiento de la concentración de dióxido de azufre (SO₂) y comparar dos enfoques de pronóstico: ARIMA y una red neuronal recurrente simple (SimpleRNN).

## Objetivo

Cargar registros históricos de calidad del aire, estudiar la serie temporal de SO₂ y evaluar modelos de pronóstico sobre un segmento de prueba separado cronológicamente.

## Estructura

- `City_Types.csv`: conjunto de datos utilizado por el análisis.
- `proyectoarima.py`: preprocesamiento, visualización, entrenamiento y evaluación de ARIMA y SimpleRNN.

## Tecnologías

Python · pandas · NumPy · Matplotlib · scikit-learn · statsmodels · Keras

## Instalación

Se recomienda utilizar un entorno virtual:

```bash
git clone https://github.com/ju26319/proyecto-contaminacion-ambiental.git
cd proyecto-contaminacion-ambiental
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Dependencias

Crea un archivo `requirements.txt` con las librerías utilizadas:

```text
numpy
pandas
matplotlib
scikit-learn
statsmodels
tensorflow
```

Ejecuta:

```bash
python proyectoarima.py
```

## Metodología implementada

1. Carga del CSV y conversión de la columna `Date` a índice temporal.
2. Selección de la variable `SO2`.
3. Separación cronológica de entrenamiento y prueba, sin barajar observaciones.
4. Ajuste de un modelo ARIMA(5, 1, 0).
5. Construcción y entrenamiento de una SimpleRNN con ventanas temporales.
6. Cálculo de MAE y MSE para comparar resultados.

## Limitaciones técnicas por revisar

- Confirmar las unidades, frecuencia temporal, faltantes y calidad de la variable SO₂ en el dataset.
- En la versión actual, las ventanas de la RNN se generan por separado para entrenamiento y prueba; conviene incorporar el contexto final del conjunto de entrenamiento al construir las secuencias de prueba.
- Verificar la forma de entrada de la RNN: Keras espera tensores con dimensiones `(muestras, pasos_temporales, características)`; el código debe remodelar explícitamente las ventanas antes del entrenamiento.
- Ajustar hiperparámetros y comparar contra un pronóstico base antes de extraer conclusiones.
- Las métricas dependen del periodo de prueba y no demuestran por sí solas capacidad de generalización.

## Alcance

Trabajo académico exploratorio. No es un sistema de monitoreo oficial ni debe utilizarse para decisiones ambientales sin validación independiente.
