# EcoClasifica Cusco

Proyecto académico de clasificación de residuos mediante imágenes y aprendizaje profundo.

## Dataset real
Se utiliza **RealWaste**: 4,752 imágenes, 9 clases y fotografías capturadas en un entorno real de recepción de residuos. Fuente UCI: https://archive.ics.uci.edu/dataset/908/realwaste  
Licencia indicada por UCI: CC BY 4.0. Cite el dataset y su artículo original.

Descargue el archivo del dataset desde la ficha UCI, descomprímalo y coloque las carpetas de clases dentro de:
`dataset/raw/RealWaste/`
Ejemplo: `dataset/raw/RealWaste/Cardboard/*.jpg`.

## Entorno
Python 3.10 o 3.11 recomendado.
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Preparación y entrenamiento
```bash
python src/prepare_dataset.py
python src/train.py --model baseline --epochs 8
python src/train.py --model mobilenet_v2 --epochs 8
python src/train.py --model resnet18 --epochs 8
```
Los pesos preentrenados de MobileNetV2 y ResNet18 se descargan desde torchvision la primera vez. Requiere conexión a Internet.
Si el equipo tiene poca memoria, reduzca `--batch` a 8 o 4. En CPU, el entrenamiento puede tardar bastante.

## Gráficos de aprendizaje
Después de entrenar los modelos, ejecuta:
```bash
python src/plot_history.py
```
Esto genera curvas de pérdida y accuracy en `reports/figures/`.

## Evaluación
```bash
python src/evaluate.py --model baseline
python src/evaluate.py --model mobilenet_v2
python src/evaluate.py --model resnet18
```
Se generan informes JSON, CSV y matrices de confusión en `reports/`.

## Interfaz
```bash
streamlit run app.py
```
La interfaz requiere que exista al menos un archivo de pesos entrenados en `models/`.

## Modelos comparados
- Baseline: CNN pequeña creada para el proyecto.
- MobileNetV2: red eficiente con aprendizaje por transferencia.
- ResNet18: red residual como alternativa.

## Estructura de datos
`data/dataset_distribution_reference.csv` contiene el inventario publicado por UCI.
`data/datos_demo_sinteticos.csv` contiene registros simulados únicamente para probar tablas/visualizaciones. **No son fotografías ni sirven para entrenar/evaluar el clasificador.**

## Limitaciones
- El dataset fue capturado en una instalación de gestión de residuos australiana, no en Cusco.
- El sistema clasifica una imagen completa; no detecta múltiples objetos individualmente.
- La confianza no equivale a certeza.
- Las categorías son clases del dataset; deben adaptarse y validarse con residuos locales antes de un uso municipal.
- No debe usarse para decisiones operativas sin pruebas locales y supervisión humana.
