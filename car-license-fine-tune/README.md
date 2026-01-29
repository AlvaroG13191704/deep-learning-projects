# 🚗 Car License Plate Detection

Proyecto de detección de placas de matrícula en vehículos utilizando **Faster R-CNN** con fine-tuning.

---

## 📋 Descripción

Este proyecto implementa un sistema de detección de placas de vehículos basado en el modelo **Faster R-CNN** preentrenado de torchvision. El modelo fue ajustado (fine-tuned) para detectar y localizar placas de matrícula en imágenes de automóviles.

### Características principales:

- ✅ Fine-tuning de Faster R-CNN preentrenado en COCO
- ✅ Dataset personalizado con anotaciones en formato XML (Pascal VOC)
- ✅ Early Stopping para evitar overfitting
- ✅ Learning Rate Scheduler adaptativo (ReduceLROnPlateau)
- ✅ Visualización de predicciones con bounding boxes

---

## 📁 Estructura del Proyecto

```
car-license-fine-tune/
├── dataset.py          # Clase LicensePlateDataset para cargar imágenes y anotaciones XML
├── dataloader.py       # Funciones para crear DataLoaders con splits train/test
├── training.py         # Bucle de entrenamiento con early stopping
├── helper_utils.py     # Utilidades para visualización de imágenes
├── fast_rcnn.ipynb     # Notebook principal con el flujo completo
├── best_model.pth      # Pesos del mejor modelo entrenado
├── archive/            # Dataset original con imágenes y anotaciones
│   ├── images/         # Imágenes de vehículos
│   └── annotations/    # Anotaciones XML con bounding boxes
└── dataset/            # Dataset alternativo (formato Roboflow)
```

---

## 🔧 Componentes Principales

### 1. Dataset (`dataset.py`)

Clase `LicensePlateDataset` que:
- Carga imágenes en formato RGB
- Parsea anotaciones XML para extraer bounding boxes
- Retorna tensores de imagen y diccionarios de targets compatibles con Faster R-CNN

### 2. DataLoader (`dataloader.py`)

- `TransformSubset`: Wrapper para aplicar transformaciones a subsets
- `get_dataloaders()`: Crea DataLoaders con splits configurables y collate function personalizada para detección de objetos

### 3. Entrenamiento (`training.py`)

Función `train_and_evaluate_model()` que implementa:
- Bucle de entrenamiento con backpropagation
- Validación en cada época
- Early Stopping (patience=5)
- Guardado automático del mejor modelo

---

## 🚀 Uso

```python
from dataset import LicensePlateDataset
from dataloader import get_dataloaders
from training import train_and_evaluate_model
import torchvision

# Cargar dataset
dataset = LicensePlateDataset(root_dir="./archive")

# Crear dataloaders
train_loader, test_loader = get_dataloaders(dataset, batch_size=4)

# Cargar modelo preentrenado y modificar cabeza
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
# ... configurar para 2 clases (fondo + placa)

# Entrenar
train_and_evaluate_model(model, train_loader, test_loader, optimizer, scheduler)
```

---

## 📊 Resultados

El modelo entrenado es capaz de:
- Detectar placas de matrícula con alta precisión
- Generar bounding boxes precisos alrededor de las placas
- El mejor modelo se guarda automáticamente en `best_model.pth`

---

## 📦 Dependencias

```bash
pip install torch torchvision pillow matplotlib ipywidgets
```

---

## 🔗 Navegación

← [Volver al repositorio principal](../README.md)
