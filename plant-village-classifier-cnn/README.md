# 🌱 Plant Disease Classifier CNN

Proyecto de clasificación de enfermedades en plantas utilizando una **Red Neuronal Convolucional (CNN) flexible** construida desde cero.

---

## 📋 Descripción

Este proyecto implementa un clasificador de enfermedades en plantas usando el dataset **PlantVillage**. La arquitectura CNN es completamente configurable, permitiendo experimentar con diferentes números de capas, filtros y tamaños de kernel. Además, se incluye optimización de hiperparámetros con **Optuna**.

### Características principales:

- ✅ CNN flexible con arquitectura configurable dinámicamente
- ✅ Clasificación de 15 tipos de enfermedades en plantas
- ✅ Optimización de hiperparámetros con Optuna
- ✅ Early Stopping para evitar overfitting
- ✅ Soporte para GPU con manejo eficiente de memoria

---

## 📁 Estructura del Proyecto

```
plant-village-classifier-cnn/
├── cnn.py                         # Clase FlexibleCNN con arquitectura dinámica
├── training.py                    # Funciones de entrenamiento y evaluación
├── helper_utils.py                # Utilidades para visualización
├── plant_diseases.ipynb           # Notebook principal de entrenamiento
├── plant_diseases_optuna.ipynb    # Notebook con optimización Optuna
├── plant_diseases_model.pth       # Modelo entrenado
├── best_model_earlystop.pth       # Mejor modelo con early stopping
└── PlantVillage/                  # Dataset de imágenes de plantas
    ├── Pepper__bell___Bacterial_spot/
    ├── Pepper__bell___healthy/
    ├── Potato___Early_blight/
    ├── Potato___healthy/
    ├── Potato___Late_blight/
    ├── Tomato__Target_Spot/
    ├── Tomato__Tomato_mosaic_virus/
    ├── Tomato__Tomato_YellowLeaf__Curl_Virus/
    ├── Tomato_Bacterial_spot/
    ├── Tomato_Early_blight/
    ├── Tomato_healthy/
    ├── Tomato_Late_blight/
    ├── Tomato_Leaf_Mold/
    ├── Tomato_Septoria_leaf_spot/
    └── Tomato_Spider_mites_Two_spotted_spider_mite/
```

---

## 🔧 Componentes Principales

### 1. CNN Flexible (`cnn.py`)

Clase `FlexibleCNN` que permite:
- Número configurable de capas convolucionales
- Filtros y tamaños de kernel personalizables por capa
- Clasificador creado dinámicamente basado en el tamaño del feature map
- Dropout configurable para regularización

```python
model = FlexibleCNN(
    n_layers=3,
    n_filters=[32, 64, 128],
    kernel_sizes=[3, 3, 3],
    dropout_rate=0.5,
    fc_size=256,
    num_classes=15
)
```

### 2. Entrenamiento (`training.py`)

Funciones implementadas:
- `training_epoch()`: Ejecuta una época de entrenamiento con progress bar
- `evaluate_model()`: Evalúa el modelo en el conjunto de validación
- `get_data_loaders()`: Crea DataLoaders con split 80/20
- `extract_attr()`: Guarda atributos en trials de Optuna

### 3. Optimización con Optuna

El notebook `plant_diseases_optuna.ipynb` implementa:
- Búsqueda automática de hiperparámetros óptimos
- Pruning de trials poco prometedores
- Almacenamiento de mejores configuraciones

---

## 🎯 Clases del Dataset

El modelo clasifica **15 categorías** de enfermedades en plantas:

| Planta | Enfermedades |
|--------|-------------|
| 🫑 Pimiento | Bacterial Spot, Healthy |
| 🥔 Papa | Early Blight, Healthy, Late Blight |
| 🍅 Tomate | Target Spot, Mosaic Virus, Yellow Leaf Curl Virus, Bacterial Spot, Early Blight, Healthy, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites |

---

## 🚀 Uso

```python
from cnn import FlexibleCNN
from training import training_epoch, evaluate_model, get_data_loaders
from torchvision import transforms

# Definir transformaciones
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Crear dataloaders
train_loader, val_loader = get_data_loaders(transform, batch_size=32, AIvsReal_path="./PlantVillage")

# Crear modelo
model = FlexibleCNN(
    n_layers=3,
    n_filters=[32, 64, 128],
    kernel_sizes=[3, 3, 3],
    dropout_rate=0.5,
    fc_size=256,
    num_classes=15
)

# Entrenar
for epoch in range(num_epochs):
    loss = training_epoch(model, train_loader, optimizer, criterion, device, epoch, num_epochs)
    accuracy = evaluate_model(model, val_loader, device)
```

---

## 📊 Resultados

- El modelo logra clasificar correctamente las diferentes enfermedades de plantas
- Los pesos del mejor modelo se guardan en `best_model_earlystop.pth`
- La optimización con Optuna permite encontrar la mejor configuración de hiperparámetros

---

## 📦 Dependencias

```bash
pip install torch torchvision matplotlib pillow tqdm optuna
```

---

## 🔗 Navegación

← [Volver al repositorio principal](../README.md)
