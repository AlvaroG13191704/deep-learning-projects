# 🧠 Deep Learning Side Projects

Este repositorio contiene proyectos de aprendizaje profundo enfocados en visión por computadora, implementados en PyTorch. Los proyectos exploran diferentes arquitecturas y técnicas de deep learning para resolver problemas reales de clasificación y detección de objetos.

---

## 📂 Proyectos

### 1. [🚗 Car License Plate Detection](./car-license-fine-tune/)

**Detección de placas de vehículos usando Faster R-CNN**

- Fine-tuning de un modelo Faster R-CNN preentrenado para detectar placas de matrícula en imágenes de vehículos
- Implementación de dataset personalizado con anotaciones en formato XML (Pascal VOC)
- Entrenamiento con Early Stopping y scheduler de learning rate adaptativo
- Visualización de bounding boxes sobre las imágenes

**Tecnologías:** PyTorch, torchvision (Faster R-CNN), PIL, XML parsing

---

### 2. [🌱 Plant Disease Classifier](./plant-village-classifier-cnn/)

**Clasificación de enfermedades en plantas usando CNN personalizada**

- Red Neuronal Convolucional (CNN) flexible y configurable con número variable de capas
- Clasificación de 15 categorías de enfermedades en plantas (tomate, papa, pimiento)
- Optimización de hiperparámetros con Optuna
- Entrenamiento con Early Stopping y validación cruzada

**Tecnologías:** PyTorch, Optuna, torchvision, Matplotlib

---

## 🛠️ Requisitos Generales

```bash
pip install torch torchvision matplotlib pillow tqdm optuna ipywidgets
```

## 📊 Datasets

- **Car License Plate:** Dataset con imágenes de vehículos y anotaciones XML de bounding boxes
- **PlantVillage:** Dataset público con imágenes de hojas de plantas sanas y enfermas

---

## 👤 Autor

Proyectos de aprendizaje y experimentación en Deep Learning.
