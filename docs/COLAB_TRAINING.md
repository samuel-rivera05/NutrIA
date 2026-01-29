# Entrenar YOLO en Google Colab (GPU)

Sigue estos pasos para entrenar el modelo en Colab usando el dataset Food-101 convertido.

1. Abrir Colab y seleccionar "Runtime > Change runtime type" > GPU (e.g., Tesla T4)

2. Clonar repo y moverse a la carpeta del proyecto:

```bash
!git clone <tu-repo-url> nutrivision
%cd nutrivision
```

3. Instalar dependencias mínimas (ultralytics, torch):

```bash
!pip install ultralytics
```

4. Descargar y preparar Food-101 (ejecutar dentro del repo):

```bash
!python src/models/prepare_food101.py --out data/food101_yolo --workdir /content/data_work
```

5. Iniciar entrenamiento:

```bash
!python src/models/train_yolo.py --data data/food101_yolo/data.yaml --epochs 50 --batch 16 --img 640 --model yolov8n.pt
```

6. Descargar los pesos desde `runs/train/nutrivision/weights/best.pt` una vez finalizado.

Notas:
- Food-101 es un dataset de clasificación; aquí convertimos cada imagen en una caja que ocupa toda la imagen. Esto permite entrenar un detector que aprenda a reconocer la presencia del alimento, aunque no enseñará segmentación fina.
- Para mejores resultados se recomienda etiquetar (o adquirir) un dataset con bounding boxes reales.
