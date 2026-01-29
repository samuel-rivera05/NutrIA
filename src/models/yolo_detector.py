"""
NutriVision - YOLO Food Detector
Implementación de detector de objetos para reconocimiento de alimentos
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FoodDetector:
    """
    Detector de alimentos usando YOLOv8
    
    Attributes:
        model: Modelo YOLO cargado
        conf_threshold: Umbral de confianza para detecciones
        iou_threshold: Umbral IoU para NMS
        food_classes: Diccionario de clases de alimentos con calorías
    """
    
    def __init__(
        self, 
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45
    ):
        """
        Inicializa el detector
        
        Args:
            model_path: Ruta al modelo YOLO (.pt)
            conf_threshold: Umbral de confianza (0-1)
            iou_threshold: Umbral IoU para NMS
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Cargar modelo
        try:
            self.model = YOLO(model_path)
            logger.info(f"✅ Modelo cargado desde {model_path}")
        except Exception as e:
            logger.error(f"❌ Error cargando modelo: {e}")
            raise
        
        # Diccionario de alimentos y calorías aproximadas (por 100g)
        self.food_classes = {
            'apple': 52,
            'banana': 89,
            'orange': 47,
            'pizza': 266,
            'burger': 295,
            'salad': 15,
            'pasta': 131,
            'rice': 130,
            'chicken': 239,
            'beef': 250,
            'fish': 206,
            'bread': 265,
            'cake': 257,
            'cookie': 502,
            'donut': 452,
            'egg': 155,
            'cheese': 402,
            'milk': 61,
            'coffee': 2,
            'tea': 1,
            'water': 0,
            'sandwich': 200,
            'sushi': 143,
            'taco': 226,
            'burrito': 206,
            'ice_cream': 207,
            'french_fries': 312,
            'hot_dog': 290,
            'carrot': 41,
            'broccoli': 34,
            'tomato': 18,
            'potato': 77,
            'corn': 86,
            'strawberry': 32,
            'grape': 69,
            'watermelon': 30,
        }
    
    def detect(
        self, 
        image_path: str,
        visualize: bool = False
    ) -> List[Dict]:
        """
        Detecta alimentos en una imagen
        
        Args:
            image_path: Ruta a la imagen
            visualize: Si True, guarda imagen con bounding boxes
            
        Returns:
            Lista de detecciones con formato:
            [
                {
                    'label': 'apple',
                    'confidence': 0.95,
                    'bbox': [x1, y1, x2, y2],
                    'calories_est': 95,
                    'area_ratio': 0.15
                },
                ...
            ]
        """
        # Leer imagen
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"No se pudo cargar la imagen: {image_path}")
        
        # Inferencia
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        detections = []
        image_area = image.shape[0] * image.shape[1]
        
        # Procesar resultados
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Extraer información
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                label = self.model.names[class_id]
                
                # Calcular área del bbox
                bbox_area = (x2 - x1) * (y2 - y1)
                area_ratio = bbox_area / image_area
                
                # Estimar calorías basadas en área (suposición: 100g por 15% de área)
                calories_per_100g = self.food_classes.get(label, 100)
                estimated_grams = (area_ratio / 0.15) * 100
                estimated_calories = int((calories_per_100g * estimated_grams) / 100)
                
                detection = {
                    'label': label,
                    'confidence': round(confidence, 3),
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'calories_est': estimated_calories,
                    'area_ratio': round(area_ratio, 4)
                }
                
                detections.append(detection)
        
        # Visualización opcional
        if visualize:
            self._visualize_detections(image, detections, image_path)
        
        logger.info(f"🔍 Detectados {len(detections)} alimentos en {image_path}")
        return detections
    
    def _visualize_detections(
        self, 
        image: np.ndarray, 
        detections: List[Dict],
        original_path: str
    ):
        """
        Dibuja bounding boxes en la imagen
        
        Args:
            image: Imagen numpy array
            detections: Lista de detecciones
            original_path: Ruta de la imagen original
        """
        output_image = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            label = det['label']
            conf = det['confidence']
            calories = det['calories_est']
            
            # Dibujar bbox
            cv2.rectangle(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Texto con etiqueta, confianza y calorías
            text = f"{label} {conf:.2f} | {calories}kcal"
            
            # Fondo para el texto
            (text_width, text_height), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                output_image, 
                (x1, y1 - text_height - 10), 
                (x1 + text_width, y1), 
                (0, 255, 0), 
                -1
            )
            
            # Texto
            cv2.putText(
                output_image, 
                text, 
                (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (0, 0, 0), 
                2
            )
        
        # Guardar imagen procesada
        output_path = str(Path(original_path).parent / f"detected_{Path(original_path).name}")
        cv2.imwrite(output_path, output_image)
        logger.info(f"💾 Imagen procesada guardada en: {output_path}")
    
    def batch_detect(
        self, 
        image_paths: List[str],
        batch_size: int = 8
    ) -> List[List[Dict]]:
        """
        Detección en lote de múltiples imágenes
        
        Args:
            image_paths: Lista de rutas de imágenes
            batch_size: Tamaño del lote para procesamiento
            
        Returns:
            Lista de listas de detecciones
        """
        all_detections = []
        
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i+batch_size]
            
            for img_path in batch:
                try:
                    detections = self.detect(img_path)
                    all_detections.append(detections)
                except Exception as e:
                    logger.error(f"Error procesando {img_path}: {e}")
                    all_detections.append([])
        
        return all_detections


if __name__ == "__main__":
    # Ejemplo de uso
    detector = FoodDetector(
        model_path="yolov8n.pt",
        conf_threshold=0.5
    )
    
    # Detectar en una imagen
    detections = detector.detect(
        "test_images/food_sample.jpg",
        visualize=True
    )
    
    print("\n📊 Resultados de detección:")
    for i, det in enumerate(detections, 1):
        print(f"\n{i}. {det['label'].upper()}")
        print(f"   Confianza: {det['confidence']:.2%}")
        print(f"   Calorías estimadas: {det['calories_est']} kcal")
        print(f"   Ubicación: {det['bbox']}")
    
    total_calories = sum(d['calories_est'] for d in detections)
    print(f"\n🍽️  TOTAL DE CALORÍAS: {total_calories} kcal")