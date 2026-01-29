"""
NutriVision - Model Evaluator
Evaluación de métricas: Precision, Recall, mAP, FPS
"""

import time
import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics import precision_score, recall_score, f1_score
from collections import defaultdict
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluador de métricas para el modelo de detección
    
    Métricas implementadas:
    - Precision (Precisión)
    - Recall (Sensibilidad)
    - F1 Score
    - mAP@0.5 (Mean Average Precision)
    - FPS (Frames Per Second)
    """
    
    def __init__(self, iou_threshold: float = 0.5):
        """
        Inicializa el evaluador
        
        Args:
            iou_threshold: Umbral IoU para considerar match (TP)
        """
        self.iou_threshold = iou_threshold
        self.metrics_history = []
    
    def calculate_iou(
        self, 
        box1: List[int], 
        box2: List[int]
    ) -> float:
        """
        Calcula Intersection over Union entre dos bounding boxes
        
        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]
            
        Returns:
            IoU score (0-1)
        """
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        # Área de intersección
        inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
        
        # Áreas de cada bbox
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        # Área de unión
        union_area = box1_area + box2_area - inter_area
        
        # IoU
        iou = inter_area / union_area if union_area > 0 else 0
        return iou
    
    def match_detections(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> Tuple[List, List, List]:
        """
        Empareja predicciones con ground truth
        
        Args:
            predictions: Lista de detecciones predichas
            ground_truths: Lista de anotaciones reales
            
        Returns:
            (true_positives, false_positives, false_negatives)
        """
        true_positives = []
        false_positives = []
        false_negatives = []
        
        matched_gt = set()
        
        # Ordenar predicciones por confianza (descendente)
        predictions = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        
        for pred in predictions:
            best_iou = 0
            best_gt_idx = -1
            
            # Buscar el GT con mayor IoU
            for idx, gt in enumerate(ground_truths):
                if idx in matched_gt:
                    continue
                
                # Solo emparejar si las etiquetas coinciden
                if pred['label'] != gt['label']:
                    continue
                
                iou = self.calculate_iou(pred['bbox'], gt['bbox'])
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx
            
            # Verificar si es TP o FP
            if best_iou >= self.iou_threshold:
                true_positives.append({
                    'pred': pred,
                    'gt': ground_truths[best_gt_idx],
                    'iou': best_iou
                })
                matched_gt.add(best_gt_idx)
            else:
                false_positives.append(pred)
        
        # Los GT no emparejados son FN
        for idx, gt in enumerate(ground_truths):
            if idx not in matched_gt:
                false_negatives.append(gt)
        
        return true_positives, false_positives, false_negatives
    
    def calculate_precision_recall(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> Dict[str, float]:
        """
        Calcula Precision y Recall
        
        Args:
            predictions: Detecciones predichas
            ground_truths: Anotaciones reales
            
        Returns:
            Diccionario con métricas
        """
        tp, fp, fn = self.match_detections(predictions, ground_truths)
        
        n_tp = len(tp)
        n_fp = len(fp)
        n_fn = len(fn)
        
        # Precision = TP / (TP + FP)
        precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0
        
        # Recall = TP / (TP + FN)
        recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0
        
        # F1 Score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4),
            'true_positives': n_tp,
            'false_positives': n_fp,
            'false_negatives': n_fn
        }
        
        return metrics
    
    def calculate_ap(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        class_name: str
    ) -> float:
        """
        Calcula Average Precision para una clase
        
        Args:
            predictions: Predicciones para esta clase
            ground_truths: Ground truths para esta clase
            class_name: Nombre de la clase
            
        Returns:
            Average Precision (0-1)
        """
        # Filtrar por clase
        preds_class = [p for p in predictions if p['label'] == class_name]
        gts_class = [g for g in ground_truths if g['label'] == class_name]
        
        if len(gts_class) == 0:
            return 0.0
        
        # Ordenar predicciones por confianza
        preds_class = sorted(preds_class, key=lambda x: x['confidence'], reverse=True)
        
        tp = np.zeros(len(preds_class))
        fp = np.zeros(len(preds_class))
        matched_gt = set()
        
        # Calcular TP y FP
        for i, pred in enumerate(preds_class):
            best_iou = 0
            best_gt_idx = -1
            
            for idx, gt in enumerate(gts_class):
                if idx in matched_gt:
                    continue
                
                iou = self.calculate_iou(pred['bbox'], gt['bbox'])
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx
            
            if best_iou >= self.iou_threshold:
                tp[i] = 1
                matched_gt.add(best_gt_idx)
            else:
                fp[i] = 1
        
        # Calcular precision y recall acumulados
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / len(gts_class)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
        
        # Calcular AP usando interpolación de 11 puntos
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11
        
        return ap
    
    def calculate_map(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> Dict[str, float]:
        """
        Calcula mAP (mean Average Precision) sobre todas las clases
        
        Args:
            predictions: Todas las predicciones
            ground_truths: Todos los ground truths
            
        Returns:
            Diccionario con mAP y AP por clase
        """
        # Obtener todas las clases únicas
        all_classes = set()
        for item in predictions + ground_truths:
            all_classes.add(item['label'])
        
        # Calcular AP por clase
        ap_per_class = {}
        for class_name in all_classes:
            ap = self.calculate_ap(predictions, ground_truths, class_name)
            ap_per_class[class_name] = round(ap, 4)
        
        # Calcular mAP
        map_score = np.mean(list(ap_per_class.values()))
        
        results = {
            'mAP@0.5': round(map_score, 4),
            'AP_per_class': ap_per_class
        }
        
        return results
    
    def measure_fps(
        self,
        detector,
        test_images: List[str],
        n_iterations: int = 50
    ) -> Dict[str, float]:
        """
        Mide la velocidad de inferencia (FPS)
        
        Args:
            detector: Instancia del detector
            test_images: Lista de imágenes de prueba
            n_iterations: Número de iteraciones para promedio
            
        Returns:
            Diccionario con métricas de velocidad
        """
        times = []
        
        for _ in range(n_iterations):
            # Seleccionar imagen aleatoria
            img = np.random.choice(test_images)
            
            # Medir tiempo
            start_time = time.time()
            _ = detector.detect(img, visualize=False)
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        fps = 1 / avg_time if avg_time > 0 else 0
        
        metrics = {
            'avg_inference_time_ms': round(avg_time * 1000, 2),
            'std_inference_time_ms': round(std_time * 1000, 2),
            'fps': round(fps, 2),
            'min_time_ms': round(min(times) * 1000, 2),
            'max_time_ms': round(max(times) * 1000, 2)
        }
        
        return metrics
    
    def full_evaluation(
        self,
        detector,
        test_dataset: List[Tuple[str, List[Dict]]],
        measure_speed: bool = True
    ) -> Dict:
        """
        Evaluación completa del modelo
        
        Args:
            detector: Instancia del detector
            test_dataset: Lista de (image_path, ground_truths)
            measure_speed: Si True, también mide FPS
            
        Returns:
            Diccionario completo con todas las métricas
        """
        logger.info("🚀 Iniciando evaluación completa...")
        
        all_predictions = []
        all_ground_truths = []
        
        # Recolectar predicciones
        for img_path, gts in test_dataset:
            preds = detector.detect(img_path, visualize=False)
            all_predictions.extend(preds)
            all_ground_truths.extend(gts)
        
        # Calcular métricas
        results = {}
        
        # 1. Precision, Recall, F1
        pr_metrics = self.calculate_precision_recall(all_predictions, all_ground_truths)
        results.update(pr_metrics)
        
        # 2. mAP
        map_metrics = self.calculate_map(all_predictions, all_ground_truths)
        results.update(map_metrics)
        
        # 3. FPS (opcional)
        if measure_speed:
            test_images = [img for img, _ in test_dataset]
            speed_metrics = self.measure_fps(detector, test_images, n_iterations=30)
            results.update(speed_metrics)
        
        # Guardar en historial
        self.metrics_history.append({
            'timestamp': time.time(),
            'metrics': results
        })
        
        logger.info("✅ Evaluación completada")
        return results
    
    def save_metrics(self, output_path: str):
        """
        Guarda métricas en archivo JSON
        
        Args:
            output_path: Ruta del archivo de salida
        """
        with open(output_path, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        logger.info(f"💾 Métricas guardadas en: {output_path}")


if __name__ == "__main__":
    # Ejemplo de uso
    evaluator = ModelEvaluator(iou_threshold=0.5)
    
    # Datos de ejemplo
    predictions = [
        {'label': 'apple', 'confidence': 0.95, 'bbox': [100, 100, 200, 200]},
        {'label': 'banana', 'confidence': 0.88, 'bbox': [250, 150, 350, 250]},
    ]
    
    ground_truths = [
        {'label': 'apple', 'bbox': [105, 105, 205, 205]},
        {'label': 'banana', 'bbox': [248, 148, 352, 252]},
        {'label': 'orange', 'bbox': [400, 400, 500, 500]},
    ]
    
    # Calcular métricas
    metrics = evaluator.calculate_precision_recall(predictions, ground_truths)
    print("\n📊 Métricas de Evaluación:")
    print(json.dumps(metrics, indent=2))
    
    # Calcular mAP
    map_results = evaluator.calculate_map(predictions, ground_truths)
    print("\n📈 Mean Average Precision:")
    print(json.dumps(map_results, indent=2))