"""
NutriVision - Kafka Producer
Producer que integra YOLO detector y publica detecciones a Kafka
"""

import json
import uuid
from datetime import datetime
from typing import Dict, List
import logging
from kafka import KafkaProducer
from kafka.errors import KafkaError
import time
import sys
from pathlib import Path
import os
import boto3

# Importar detector YOLO
sys.path.append(str(Path(__file__).parent.parent))
from models.yolo_detector import FoodDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FoodDetectionProducer:
    """
    Kafka Producer que detecta alimentos y publica mensajes
    
    Flujo:
    1. Recibe imagen
    2. Ejecuta detección YOLO
    3. Formatea mensaje JSON
    4. Publica a Kafka topic 'food_detections_raw'
    """
    
    def __init__(
        self,
        bootstrap_servers: List[str] = ['localhost:9092'],
        topic: str = 'food_detections_raw',
        detector_model_path: str = 'yolov8n.pt',
        max_retries: int = 3
    ):
        """
        Inicializa el producer
        
        Args:
            bootstrap_servers: Lista de brokers Kafka
            topic: Tópico de Kafka
            detector_model_path: Ruta al modelo YOLO
            max_retries: Número máximo de reintentos
        """
        self.topic = topic
        self.max_retries = max_retries
        
        # Inicializar detector YOLO
        logger.info("🔧 Inicializando detector YOLO...")
        self.detector = FoodDetector(model_path=detector_model_path)
        
        # Inicializar Kafka producer con configuración robusta
        logger.info("🔧 Conectando a Kafka...")
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None,
            acks='all',  # Esperar confirmación de todos los replicas
            retries=max_retries,
            max_in_flight_requests_per_connection=1,  # Garantizar orden
            compression_type='gzip',  # Comprimir mensajes
            linger_ms=10,  # Batch delay para eficiencia
            batch_size=16384,  # Tamaño de batch
        )
        
        logger.info("✅ Producer inicializado correctamente")
    
    def _create_message(
        self,
        detection: Dict,
        image_path: str,
        user_id: str = "default_user"
    ) -> Dict:
        """
        Crea mensaje en formato JSON para Kafka
        
        Args:
            detection: Detección individual del detector
            image_path: Ruta de la imagen original
            user_id: ID del usuario
            
        Returns:
            Mensaje formateado
        """
        food_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat() + 'Z'
        
        message = {
            'food_id': food_id,
            'user_id': user_id,
            'timestamp': timestamp,
            'label': detection['label'],
            'confidence': detection['confidence'],
            'bbox': detection['bbox'],
            'calories_est': detection['calories_est'],
            'area_ratio': detection.get('area_ratio', 0),
            'image_url': f"s3://nutrivision-data/images-raw/{timestamp.split('T')[0]}/{Path(image_path).name}",
            'metadata': {
                'model_version': 'yolov8n',
                'processing_timestamp': timestamp
            }
        }
        
        return message
    
    def _send_with_retry(
        self,
        message: Dict,
        key: str = None
    ) -> bool:
        """
        Envía mensaje con reintentos automáticos
        
        Args:
            message: Mensaje a enviar
            key: Key del mensaje (opcional)
            
        Returns:
            True si éxito, False si falla
        """
        for attempt in range(self.max_retries):
            try:
                # Enviar mensaje
                future = self.producer.send(
                    self.topic,
                    value=message,
                    key=key
                )
                
                # Esperar confirmación (blocking)
                record_metadata = future.get(timeout=10)
                
                logger.info(
                    f"✅ Mensaje enviado a {self.topic} "
                    f"[partition: {record_metadata.partition}, "
                    f"offset: {record_metadata.offset}]"
                )
                
                return True
                
            except KafkaError as e:
                logger.error(f"❌ Error Kafka (intento {attempt + 1}/{self.max_retries}): {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
                
            except Exception as e:
                logger.error(f"❌ Error inesperado: {e}")
                return False
        
        logger.error(f"❌ Fallo tras {self.max_retries} intentos")
        return False
    
    def process_image(
        self,
        image_path: str,
        user_id: str = "default_user",
        visualize: bool = False
    ) -> Dict:
        """
        Procesa imagen completa: detección + envío a Kafka
        
        Args:
            image_path: Ruta de la imagen
            user_id: ID del usuario
            visualize: Si True, guarda imagen con bboxes
            
        Returns:
            Diccionario con resumen del procesamiento
        """
        logger.info(f"🔍 Procesando imagen: {image_path}")
        
        # 1. Detección YOLO
        start_time = time.time()
        detections = self.detector.detect(image_path, visualize=visualize)
        detection_time = time.time() - start_time
        
        if not detections:
            logger.warning("⚠️  No se detectaron alimentos en la imagen")
            return {
                'status': 'no_detections',
                'image_path': image_path,
                'detections_count': 0
            }
        
        # 2. Crear y enviar mensajes a Kafka
        sent_count = 0
        failed_count = 0
        
        for detection in detections:
            message = self._create_message(detection, image_path, user_id)
            # Si está configurado S3 via env, subir la imagen original al bucket
            try:
                aws_endpoint = os.environ.get('AWS_ENDPOINT_URL')
                s3_client = None
                if aws_endpoint or os.environ.get('AWS_ACCESS_KEY_ID'):
                    # Inicializar cliente S3 (LocalStack o real según entorno)
                    if aws_endpoint:
                        s3_client = boto3.client('s3', endpoint_url=aws_endpoint)
                    else:
                        s3_client = boto3.client('s3')

                if s3_client:
                    bucket = 'nutrivision-data'
                    key = f"images-raw/{timestamp.split('T')[0]}/{Path(image_path).name}"
                    try:
                        with open(image_path, 'rb') as f:
                            s3_client.put_object(Bucket=bucket, Key=key, Body=f)
                        logger.info(f"💾 Imagen subida a S3: s3://{bucket}/{key}")
                        # Actualizar image_url en el mensaje por si cambió
                        message['image_url'] = f"s3://{bucket}/{key}"
                    except Exception as e:
                        logger.warning(f"⚠️  Falló subida a S3: {e}")
            except Exception:
                pass
            
            # Key basada en user_id para particionamiento
            key = f"{user_id}_{detection['label']}"
            
            if self._send_with_retry(message, key):
                sent_count += 1
            else:
                failed_count += 1
        
        # Forzar flush de mensajes pendientes
        self.producer.flush()
        
        processing_time = time.time() - start_time
        
        # 3. Resumen
        summary = {
            'status': 'success',
            'image_path': image_path,
            'user_id': user_id,
            'detections_count': len(detections),
            'messages_sent': sent_count,
            'messages_failed': failed_count,
            'total_calories': sum(d['calories_est'] for d in detections),
            'detection_time_ms': round(detection_time * 1000, 2),
            'total_processing_time_ms': round(processing_time * 1000, 2),
            'detections': detections
        }
        
        logger.info(
            f"✅ Procesamiento completado: {sent_count} mensajes enviados, "
            f"{summary['total_calories']} kcal totales"
        )
        
        return summary
    
    def batch_process(
        self,
        image_paths: List[str],
        user_id: str = "default_user"
    ) -> List[Dict]:
        """
        Procesa múltiples imágenes en lote
        
        Args:
            image_paths: Lista de rutas de imágenes
            user_id: ID del usuario
            
        Returns:
            Lista de resúmenes
        """
        results = []
        
        logger.info(f"🚀 Procesando {len(image_paths)} imágenes en lote...")
        
        for i, img_path in enumerate(image_paths, 1):
            logger.info(f"[{i}/{len(image_paths)}] Procesando: {img_path}")
            
            try:
                result = self.process_image(img_path, user_id)
                results.append(result)
            except Exception as e:
                logger.error(f"❌ Error procesando {img_path}: {e}")
                results.append({
                    'status': 'error',
                    'image_path': img_path,
                    'error': str(e)
                })
        
        return results
    
    def close(self):
        """Cierra la conexión con Kafka"""
        logger.info("🔌 Cerrando producer...")
        self.producer.flush()
        self.producer.close()
        logger.info("✅ Producer cerrado")


def main():
    """Función principal para testing"""
    import argparse
    
    parser = argparse.ArgumentParser(description='NutriVision Kafka Producer')
    parser.add_argument('--image', type=str, required=True, help='Ruta de la imagen')
    parser.add_argument('--user-id', type=str, default='test_user', help='ID del usuario')
    parser.add_argument('--kafka-servers', type=str, default='localhost:9092', 
                       help='Kafka bootstrap servers (comma-separated)')
    parser.add_argument('--visualize', action='store_true', help='Guardar imagen con detecciones')
    
    args = parser.parse_args()
    
    # Parsear servers
    servers = args.kafka_servers.split(',')
    
    # Crear producer
    producer = FoodDetectionProducer(
        bootstrap_servers=servers,
        topic='food_detections_raw'
    )
    
    try:
        # Procesar imagen
        result = producer.process_image(
            image_path=args.image,
            user_id=args.user_id,
            visualize=args.visualize
        )
        
        # Mostrar resultado
        print("\n" + "="*60)
        print("📊 RESUMEN DEL PROCESAMIENTO")
        print("="*60)
        print(json.dumps(result, indent=2))
        
    finally:
        producer.close()


if __name__ == "__main__":
    main()