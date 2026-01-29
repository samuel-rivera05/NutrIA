"""
NutriVision - Kafka Consumer
Consumer que procesa detecciones y las persiste en S3/DynamoDB
"""

import json
import logging
import os
from typing import Dict, List
from kafka import KafkaConsumer
from kafka.errors import KafkaError
import time
import boto3
from datetime import datetime
import signal
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FoodDetectionConsumer:
    """
    Kafka Consumer que procesa detecciones de alimentos
    
    Funcionalidades:
    1. Consume mensajes del topic 'food_detections_raw'
    2. Transforma y valida datos
    3. Persiste en S3 (raw data)
    4. Persiste en DynamoDB (consultas rápidas)
    5. Checkpoint para tolerancia a fallos
    """
    
    def __init__(
        self,
        bootstrap_servers: List[str] = ['localhost:9092'],
        topic: str = 'food_detections_raw',
        group_id: str = 'nutrivision-consumer-group',
        auto_offset_reset: str = 'earliest',
        enable_s3: bool = True,
        enable_dynamodb: bool = True,
        batch_size: int = 10,
        aws_endpoint_url: str | None = None
    ):
        """
        Inicializa el consumer
        
        Args:
            bootstrap_servers: Lista de brokers Kafka
            topic: Tópico a consumir
            group_id: Consumer group ID
            auto_offset_reset: 'earliest' o 'latest'
            enable_s3: Si True, guarda en S3
            enable_dynamodb: Si True, guarda en DynamoDB
            batch_size: Tamaño de micro-batch
        """
        self.topic = topic
        self.batch_size = batch_size
        self.enable_s3 = enable_s3
        self.enable_dynamodb = enable_dynamodb
        self.running = True
        
        # Inicializar consumer Kafka
        logger.info("🔧 Inicializando Kafka Consumer...")
        self.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=False,  # Manual commit para garantizar procesamiento
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            max_poll_records=batch_size,
            session_timeout_ms=30000,
            heartbeat_interval_ms=10000
        )
        
        # Permitir override de endpoint (LocalStack / testing)
        self.aws_endpoint_url = aws_endpoint_url or os.environ.get('AWS_ENDPOINT_URL')

        if self.enable_s3:
            if self.aws_endpoint_url:
                self.s3_client = boto3.client('s3', endpoint_url=self.aws_endpoint_url)
            else:
                self.s3_client = boto3.client('s3')
            self.s3_bucket = 'nutrivision-data'
            logger.info("✅ Cliente S3 inicializado")

        if self.enable_dynamodb:
            if self.aws_endpoint_url:
                self.dynamodb = boto3.resource('dynamodb', endpoint_url=self.aws_endpoint_url)
            else:
                self.dynamodb = boto3.resource('dynamodb')
            self.table = self.dynamodb.Table('nutritional_log')
            logger.info("✅ Cliente DynamoDB inicializado")

        # Inicializar CloudWatch client (opcional)
        try:
            if self.aws_endpoint_url:
                self.cloudwatch = boto3.client('cloudwatch', endpoint_url=self.aws_endpoint_url)
            else:
                self.cloudwatch = boto3.client('cloudwatch')
            logger.info("✅ Cliente CloudWatch inicializado")
        except Exception:
            self.cloudwatch = None
        
        # Estadísticas
        self.stats = {
            'messages_processed': 0,
            'messages_failed': 0,
            'batches_processed': 0,
            'start_time': time.time()
        }
        
        # Registrar handler para shutdown graceful
        signal.signal(signal.SIGINT, self._shutdown_handler)
        signal.signal(signal.SIGTERM, self._shutdown_handler)
        
        logger.info("✅ Consumer inicializado correctamente")
    
    def _shutdown_handler(self, signum, frame):
        """Handler para shutdown graceful"""
        logger.info("🛑 Recibida señal de shutdown...")
        self.running = False
    
    def _validate_message(self, message: Dict) -> bool:
        """
        Valida que el mensaje tiene los campos requeridos
        
        Args:
            message: Mensaje a validar
            
        Returns:
            True si válido, False si no
        """
        required_fields = [
            'food_id', 'user_id', 'timestamp', 'label',
            'confidence', 'bbox', 'calories_est'
        ]
        
        for field in required_fields:
            if field not in message:
                logger.warning(f"⚠️  Mensaje inválido: falta campo '{field}'")
                return False
        
        # Validar tipos
        if not isinstance(message['bbox'], list) or len(message['bbox']) != 4:
            logger.warning("⚠️  Mensaje inválido: bbox incorrecto")
            return False
        
        if not (0 <= message['confidence'] <= 1):
            logger.warning("⚠️  Mensaje inválido: confidence fuera de rango")
            return False
        
        return True
    
    def _transform_message(self, message: Dict) -> Dict:
        """
        Transforma mensaje para formato de persistencia
        
        Args:
            message: Mensaje original
            
        Returns:
            Mensaje transformado
        """
        # Añadir timestamp de procesamiento
        message['processed_at'] = datetime.utcnow().isoformat() + 'Z'
        
        # Convertir bbox a string para DynamoDB
        message['bbox_str'] = json.dumps(message['bbox'])
        
        # Añadir fecha para particionamiento
        date_str = message['timestamp'].split('T')[0]
        message['date_partition'] = date_str
        
        return message
    
    def _save_to_s3(self, messages: List[Dict]) -> bool:
        """
        Guarda batch de mensajes en S3
        
        Args:
            messages: Lista de mensajes
            
        Returns:
            True si éxito, False si falla
        """
        try:
            # Agrupar por fecha para particionamiento
            by_date = {}
            for msg in messages:
                date = msg['date_partition']
                if date not in by_date:
                    by_date[date] = []
                by_date[date].append(msg)
            
            # Guardar cada partición
            for date, msgs in by_date.items():
                timestamp = int(time.time() * 1000)
                key = f"raw-detections/{date}/batch_{timestamp}.json"
                
                # Crear objeto JSON Lines (NDJSON)
                content = '\n'.join([json.dumps(m) for m in msgs])
                
                self.s3_client.put_object(
                    Bucket=self.s3_bucket,
                    Key=key,
                    Body=content.encode('utf-8'),
                    ContentType='application/json'
                )
                
                logger.info(f"💾 Guardado en S3: {key} ({len(msgs)} mensajes)")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error guardando en S3: {e}")
            return False
    
    def _save_to_dynamodb(self, messages: List[Dict]) -> bool:
        """
        Guarda batch de mensajes en DynamoDB
        
        Args:
            messages: Lista de mensajes
            
        Returns:
            True si éxito, False si falla
        """
        try:
            # Usar batch_writer para escrituras eficientes
            with self.table.batch_writer() as batch:
                for msg in messages:
                    # Convertir timestamp ISO a Unix timestamp para sort key
                    ts = datetime.fromisoformat(msg['timestamp'].replace('Z', '+00:00'))
                    unix_ts = int(ts.timestamp())
                    
                    item = {
                        'user_id': msg['user_id'],
                        'timestamp': unix_ts,
                        'food_id': msg['food_id'],
                        'label': msg['label'],
                        'confidence': msg['confidence'],
                        'calories': msg['calories_est'],
                        'bbox': msg['bbox_str'],
                        'image_s3_key': msg['image_url'],
                        'processed_at': msg['processed_at']
                    }
                    
                    batch.put_item(Item=item)
            
            logger.info(f"💾 Guardado en DynamoDB: {len(messages)} items")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error guardando en DynamoDB: {e}")
            return False
    
    def _process_batch(self, messages: List[Dict]) -> bool:
        """
        Procesa un batch de mensajes
        
        Args:
            messages: Lista de mensajes
            
        Returns:
            True si procesado exitosamente, False si falla
        """
        # Validar y transformar mensajes
        valid_messages = []
        
        for msg in messages:
            if self._validate_message(msg):
                transformed = self._transform_message(msg)
                valid_messages.append(transformed)
            else:
                self.stats['messages_failed'] += 1
        
        if not valid_messages:
            logger.warning("⚠️  No hay mensajes válidos en el batch")
            return False
        
        # Persistir
        success = True
        
        if self.enable_s3:
            if not self._save_to_s3(valid_messages):
                success = False
        
        if self.enable_dynamodb:
            if not self._save_to_dynamodb(valid_messages):
                success = False
        
        # Actualizar estadísticas
        if success:
            self.stats['messages_processed'] += len(valid_messages)
            self.stats['batches_processed'] += 1

            # Emitir métricas a CloudWatch (no crítico)
            try:
                if self.cloudwatch:
                    namespace = 'NutriVision'
                    metric_data = [
                        {
                            'MetricName': 'MessagesProcessed',
                            'Dimensions': [{'Name': 'Service', 'Value': 'KafkaConsumer'}],
                            'Unit': 'Count',
                            'Value': len(valid_messages)
                        },
                        {
                            'MetricName': 'BatchesProcessed',
                            'Dimensions': [{'Name': 'Service', 'Value': 'KafkaConsumer'}],
                            'Unit': 'Count',
                            'Value': 1
                        }
                    ]

                    self.cloudwatch.put_metric_data(
                        Namespace=namespace,
                        MetricData=metric_data
                    )
            except Exception as e:
                logger.debug(f"⚠️  CloudWatch metrics emit failed: {e}")
        
        return success
    
    def consume(self):
        """
        Loop principal de consumo
        
        Consume mensajes continuamente y los procesa en micro-batches
        """
        logger.info(f"🚀 Iniciando consumo del topic '{self.topic}'...")
        logger.info(f"📦 Batch size: {self.batch_size}")
        
        batch = []
        last_commit_time = time.time()
        commit_interval = 5  # Commit cada 5 segundos
        
        try:
            for message in self.consumer:
                if not self.running:
                    break
                
                # Añadir mensaje al batch
                batch.append(message.value)
                
                # Procesar cuando se llena el batch
                if len(batch) >= self.batch_size:
                    logger.info(f"📦 Procesando batch de {len(batch)} mensajes...")
                    
                    if self._process_batch(batch):
                        # Commit manual solo si el procesamiento fue exitoso
                        self.consumer.commit()
                        logger.info("✅ Batch procesado y commiteado")
                    else:
                        logger.error("❌ Error procesando batch, NO se hace commit")
                    
                    batch = []
                    last_commit_time = time.time()
                
                # Commit periódico (para batches pequeños)
                elif time.time() - last_commit_time > commit_interval and batch:
                    logger.info(f"📦 Procesando batch parcial de {len(batch)} mensajes...")
                    
                    if self._process_batch(batch):
                        self.consumer.commit()
                        logger.info("✅ Batch parcial procesado y commiteado")
                    
                    batch = []
                    last_commit_time = time.time()
        
        except KafkaError as e:
            logger.error(f"❌ Error de Kafka: {e}")
        
        finally:
            # Procesar mensajes restantes
            if batch:
                logger.info(f"📦 Procesando batch final de {len(batch)} mensajes...")
                self._process_batch(batch)
                self.consumer.commit()
            
            self._print_stats()
            self.close()
    
    def _print_stats(self):
        """Imprime estadísticas de procesamiento"""
        elapsed = time.time() - self.stats['start_time']
        
        print("\n" + "="*60)
        print("📊 ESTADÍSTICAS DE PROCESAMIENTO")
        print("="*60)
        print(f"Mensajes procesados:  {self.stats['messages_processed']}")
        print(f"Mensajes fallidos:    {self.stats['messages_failed']}")
        print(f"Batches procesados:   {self.stats['batches_processed']}")
        print(f"Tiempo de ejecución:  {elapsed:.2f}s")
        
        if elapsed > 0:
            rate = self.stats['messages_processed'] / elapsed
            print(f"Tasa de procesamiento: {rate:.2f} msgs/s")
        
        print("="*60 + "\n")
    
    def close(self):
        """Cierra la conexión con Kafka"""
        logger.info("🔌 Cerrando consumer...")
        self.consumer.close()
        logger.info("✅ Consumer cerrado")


def main():
    """Función principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description='NutriVision Kafka Consumer')
    parser.add_argument('--kafka-servers', type=str, default='localhost:9092',
                       help='Kafka bootstrap servers (comma-separated)')
    parser.add_argument('--group-id', type=str, default='nutrivision-consumer-group',
                       help='Consumer group ID')
    parser.add_argument('--batch-size', type=int, default=10,
                       help='Batch size para procesamiento')
    parser.add_argument('--no-s3', action='store_true',
                       help='Deshabilitar persistencia en S3')
    parser.add_argument('--no-dynamodb', action='store_true',
                       help='Deshabilitar persistencia en DynamoDB')
    
    args = parser.parse_args()
    
    # Parsear servers
    servers = args.kafka_servers.split(',')
    
    # Crear consumer
    consumer = FoodDetectionConsumer(
        bootstrap_servers=servers,
        topic='food_detections_raw',
        group_id=args.group_id,
        batch_size=args.batch_size,
        enable_s3=not args.no_s3,
        enable_dynamodb=not args.no_dynamodb
    )
    
    # Iniciar consumo
    consumer.consume()


if __name__ == "__main__":
    main()