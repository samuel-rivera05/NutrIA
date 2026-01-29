#!/bin/bash

# ==========================================
# NutriVision - Utility Scripts
# Script de utilidades para gestionar el proyecto
# ==========================================

set -e

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Funciones auxiliares
print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

# ==========================================
# COMANDOS
# ==========================================

# Setup inicial del proyecto
setup() {
    print_info "Iniciando setup del proyecto NutriVision..."
    
    # Crear entorno virtual
    if [ ! -d "venv" ]; then
        print_info "Creando entorno virtual..."
        python3 -m venv venv
        print_success "Entorno virtual creado"
    fi
    
    # Activar entorno
    source venv/bin/activate
    
    # Instalar dependencias
    print_info "Instalando dependencias..."
    pip install --upgrade pip
    pip install -r requirements.txt
    print_success "Dependencias instaladas"
    
    # Crear archivo .env si no existe
    if [ ! -f ".env" ]; then
        print_info "Creando archivo .env..."
        cp .env.example .env
        print_warning "No olvides editar .env con tus configuraciones"
    fi
    
    # Crear directorios necesarios
    mkdir -p logs test_images models data
    
    print_success "Setup completado!"
}

# Iniciar infraestructura con Docker
start_infra() {
    print_info "Iniciando infraestructura Docker..."
    
    cd infrastructure
    docker-compose up -d
    
    print_info "Esperando a que los servicios estén listos..."
    sleep 10
    
    # Verificar estado
    docker-compose ps
    
    print_success "Infraestructura iniciada!"
    print_info "Kafka UI: http://localhost:8090"
    print_info "Airflow: http://localhost:8080 (admin/admin)"
}

# Detener infraestructura
stop_infra() {
    print_info "Deteniendo infraestructura..."
    cd infrastructure
    docker-compose down
    print_success "Infraestructura detenida"
}

# Limpiar volúmenes de Docker
clean_infra() {
    print_warning "Esto eliminará todos los datos de Docker!"
    read -p "¿Estás seguro? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cd infrastructure
        docker-compose down -v
        print_success "Volúmenes limpiados"
    fi
}

# Inicializar recursos AWS en LocalStack
init_aws() {
    print_info "Inicializando recursos AWS en LocalStack..."
    
    # S3 Bucket
    aws --endpoint-url=http://localhost:4566 s3 mb s3://nutrivision-data 2>/dev/null || print_warning "Bucket ya existe"
    
    # DynamoDB Table
    aws --endpoint-url=http://localhost:4566 dynamodb create-table \
        --table-name nutritional_log \
        --attribute-definitions \
            AttributeName=user_id,AttributeType=S \
            AttributeName=timestamp,AttributeType=N \
        --key-schema \
            AttributeName=user_id,KeyType=HASH \
            AttributeName=timestamp,KeyType=RANGE \
        --billing-mode PAY_PER_REQUEST 2>/dev/null || print_warning "Tabla ya existe"
    
    print_success "Recursos AWS inicializados"
}

# Ejecutar tests
run_tests() {
    print_info "Ejecutando tests..."
    source venv/bin/activate
    pytest tests/ -v --cov=src --cov-report=html
    print_success "Tests completados"
    print_info "Reporte de cobertura: htmlcov/index.html"
}

# Descargar modelo YOLO
download_model() {
    print_info "Descargando modelo YOLOv8..."
    
    if [ ! -f "models/yolov8n.pt" ]; then
        wget -P models/ https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
        print_success "Modelo descargado: models/yolov8n.pt"
    else
        print_info "Modelo ya existe"
    fi
}

# Iniciar Producer
start_producer() {
    print_info "Iniciando Kafka Producer..."
    source venv/bin/activate
    cd src/streaming
    
    if [ $# -eq 0 ]; then
        print_error "Uso: ./scripts.sh start-producer <imagen>"
        exit 1
    fi
    
    python producer.py --image "$1" --visualize
}

# Iniciar Consumer
start_consumer() {
    print_info "Iniciando Kafka Consumer..."
    source venv/bin/activate
    cd src/streaming
    python consumer.py
}

# Iniciar API
start_api() {
    print_info "Iniciando API..."
    source venv/bin/activate
    cd src/api
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
}

# Linting y formateo
lint() {
    print_info "Ejecutando linters..."
    source venv/bin/activate
    
    # Black
    print_info "Formateando con black..."
    black src/ tests/
    
    # Flake8
    print_info "Verificando con flake8..."
    flake8 src/ tests/ --max-line-length=100
    
    # MyPy
    print_info "Verificando tipos con mypy..."
    mypy src/
    
    print_success "Linting completado"
}

# Logs de un servicio
logs() {
    if [ $# -eq 0 ]; then
        print_error "Uso: ./scripts.sh logs <servicio>"
        print_info "Servicios disponibles: kafka, airflow-webserver, airflow-scheduler, postgres, localstack"
        exit 1
    fi
    
    cd infrastructure
    docker-compose logs -f "nutrivision-$1"
}

# Status de servicios
status() {
    print_info "Estado de servicios Docker:"
    cd infrastructure
    docker-compose ps
    
    print_info "\nEndpoints disponibles:"
    echo "  🌐 API:         http://localhost:8000"
    echo "  📚 API Docs:    http://localhost:8000/docs"
    echo "  📊 Kafka UI:    http://localhost:8090"
    echo "  🔄 Airflow:     http://localhost:8080"
    echo "  ☁️  LocalStack:  http://localhost:4566"
}

# Backup de datos
backup() {
    print_info "Creando backup..."
    
    BACKUP_DIR="backups/$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$BACKUP_DIR"
    
    # Exportar datos de DynamoDB
    print_info "Exportando DynamoDB..."
    aws --endpoint-url=http://localhost:4566 dynamodb scan \
        --table-name nutritional_log \
        --output json > "$BACKUP_DIR/dynamodb_export.json"
    
    # Sincronizar S3
    print_info "Sincronizando S3..."
    aws --endpoint-url=http://localhost:4566 s3 sync \
        s3://nutrivision-data "$BACKUP_DIR/s3_data/"
    
    print_success "Backup completado en: $BACKUP_DIR"
}

# Deploy a producción (requiere Terraform)
deploy() {
    print_warning "Desplegando a AWS..."
    
    cd infrastructure/terraform
    terraform init
    terraform plan -out=tfplan
    
    read -p "¿Continuar con el deploy? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        terraform apply tfplan
        print_success "Deploy completado"
    fi
}

# Ayuda
help() {
    cat << EOF
🍎 NutriVision - Script de Utilidades

Uso: ./scripts.sh <comando> [argumentos]

Comandos disponibles:

  setup                 - Setup inicial del proyecto
  start-infra          - Iniciar infraestructura Docker
  stop-infra           - Detener infraestructura
  clean-infra          - Limpiar volúmenes Docker
  init-aws             - Inicializar recursos AWS (LocalStack)
  
  start-producer <img> - Iniciar Kafka Producer con imagen
  start-consumer       - Iniciar Kafka Consumer
  start-api            - Iniciar API REST
  
  download-model       - Descargar modelo YOLO
  run-tests            - Ejecutar tests
  lint                 - Formatear y verificar código
  
  logs <servicio>      - Ver logs de un servicio
  status               - Ver estado de servicios
  backup               - Crear backup de datos
  deploy               - Deploy a producción (AWS)
  
  help                 - Mostrar esta ayuda

Ejemplos:

  ./scripts.sh setup
  ./scripts.sh start-infra
  ./scripts.sh init-aws
  ./scripts.sh start-producer test_images/apple.jpg
  ./scripts.sh logs kafka
  ./scripts.sh status

EOF
}

# ==========================================
# MAIN
# ==========================================

case "$1" in
    setup)
        setup
        ;;
    start-infra)
        start_infra
        ;;
    stop-infra)
        stop_infra
        ;;
    clean-infra)
        clean_infra
        ;;
    init-aws)
        init_aws
        ;;
    start-producer)
        start_producer "$2"
        ;;
    start-consumer)
        start_consumer
        ;;
    start-api)
        start_api
        ;;
    download-model)
        download_model
        ;;
    run-tests)
        run_tests
        ;;
    lint)
        lint
        ;;
    logs)
        logs "$2"
        ;;
    status)
        status
        ;;
    backup)
        backup
        ;;
    deploy)
        deploy
        ;;
    help|--help|-h)
        help
        ;;
    *)
        print_error "Comando desconocido: $1"
        echo ""
        help
        exit 1
        ;;
esac