.PHONY: help build start stop logs test clean dbt-run dbt-test ml-train

# Default target
help:
	@echo "Financial Data Pipeline Commands:"
	@echo ""
	@echo "  build      Build Docker images"
	@echo "  start      Start all services"
	@echo "  stop       Stop all services"
	@echo "  logs       Show service logs"
	@echo "  test       Run tests"
	@echo "  clean      Clean up containers and volumes"
	@echo "  dbt-run    Run dbt transformations"
	@echo "  dbt-test   Run dbt tests"
	@echo "  ml-train   Train ML models"
	@echo "  data-gen   Generate sample data"
	@echo "  drift      Check for data drift"

# Build Docker images
build:
	docker-compose build

# Start all services
start:
	docker-compose up -d
	@echo "Services starting... Wait 2-3 minutes for full initialization"
	@echo "Airflow: http://localhost:8080 (admin/admin)"
	@echo "MLflow: http://localhost:5000"

# Stop all services
stop:
	docker-compose down

# Show logs
logs:
	docker-compose logs -f

# Generate sample data
data-gen:
	docker-compose exec airflow python /opt/airflow/scripts/sample_data_generator.py

# Run dbt transformations
dbt-run:
	docker-compose exec dbt dbt run --profiles-dir .

# Run dbt tests
dbt-test:
	docker-compose exec dbt dbt test --profiles-dir .

# Train ML models
ml-train:
	docker-compose exec airflow python /opt/airflow/ml/ml_models.py

# Check for drift
drift:
	docker-compose exec airflow python /opt/airflow/ml/drift_detection.py

# Run tests
test:
	@echo "Running Python tests..."
	docker-compose exec airflow pytest tests/ -v
	@echo "Running dbt tests..."
	docker-compose exec dbt dbt test --profiles-dir .

# Clean up everything
clean:
	docker-compose down -v
	docker system prune -f
	@echo "All containers, volumes, and images cleaned"

# Full pipeline run
pipeline: start data-gen dbt-run ml-train drift
	@echo "Full pipeline completed!"

# Development setup
dev-setup:
	cp .env.example .env
	pip install -r requirements.txt
	@echo "Development environment setup complete"
	@echo "Edit .env file with your configuration"

# Production deployment
deploy:
	@echo "Deploying to production..."
	docker-compose -f docker-compose.prod.yml up -d
	@echo "Production deployment complete"

# Database reset
reset-db:
	docker-compose down postgres
	docker volume rm e2e_data_pipeline_postgres_data
	docker-compose up -d postgres
	@echo "Database reset complete"

# Backup data
backup:
	docker-compose exec postgres pg_dump -U airflow financial_data > backup_$(shell date +%Y%m%d_%H%M%S).sql
	@echo "Database backup completed"

# Restore data
restore:
	@echo "Usage: make restore BACKUP_FILE=backup_file.sql"
	docker-compose exec -T postgres psql -U airflow financial_data < $(BACKUP_FILE)
	@echo "Database restore completed"

# Show service status
status:
	docker-compose ps
	@echo ""
	@echo "Service URLs:"
	@echo "  Airflow: http://localhost:8080"
	@echo "  MLflow:  http://localhost:5000"
	@echo "  PostgreSQL: localhost:5432"
