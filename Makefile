
# Makefile for the Customer Churn Prediction project

# Variables
PYTHON = venv/Scripts/python
PIP = venv/Scripts/pip

# Targets
.PHONY: all install data train clv interpret run clean

all: install data train clv interpret run

install:
	@echo "Creating virtual environment and installing dependencies..."
	python -m venv venv
	$(PIP) install -r requirements.txt

data:
	@echo "Running data preparation..."
	$(PYTHON) src/data_prep.py

train:
	@echo "Training models..."
	$(PYTHON) src/train_models.py

clv:
	@echo "Running CLV analysis..."
	$(PYTHON) src/clv_analysis.py

interpret:
	@echo "Generating model interpretability plots..."
	$(PYTHON) src/interpretability.py

run:
	@echo "Running the application..."
	$(PYTHON) -m streamlit run app.py

clean:
	@echo "Cleaning up..."
	rm -rf venv
	rm -f reports/images/clv_churn_rate.png reports/images/random_forest_shap_summary.png reports/images/xgboost_shap_summary.png
	rmdir /s /q reports
	rm -rf data/processed/*

