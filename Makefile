.PHONY: install data train evaluate report all clean

PYTHON = python
SRC = src

install:
	pip install -r requirements.txt

data:
	$(PYTHON) -m $(SRC).data
	$(PYTHON) -m $(SRC).features

train:
	$(PYTHON) -m $(SRC).models

evaluate:
	$(PYTHON) -m $(SRC).evaluate
	$(PYTHON) -m $(SRC).fairness

report:
	jupyter nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb
	jupyter nbconvert --execute --to notebook --inplace notebooks/02_feature_engineering.ipynb
	jupyter nbconvert --execute --to notebook --inplace notebooks/03_models.ipynb
	jupyter nbconvert --execute --to notebook --inplace notebooks/04_explainability_shap.ipynb
	jupyter nbconvert --execute --to notebook --inplace notebooks/05_fairness_thin_file.ipynb

all: install data train evaluate report

clean:
	rm -rf data/processed/*.csv
	rm -rf reports/figures/*.png
