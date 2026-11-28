.PHONY: install data report web serve site app notebooks test lint

install:      ## install the package with the app and dev extras
	pip install -e ".[app,dev]"

data:         ## download and verify MovieLens 1M into data/raw
	python -m movierec download

report:       ## run the full study: every figure, table and number in reports/ (about 8 minutes)
	python -m movierec report

web:          ## export the trained models for the browser demo (needs `make report`)
	python -m movierec export-web

serve:        ## open the browser demo on http://127.0.0.1:8000/local.html
	python -m movierec serve-web

site:         ## write the browser demo as a static site in site/ (deploy: npx vercel deploy site --prod)
	python -m movierec build-site

app:          ## start the Streamlit app
	streamlit run app/streamlit_app.py

notebooks:    ## re-execute the notebooks in place
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	pytest

lint:
	ruff check src tests app
	ruff format --check src tests app
