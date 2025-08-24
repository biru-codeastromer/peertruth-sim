PY=python

reproduce:
	$(PY) -m pts.cli reproduce

plot:
	$(PY) -m pts.cli plot

test:
	pytest -q

app:
	streamlit run pts/streamlit_app.py