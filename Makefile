.PHONY: help setup api ui supabase supabase-verify test eval eval-dry eval-model compare-models compare-sampling plots migrate clean status

PY ?= python

help:
	@echo "VideoCtrl-F targets"
	@echo "  make setup          create venv + install backend/requirements.txt"
	@echo "  make supabase       create schema in SUPABASE_DB_URL (or DATABASE_URL)"
	@echo "  make supabase-verify verify the configured database schema"
	@echo "  make api            run FastAPI on :8000"
	@echo "  make ui             run Streamlit on :8501"
	@echo "  make test           run pytest from backend/"
	@echo "  make eval-dry       validate annotations only (no DB/model)"
	@echo "  make eval           full evaluation study"
	@echo "  make plots          regenerate all figures"
	@echo "  make migrate        alembic upgrade head"

setup:
	$(PY) -m venv .venv
	.venv/Scripts/python -m pip install --upgrade pip 2>/dev/null || .venv/bin/python -m pip install --upgrade pip
	.venv/Scripts/python -m pip install -r backend/requirements.txt 2>/dev/null || .venv/bin/python -m pip install -r backend/requirements.txt
	mkdir -p backend/data/media backend/data/frames backend/data/clips data/models

supabase:
	$(PY) supabase/setup.py

supabase-verify:
	$(PY) supabase/setup.py --verify

api:
	cd backend && $(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	$(PY) -m streamlit run streamlit_app/app.py

test:
	cd backend && $(PY) -m pytest -v

migrate:
	cd backend && $(PY) -m alembic upgrade head

migrate-down:
	cd backend && $(PY) -m alembic downgrade -1

# --- Evaluation ---
eval-dry:
	$(PY) -m experiments.evaluation.evaluate_retrieval \
		--dataset experiments/datasets/evaluation.csv \
		--dry-run

eval:
	$(PY) -m experiments.evaluation.evaluate_retrieval \
		--dataset experiments/datasets/evaluation.csv \
		--model siglip2 \
		--top-k 10 \
		--graph --graph-depth 2 \
		--ablation --depth-sweep --index-metrics \
		--output experiments/results/

plots:
	@for s in recall precision mrr ndcg latency frame_reduction ablation comparison; do \
		echo "--- plot_$$s ---"; \
		$(PY) -m experiments.visualization.plot_$$s || exit 1; \
	done

compare-models:
	$(PY) -m experiments.evaluation.compare_models \
		--dataset experiments/datasets/evaluation.csv \
		--models clip,siglip,siglip2 \
		--top-k 10 \
		--output experiments/results/

eval-model:
	$(PY) -m experiments.evaluation.evaluate_retrieval \
		--dataset experiments/datasets/evaluation.csv \
		--model-comparison experiments/results/model_comparison.json \
		--model-comparison-only \
		--output experiments/results/

compare-sampling:
	$(PY) -m experiments.evaluation.compare_sampling \
		--video backend/data/media/ff39e300-0788-450d-8100-1ab38c060409.mp4 \
		--dataset experiments/datasets/evaluation.csv \
		--compare-to-disk \
		--output experiments/results/

status:
	@echo "Backend : http://localhost:8000"
	@echo "UI      : http://localhost:8501"
	@echo "Docs    : http://localhost:8000/docs"

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf backend/.pytest_cache .pytest_cache
	rm -rf experiments/results/figures
