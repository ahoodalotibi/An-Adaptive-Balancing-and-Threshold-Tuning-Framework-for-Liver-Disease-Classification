#!/bin/sh
set -e
# 1. create / upgrade the database schema
alembic upgrade head
# 2. first admin from .env (only if none exists) + register/activate the built-in model
python -m db.bootstrap
# 3. start the app
exec streamlit run app/main.py \
  --server.address=0.0.0.0 --server.port=8501 \
  --server.headless=true --browser.gatherUsageStats=false
