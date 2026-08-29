# 1. Use official lightweight Python base image
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy requirements.txt first to leverage Docker layer caching
COPY requirements.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the application script and champion model pipeline artifact
COPY app.py best_model_pipeline.joblib ./

# 6. Default environment port (overridden automatically by Render runtime via $PORT)
ENV PORT=8501

# 7. Expose default port
EXPOSE 8501

# 8. Python-based healthcheck reading dynamic PORT
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request, os; port = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://localhost:{port}/_stcore/health')"

# 9. Start Streamlit application using Render-compatible dynamic $PORT binding
CMD ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
