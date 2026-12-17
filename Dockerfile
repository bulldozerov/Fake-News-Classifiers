FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY reproduce.py .
COPY src/ src/
COPY configs/ configs/
COPY data/raw/ data/raw/
COPY data/processed/ data/processed/
COPY data/revision/ data/revision/
COPY data/sample/ data/sample/
COPY notebooks/ notebooks/

# Reproduce the published benchmark without downloading the full datasets.
CMD ["python", "reproduce.py"]
