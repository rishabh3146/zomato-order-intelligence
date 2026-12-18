FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ZOMATO_LLM_DEVICE=cpu

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None, 'CPU-only PyTorch required'"

COPY . .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
