# For a cloud VM later:  docker build -f trading/deploy/Dockerfile -t trader .
#   docker run -d --restart unless-stopped --env-file trading/deploy/.secrets.env \
#     -v $PWD/trading/state:/app/trading/state -v $PWD/data/cache:/app/data/cache trader
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TZ=America/New_York
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "trading.deploy.main", "daemon", "--config", "trading/deploy/production.yaml"]
