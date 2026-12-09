FROM python:3.14-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*
COPY app.py races.py forecast.py planner.py index.html demo_model.json ./
USER 65534
EXPOSE 7860
CMD ["python", "-u", "app.py"]
