FROM apify/actor-python:3.12

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usr/src/app
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchaudio \
    && pip install --no-cache-dir -r requirements.txt

COPY pipeline.py ./pipeline.py
COPY src ./src

CMD ["python3", "-m", "src.main"]
