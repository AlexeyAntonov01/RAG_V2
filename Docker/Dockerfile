FROM python:3.12-slim

RUN sed -i 's/deb.debian.org/mirror.yandex.ru/g' /etc/apt/sources.list.d/debian.sources

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

#RUN pip install --upgrade pip && \
#    pip install --no-cache-dir --prefer-binary -r requirements.txt && \
#    pip install --no-cache-dir --prefer-binary einops

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install --prefer-binary --extra-index-url https://pytorch.org -r requirements.txt && \
    pip install --prefer-binary einops


COPY . /app

EXPOSE 8000
