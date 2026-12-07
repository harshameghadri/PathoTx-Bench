FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    libblas-dev liblapack-dev gfortran pkg-config \
    python3-dev python3-pip python3-venv python-is-python3 \
    openslide-tools libopenslide0 \
    libgl1 libglib2.0-0 \
    libvips-tools \
    git wget curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/
RUN python3 -m pip install --upgrade pip "setuptools>=61.0" wheel
RUN pip3 install -r /tmp/requirements.txt

WORKDIR /workspace
COPY . /workspace
RUN pip3 install --no-deps --no-build-isolation /workspace

CMD ["bash"]