# Use the official NVIDIA CUDA base image with a specific version of CUDA
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

# Set environment variables to prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Set CUDA environment variables
ENV CMAKE_PREFIX_PATH=/usr/local/cuda
ENV CUDA_HOME=/usr/local/cuda

# Install Python 3.9, git, curl, build tools, and other necessary packages in one step
# Install system packages
RUN apt-get update && \
    apt-get install -y \
    wget \
    curl \
    git \
    build-essential \
    cmake \
    libopenblas-dev \
    libomp-dev \
    python3 \
    python3-pip \
    python3-dev && \
    rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y libgl1-mesa-glx

RUN apt-get install -y libglib2.0-0 libsm6 libxrender1 libxext6


# Set the working directory in the container
WORKDIR /app

# Copy only the requirements.txt file into the container
COPY requirements.txt /app/

# Install other Python dependencies
RUN pip install --no-cache-dir packaging
RUN pip install -r requirements.txt

RUN pip install --upgrade transformers
