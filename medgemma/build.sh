#!/bin/bash

# This script will build a Docker image from the Dockerfile

# Define the image name (you can change this to whatever you prefer)
IMAGE_NAME="medgemma-image"

# Step 1: Build the Docker image
echo "Building the Docker image: $IMAGE_NAME..."
docker build -t $IMAGE_NAME .

# Check if the build was successful
if [ $? -eq 0 ]; then
    echo "Docker image $IMAGE_NAME built successfully!"
else
    echo "Docker image build failed!"
    exit 1
fi
