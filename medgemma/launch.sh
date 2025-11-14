#!/bin/bash

# This script will launch the Docker container in interactive mode and mount the current directory

# Define the image name (this should match the name used in your build.sh)
IMAGE_NAME="medgemma-image"

# Run the Docker container in interactive mode, mounting the current directory
echo "Launching the Docker container: $IMAGE_NAME in interactive mode..."
docker run -it --gpus all --shm-size=8g -v "$(pwd)":/app -v /mnt/workspace:/mnt/workspace $IMAGE_NAME /bin/bash

# Check if the container is running successfully
if [ $? -eq 0 ]; then
    echo "Docker container launched successfully!"
else
    echo "Failed to launch the Docker container!"
    exit 1
fi
