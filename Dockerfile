# Use a Python base image that includes common build tools
FROM python:3.9-slim-buster

# Set environment variables for non-interactive apt-get
ENV DEBIAN_FRONTEND=noninteractive

# Install ffmpeg and other necessary system dependencies
# ffmpeg is crucial for yt-dlp and pydub to handle audio
# git is needed for some pip packages if they pull from git directly (though not strictly for these)
# build-essential is often useful for compiling certain Python packages with C extensions
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install Python dependencies
# Use --no-cache-dir for smaller image size
# Install torch with CPU-only to avoid GPU dependencies
RUN pip install --no-cache-dir -r requirements.txt \
    -f https://download.pytorch.org/whl/torch_stable.html

# Copy the application code
COPY . .

# Expose the port the app runs on
EXPOSE 8000

# Command to run the FastAPI application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]