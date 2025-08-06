# Use Python 3.11 slim as the base image
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Optional: Install system dependencies if needed (e.g., build tools, git)
# RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

# Copy requirements first and install
COPY requirements.txt .

RUN pip install -r requirements.txt

# Copy your project filesdocker run -it --rm my-app-image

COPY . .

WORKDIR /app/source
# Expose Streamlit’s default port
EXPOSE 8501

# Default command: run the Streamlit app (replace "your_app.py" with your script's filename)
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
