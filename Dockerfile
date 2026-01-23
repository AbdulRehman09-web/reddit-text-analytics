FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project
COPY . .

# Expose port (Render will provide $PORT)
EXPOSE $PORT

# Run Gunicorn
CMD ["sh", "-c", "gunicorn flask_app.app:app --bind 0.0.0.0:$PORT --workers 1"]
