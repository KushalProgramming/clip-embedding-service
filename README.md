# CLIP Embedding Microservice

Lightweight service for generating CLIP image embeddings.

## API Endpoints

### POST /embed
Generate CLIP embedding for an image.

**Request:**
```json
{
  "imageBase64": "data:image/jpeg;base64,..."
}
```

**Response:**
```json
{
  "embedding": [0.123, 0.456, ...],
  "dimension": 512
}
```

### POST /similarity
Calculate cosine similarity between two embeddings.

**Request:**
```json
{
  "embedding1": [0.123, ...],
  "embedding2": [0.456, ...]
}
```

**Response:**
```json
{
  "similarity": 0.95
}
```

### GET /health
Health check endpoint.

## Deployment

Deploy to Render.com free tier for unlimited usage.
