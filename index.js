const express = require('express');
const cors = require('cors');
const { pipeline, RawImage } = require('@xenova/transformers');

const app = express();
const port = process.env.PORT || 3002;

app.use(cors());
app.use(express.json({ limit: '50mb' }));

let clipExtractor = null;
let isInitializing = false;

// Initialize CLIP model (lazy loading)
async function initClip() {
  if (clipExtractor) return clipExtractor;
  
  if (isInitializing) {
    while (isInitializing) {
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    return clipExtractor;
  }
  
  try {
    isInitializing = true;
    console.log('🔄 Loading CLIP model...');
    
    clipExtractor = await pipeline('image-feature-extraction', 'Xenova/clip-vit-base-patch32', {
      quantized: true,
    });
    
    console.log('✅ CLIP model loaded successfully');
    return clipExtractor;
  } catch (error) {
    console.error('❌ Failed to load CLIP model:', error);
    throw error;
  } finally {
    isInitializing = false;
  }
}

// Convert base64 to Blob
function dataUrlToBlob(dataUrl) {
  if (!dataUrl.startsWith('data:')) {
    dataUrl = `data:image/png;base64,${dataUrl}`;
  }
  const parts = dataUrl.split(',');
  const mime = parts[0].match(/:(.*?);/)?.[1] || '';
  const bstr = atob(parts[1]);
  let n = bstr.length;
  const u8arr = new Uint8Array(n);
  while (n--) {
    u8arr[n] = bstr.charCodeAt(n);
  }
  return new Blob([u8arr], { type: mime });
}

// Health check
app.get('/health', (req, res) => {
  res.json({ 
    status: 'ok', 
    modelLoaded: clipExtractor !== null,
    timestamp: new Date().toISOString() 
  });
});

// Generate embedding endpoint
app.post('/embed', async (req, res) => {
  try {
    const { imageBase64 } = req.body;
    
    if (!imageBase64) {
      return res.status(400).json({ error: 'imageBase64 is required' });
    }

    // Initialize CLIP if not already loaded
    if (!clipExtractor) {
      await initClip();
    }

    // Convert base64 to image
    const blob = dataUrlToBlob(imageBase64);
    const image = await RawImage.fromBlob(blob);

    // Generate embedding
    const embedding = await clipExtractor(image, { pooling: 'mean', normalize: true });
    const embeddingArray = Array.from(embedding.data);

    res.json({ 
      embedding: embeddingArray,
      dimension: embeddingArray.length 
    });
  } catch (error) {
    console.error('Embedding error:', error);
    res.status(500).json({ error: error.message });
  }
});

// Compute similarity endpoint (optional - can do this on main backend too)
app.post('/similarity', async (req, res) => {
  try {
    const { embedding1, embedding2 } = req.body;
    
    if (!embedding1 || !embedding2) {
      return res.status(400).json({ error: 'Both embeddings are required' });
    }

    // Cosine similarity
    let dotProduct = 0;
    let norm1 = 0;
    let norm2 = 0;

    for (let i = 0; i < embedding1.length; i++) {
      dotProduct += embedding1[i] * embedding2[i];
      norm1 += embedding1[i] * embedding1[i];
      norm2 += embedding2[i] * embedding2[i];
    }

    const similarity = dotProduct / (Math.sqrt(norm1) * Math.sqrt(norm2));
    
    res.json({ similarity });
  } catch (error) {
    console.error('Similarity error:', error);
    res.status(500).json({ error: error.message });
  }
});

app.listen(port, '0.0.0.0', () => {
  console.log(`🚀 CLIP Service running on port ${port}`);
  console.log(`📝 Environment: ${process.env.NODE_ENV || 'development'}`);
});
