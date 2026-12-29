import express from 'express';
import cors from 'cors';
import path from 'path';
import { fileURLToPath } from 'url';
import { getDistFn } from './src/distances.js';
import { VectorDB, DocumentDB, loadDemo } from './src/databases.js';
import { OllamaClient, chunkText } from './src/ollama.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DIMS = 16;
const PORT = process.env.PORT || 8080;

const db = new VectorDB(DIMS);
const docDB = new DocumentDB();
const ollama = new OllamaClient();

loadDemo(db);

function parseVec(str) {
  if (!str) return [];
  return str
    .split(',')
    .map((s) => Number.parseFloat(s.trim()))
    .filter((n) => !Number.isNaN(n));
}

const app = express();
app.use(cors());
app.use(express.json({ limit: '10mb' }));

// ── DEMO VECTOR ENDPOINTS ─────────────────────────────────────────

app.get('/search', (req, res) => {
  const q = parseVec(req.query.v);
  if (q.length !== DIMS) {
    return res.json({ error: `need ${DIMS}D vector` });
  }
  const k = Number.parseInt(req.query.k, 10) || 5;
  const metric = req.query.metric || 'cosine';
  const algo = req.query.algo || 'hnsw';

  const out = db.search(q, k, metric, algo);
  res.json({
    results: out.hits,
    latencyUs: out.latencyUs,
    algo: out.algo,
    metric: out.metric,
  });
});

app.post('/insert', (req, res) => {
  const { metadata, category, embedding } = req.body || {};
  if (
    typeof metadata !== 'string' ||
    !metadata ||
    !Array.isArray(embedding) ||
    embedding.length !== DIMS
  ) {
    return res.json({ error: 'invalid body' });
  }
  const id = db.insert(metadata, category || '', embedding, getDistFn('cosine'));
  res.json({ id });
});

app.delete('/delete/:id', (req, res) => {
  const id = Number.parseInt(req.params.id, 10);
  const ok = db.remove(id);
  res.json({ ok });
});

app.get('/items', (_req, res) => {
  res.json(
    db.all().map((v) => ({
      id: v.id,
      metadata: v.metadata,
      category: v.category,
      embedding: v.emb,
    }))
  );
});

app.get('/benchmark', (req, res) => {
  const q = parseVec(req.query.v);
  if (q.length !== DIMS) {
    return res.json({ error: `need ${DIMS}D vector` });
  }
  const k = Number.parseInt(req.query.k, 10) || 5;
  const metric = req.query.metric || 'cosine';
  res.json(db.benchmark(q, k, metric));
});

app.get('/hnsw-info', (_req, res) => {
  res.json(db.hnswInfo());
});

// ── DOCUMENT + RAG ENDPOINTS ──────────────────────────────────────

app.post('/doc/insert', async (req, res) => {
  const { title, text } = req.body || {};
  if (!title || !text) {
    return res.json({ error: 'need title and text' });
  }

  const chunks = chunkText(text, 250, 30);
  const ids = [];

  for (let i = 0; i < chunks.length; i++) {
    const emb = await ollama.embed(chunks[i]);
    if (emb.length === 0) {
      return res.json({
        error:
          'Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2',
      });
    }
    const chunkTitle =
      chunks.length > 1 ? `${title} [${i + 1}/${chunks.length}]` : title;
    ids.push(docDB.insert(chunkTitle, chunks[i], emb));
  }

  res.json({ ids, chunks: chunks.length, dims: docDB.getDims() });
});

app.delete('/doc/delete/:id', (req, res) => {
  const id = Number.parseInt(req.params.id, 10);
  const ok = docDB.remove(id);
  res.json({ ok });
});

app.get('/doc/list', (_req, res) => {
  const docs = docDB.all().map((d) => {
    const preview = d.text.length > 120 ? `${d.text.slice(0, 120)}…` : d.text;
    const words = d.text.trim() ? d.text.trim().split(/\s+/).length : 0;
    return { id: d.id, title: d.title, preview, words };
  });
  res.json(docs);
});

app.post('/doc/search', async (req, res) => {
  const { question, k = 3 } = req.body || {};
  if (!question) {
    return res.json({ error: 'need question' });
  }

  const qEmb = await ollama.embed(question);
  if (qEmb.length === 0) {
    return res.json({ error: 'Ollama unavailable' });
  }

  const hits = docDB.search(qEmb, k);
  res.json({
    contexts: hits.map((h) => ({
      id: h.doc.id,
      title: h.doc.title,
      distance: Number(h.distance.toFixed(4)),
    })),
  });
});

app.post('/doc/ask', async (req, res) => {
  const { question, k = 3 } = req.body || {};
  if (!question) {
    return res.json({ error: 'need question' });
  }

  const qEmb = await ollama.embed(question);
  if (qEmb.length === 0) {
    return res.json({ error: 'Ollama unavailable' });
  }

  const hits = docDB.search(qEmb, k);
  const ctx = hits
    .map((h, i) => `[${i + 1}] ${h.doc.title}:\n${h.doc.text}\n\n`)
    .join('');

  const prompt =
    "You are a helpful assistant. Answer the user's question directly. " +
    'Use the provided context if it contains relevant information. ' +
    "If it doesn't, just use your own general knowledge. " +
    "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. " +
    'Just answer the question naturally.\n\n' +
    `Context:\n${ctx}` +
    `Question: ${question}\n\n` +
    'Answer:';

  const answer = await ollama.generate(prompt);
  res.json({
    answer,
    model: ollama.genModel,
    contexts: hits.map((h) => ({
      id: h.doc.id,
      title: h.doc.title,
      text: h.doc.text,
      distance: Number(h.distance.toFixed(4)),
    })),
    docCount: docDB.size(),
  });
});

app.get('/status', async (_req, res) => {
  const ollamaAvailable = await ollama.isAvailable();
  res.json({
    ollamaAvailable,
    embedModel: ollama.embedModel,
    genModel: ollama.genModel,
    docCount: docDB.size(),
    docDims: docDB.getDims(),
    demoDims: DIMS,
    demoCount: db.size(),
  });
});

app.get('/stats', (_req, res) => {
  res.json({
    count: db.size(),
    dims: DIMS,
    algorithms: ['bruteforce', 'kdtree', 'hnsw'],
    metrics: ['euclidean', 'cosine', 'manhattan'],
  });
});

app.get('/', (_req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

app.listen(PORT, '0.0.0.0', async () => {
  const ollamaUp = await ollama.isAvailable();
  console.log('=== GlassBox Vector Search Engine ===');
  console.log(`http://localhost:${PORT}`);
  console.log(`${db.size()} demo vectors | ${DIMS} dims | HNSW+KD-Tree+BruteForce`);
  console.log(`Ollama: ${ollamaUp ? 'ONLINE' : 'OFFLINE (install from ollama.com)'}`);
  if (ollamaUp) {
    console.log(`  embed model: ${ollama.embedModel}  gen model: ${ollama.genModel}`);
  }
});
