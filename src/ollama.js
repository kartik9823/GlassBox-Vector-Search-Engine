/**
 * Ollama REST API client and text chunker.
 */

export function chunkText(text, chunkWords = 250, overlapWords = 30) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  if (words.length <= chunkWords) return [text];

  const chunks = [];
  const step = chunkWords - overlapWords;
  for (let i = 0; i < words.length; i += step) {
    const end = Math.min(i + chunkWords, words.length);
    chunks.push(words.slice(i, end).join(' '));
    if (end === words.length) break;
  }
  return chunks;
}

export class OllamaClient {
  constructor(host = '127.0.0.1', port = 11434) {
    this.baseUrl = `http://${host}:${port}`;
    this.embedModel = 'nomic-embed-text';
    this.genModel = 'llama3.2';
  }

  async isAvailable() {
    try {
      const res = await fetch(`${this.baseUrl}/api/tags`, {
        signal: AbortSignal.timeout(2000),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  async embed(text) {
    try {
      const res = await fetch(`${this.baseUrl}/api/embeddings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: this.embedModel, prompt: text }),
        signal: AbortSignal.timeout(30000),
      });
      if (!res.ok) return [];
      const data = await res.json();
      return Array.isArray(data.embedding) ? data.embedding : [];
    } catch {
      return [];
    }
  }

  async generate(prompt) {
    try {
      const res = await fetch(`${this.baseUrl}/api/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: this.genModel,
          prompt,
          stream: false,
        }),
        signal: AbortSignal.timeout(180000),
      });
      if (!res.ok) return 'ERROR: Ollama unavailable. Run: ollama serve';
      const data = await res.json();
      return data.response ?? '';
    } catch {
      return 'ERROR: Ollama unavailable. Run: ollama serve';
    }
  }
}
