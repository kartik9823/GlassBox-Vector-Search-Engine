/**
 * VectorDB (16D demo index) and DocumentDB (HNSW over Ollama embeddings).
 */

import { cosine, getDistFn } from './distances.js';
import { BruteForce, KDTree, HNSW } from './indexes.js';

function nowUs() {
  return Number(process.hrtime.bigint() / 1000n);
}

export class VectorDB {
  constructor(dims) {
    this.dims = dims;
    this.store = new Map();
    this.bf = new BruteForce();
    this.kdt = new KDTree(dims);
    this.hnsw = new HNSW(16, 200);
    this.nextId = 1;
  }

  insert(metadata, category, emb, dist) {
    const item = { id: this.nextId++, metadata, category, emb };
    this.store.set(item.id, item);
    this.bf.insert(item);
    this.kdt.insert(item);
    this.hnsw.insert(item, dist);
    return item.id;
  }

  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.bf.remove(id);
    this.hnsw.remove(id);
    this.kdt.rebuild(Array.from(this.store.values()));
    return true;
  }

  search(q, k, metric, algo) {
    const dfn = getDistFn(metric);
    const t0 = nowUs();

    let raw;
    if (algo === 'bruteforce') raw = this.bf.knn(q, k, dfn);
    else if (algo === 'kdtree') raw = this.kdt.knn(q, k, dfn);
    else raw = this.hnsw.knn(q, k, 50, dfn);

    const latencyUs = nowUs() - t0;
    const hits = [];
    for (const { dist, id } of raw) {
      const item = this.store.get(id);
      if (item) {
        hits.push({
          id,
          metadata: item.metadata,
          category: item.category,
          distance: dist,
          embedding: item.emb,
        });
      }
    }
    return { hits, latencyUs, algo, metric };
  }

  benchmark(q, k, metric) {
    const dfn = getDistFn(metric);
    const time = (fn) => {
      const t0 = nowUs();
      fn();
      return nowUs() - t0;
    };
    return {
      bruteforceUs: time(() => this.bf.knn(q, k, dfn)),
      kdtreeUs: time(() => this.kdt.knn(q, k, dfn)),
      hnswUs: time(() => this.hnsw.knn(q, k, 50, dfn)),
      itemCount: this.store.size,
    };
  }

  all() {
    return Array.from(this.store.values());
  }

  hnswInfo() {
    return this.hnsw.getInfo();
  }

  size() {
    return this.store.size;
  }
}

export class DocumentDB {
  constructor() {
    this.store = new Map();
    this.hnsw = new HNSW(16, 200);
    this.bf = new BruteForce();
    this.nextId = 1;
    this.dims = 0;
  }

  insert(title, text, emb) {
    if (this.dims === 0) this.dims = emb.length;
    const item = { id: this.nextId++, title, text, emb };
    this.store.set(item.id, item);
    const vi = { id: item.id, metadata: title, category: 'doc', emb };
    this.hnsw.insert(vi, cosine);
    this.bf.insert(vi);
    return item.id;
  }

  search(q, k, maxDist = 0.7) {
    if (this.store.size === 0) return [];
    const raw =
      this.store.size < 10
        ? this.bf.knn(q, k, cosine)
        : this.hnsw.knn(q, k, 50, cosine);
    const out = [];
    for (const { dist, id } of raw) {
      const doc = this.store.get(id);
      if (doc && dist <= maxDist) {
        out.push({ distance: dist, doc });
      }
    }
    return out;
  }

  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.hnsw.remove(id);
    this.bf.remove(id);
    return true;
  }

  all() {
    return Array.from(this.store.values());
  }

  size() {
    return this.store.size;
  }

  getDims() {
    return this.dims;
  }
}

export function loadDemo(db) {
  const dist = getDistFn('cosine');
  // Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
  const demo = [
    ['Linked List: nodes connected by pointers', 'cs', [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]],
    ['Binary Search Tree: O(log n) search and insert', 'cs', [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]],
    ['Dynamic Programming: memoization overlapping subproblems', 'cs', [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]],
    ['Graph BFS and DFS: breadth and depth first traversal', 'cs', [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]],
    ['Hash Table: O(1) lookup with collision chaining', 'cs', [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]],
    ['Calculus: derivatives integrals and limits', 'math', [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]],
    ['Linear Algebra: matrices eigenvalues eigenvectors', 'math', [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]],
    ['Probability: distributions random variables Bayes theorem', 'math', [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]],
    ['Number Theory: primes modular arithmetic RSA cryptography', 'math', [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]],
    ['Combinatorics: permutations combinations generating functions', 'math', [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]],
    ['Neapolitan Pizza: wood-fired dough San Marzano tomatoes', 'food', [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]],
    ['Sushi: vinegared rice raw fish and nori rolls', 'food', [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]],
    ['Ramen: noodle soup with chashu pork and soft-boiled eggs', 'food', [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]],
    ['Tacos: corn tortillas with carnitas salsa and cilantro', 'food', [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]],
    ['Croissant: laminated pastry with buttery flaky layers', 'food', [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]],
    ['Basketball: fast-paced shooting dribbling slam dunks', 'sports', [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]],
    ['Football: tackles touchdowns field goals and strategy', 'sports', [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]],
    ['Tennis: racket volleys groundstrokes and Wimbledon serves', 'sports', [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]],
    ['Chess: openings endgames tactics strategic board game', 'sports', [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]],
    ['Swimming: butterfly freestyle backstroke Olympic competition', 'sports', [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]],
  ];

  for (const [meta, cat, emb] of demo) {
    db.insert(meta, cat, emb, dist);
  }
}
