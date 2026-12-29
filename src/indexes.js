/**
 * Search index implementations: BruteForce, KDTree, and HNSW.
 */

export class BruteForce {
  constructor() {
    this.items = [];
  }

  insert(v) {
    this.items.push(v);
  }

  knn(q, k, dist) {
    const r = this.items.map((v) => ({ dist: dist(q, v.emb), id: v.id }));
    r.sort((a, b) => a.dist - b.dist || a.id - b.id);
    return r.slice(0, k);
  }

  remove(id) {
    this.items = this.items.filter((v) => v.id !== id);
  }
}

class KDNode {
  constructor(item) {
    this.item = item;
    this.left = null;
    this.right = null;
  }
}

export class KDTree {
  constructor(dims) {
    this.root = null;
    this.dims = dims;
  }

  _ins(node, v, depth) {
    if (!node) return new KDNode(v);
    const ax = depth % this.dims;
    if (v.emb[ax] < node.item.emb[ax]) {
      node.left = this._ins(node.left, v, depth + 1);
    } else {
      node.right = this._ins(node.right, v, depth + 1);
    }
    return node;
  }

  insert(v) {
    this.root = this._ins(this.root, v, 0);
  }

  _knn(node, q, k, depth, dist, heap) {
    if (!node) return;
    const dn = dist(q, node.item.emb);
    if (heap.length < k || dn < heap[0].dist) {
      heap.push({ dist: dn, id: node.item.id });
      heap.sort((a, b) => b.dist - a.dist); // max-heap by dist
      if (heap.length > k) heap.shift();
    }

    const ax = depth % this.dims;
    const diff = q[ax] - node.item.emb[ax];
    const closer = diff < 0 ? node.left : node.right;
    const farther = diff < 0 ? node.right : node.left;

    this._knn(closer, q, k, depth + 1, dist, heap);
    if (heap.length < k || Math.abs(diff) < heap[0].dist) {
      this._knn(farther, q, k, depth + 1, dist, heap);
    }
  }

  knn(q, k, dist) {
    const heap = [];
    this._knn(this.root, q, k, 0, dist, heap);
    heap.sort((a, b) => a.dist - b.dist || a.id - b.id);
    return heap;
  }

  rebuild(items) {
    this.root = null;
    for (const v of items) this.insert(v);
  }
}

/**
 * Deterministic PRNG (Mulberry32) seeded with 42 to match std::mt19937(42)
 * behavior of reproducible HNSW layer assignment.
 */
function createRng(seed = 42) {
  let a = seed >>> 0;
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class HNSW {
  constructor(m = 16, efBuild = 200) {
    this.G = new Map();
    this.M = m;
    this.M0 = 2 * m;
    this.efBuild = efBuild;
    this.mL = 1.0 / Math.log(m);
    this.topLayer = -1;
    this.entryPt = -1;
    this.rng = createRng(42);
  }

  _randLevel() {
    const u = Math.max(this.rng(), 1e-12);
    return Math.floor(-Math.log(u) * this.mL);
  }

  _searchLayer(q, ep, ef, lyr, dist) {
    const vis = new Set([ep]);
    const d0 = dist(q, this.G.get(ep).item.emb);
    const cands = [{ dist: d0, id: ep }]; // min-first
    const found = [{ dist: d0, id: ep }]; // max-first at index 0

    while (cands.length > 0) {
      cands.sort((a, b) => a.dist - b.dist);
      const { dist: cd, id: cid } = cands.shift();
      found.sort((a, b) => b.dist - a.dist);
      if (found.length >= ef && cd > found[0].dist) break;

      const node = this.G.get(cid);
      if (!node || lyr >= node.nbrs.length) continue;

      for (const nid of node.nbrs[lyr]) {
        if (vis.has(nid) || !this.G.has(nid)) continue;
        vis.add(nid);
        const nd = dist(q, this.G.get(nid).item.emb);
        found.sort((a, b) => b.dist - a.dist);
        if (found.length < ef || nd < found[0].dist) {
          cands.push({ dist: nd, id: nid });
          found.push({ dist: nd, id: nid });
          if (found.length > ef) {
            found.sort((a, b) => b.dist - a.dist);
            found.shift();
          }
        }
      }
    }

    found.sort((a, b) => a.dist - b.dist || a.id - b.id);
    return found;
  }

  _selectNbrs(cands, maxM) {
    return cands.slice(0, maxM).map((c) => c.id);
  }

  insert(item, dist) {
    const id = item.id;
    const lvl = this._randLevel();
    const nbrs = Array.from({ length: lvl + 1 }, () => []);
    this.G.set(id, { item, maxLyr: lvl, nbrs });

    if (this.entryPt === -1) {
      this.entryPt = id;
      this.topLayer = lvl;
      return;
    }

    let ep = this.entryPt;
    for (let lc = this.topLayer; lc > lvl; lc--) {
      const epNode = this.G.get(ep);
      if (epNode && lc < epNode.nbrs.length) {
        const W = this._searchLayer(item.emb, ep, 1, lc, dist);
        if (W.length > 0) ep = W[0].id;
      }
    }

    for (let lc = Math.min(this.topLayer, lvl); lc >= 0; lc--) {
      const W = this._searchLayer(item.emb, ep, this.efBuild, lc, dist);
      const maxM = lc === 0 ? this.M0 : this.M;
      const sel = this._selectNbrs(W, maxM);
      this.G.get(id).nbrs[lc] = sel;

      for (const nid of sel) {
        const nNode = this.G.get(nid);
        if (!nNode) continue;
        while (nNode.nbrs.length <= lc) nNode.nbrs.push([]);
        const conn = nNode.nbrs[lc];
        conn.push(id);
        if (conn.length > maxM) {
          const ds = conn
            .filter((c) => this.G.has(c))
            .map((c) => ({
              dist: dist(nNode.item.emb, this.G.get(c).item.emb),
              id: c,
            }))
            .sort((a, b) => a.dist - b.dist);
          nNode.nbrs[lc] = ds.slice(0, maxM).map((d) => d.id);
        }
      }
      if (W.length > 0) ep = W[0].id;
    }

    if (lvl > this.topLayer) {
      this.topLayer = lvl;
      this.entryPt = id;
    }
  }

  knn(q, k, ef, dist) {
    if (this.entryPt === -1) return [];
    let ep = this.entryPt;
    for (let lc = this.topLayer; lc > 0; lc--) {
      const epNode = this.G.get(ep);
      if (epNode && lc < epNode.nbrs.length) {
        const W = this._searchLayer(q, ep, 1, lc, dist);
        if (W.length > 0) ep = W[0].id;
      }
    }
    const W = this._searchLayer(q, ep, Math.max(ef, k), 0, dist);
    return W.slice(0, k);
  }

  remove(id) {
    if (!this.G.has(id)) return;
    for (const [, nd] of this.G) {
      nd.nbrs = nd.nbrs.map((layer) => layer.filter((nid) => nid !== id));
    }
    if (this.entryPt === id) {
      this.entryPt = -1;
      for (const [nid] of this.G) {
        if (nid !== id) {
          this.entryPt = nid;
          break;
        }
      }
    }
    this.G.delete(id);
  }

  getInfo() {
    const maxL = Math.max(this.topLayer + 1, 1);
    const nodesPerLayer = new Array(maxL).fill(0);
    const edgesPerLayer = new Array(maxL).fill(0);
    const nodes = [];
    const edges = [];

    for (const [id, nd] of this.G) {
      nodes.push({
        id,
        metadata: nd.item.metadata,
        category: nd.item.category,
        maxLyr: nd.maxLyr,
      });
      for (let lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
        nodesPerLayer[lc]++;
        if (lc < nd.nbrs.length) {
          for (const nid of nd.nbrs[lc]) {
            if (id < nid) {
              edgesPerLayer[lc]++;
              edges.push({ src: id, dst: nid, lyr: lc });
            }
          }
        }
      }
    }

    return {
      topLayer: this.topLayer,
      nodeCount: this.G.size,
      nodesPerLayer,
      edgesPerLayer,
      nodes,
      edges,
    };
  }

  size() {
    return this.G.size;
  }
}
