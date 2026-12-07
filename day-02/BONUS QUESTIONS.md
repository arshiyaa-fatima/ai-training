# Task 5: Bonus Questions

---

## Q1: What is the difference between `IndexFlatL2` and `IndexFlatIP` in FAISS? When would you use each?

Both `IndexFlatL2` and `IndexFlatIP` perform **exact (brute-force) search** in FAISS—meaning they store raw vectors without compression and compare a query against every entry in the index—but they differ in how similarity is calculated:

### 1. Core Differences

* **Distance / Similarity Metric:**
* **`IndexFlatL2`** calculates the **squared Euclidean (L2) distance** between vectors: `d(A, B) = sum((A_i - B_i)^2)`. This captures straight-line geometric distance in vector space.
* **`IndexFlatIP`** calculates the **Inner Product (dot product)** between vectors: `IP(A, B) = sum(A_i * B_i)`. This captures directional alignment scaled by vector magnitude.


* **Score Interpretation:**
* In **`IndexFlatL2`**, **smaller values indicate higher similarity** (`0.0` means the vectors are identical).
* In **`IndexFlatIP`**, **larger values indicate higher similarity** (higher positive scores reflect closer alignment).


* **Sensitivity to Vector Magnitude:**
* **`IndexFlatL2`** takes vector length into account unless the embeddings are normalized beforehand.
* **`IndexFlatIP`** directly multiplies vector magnitudes, so vectors with larger norms naturally yield higher scores unless normalized.



### 2. When to Use Each

* **When to use `IndexFlatL2`:**
* When spatial distance and vector magnitude hold meaningful information (such as image feature descriptors, spatial coordinates, or outlier detection).
* For semantic text retrieval when embeddings are L2-normalized first, since minimizing L2 distance on unit vectors gives the exact same ranking as maximizing cosine similarity.


* **When to use `IndexFlatIP`:**
* When you need **exact cosine similarity scores** ranging from `-1` to `1` (by L2-normalizing both stored and query vectors prior to indexing and search).
* When working with asymmetric retrieval or Maximum Inner Product Search (MIPS) models trained with dot-product objectives, where vector norm intentionally encodes signals like document popularity or authority.



---

## Q2: Why do we normalise embeddings before adding to FAISS when we want cosine similarity?

FAISS does not provide a standalone `IndexFlatCosine` index. Instead, scaling vectors to unit length (L2 norm = `1`) mathematically converts both Inner Product and L2 distance into cosine similarity:

* **Cosine Similarity Definition:**
* Cosine similarity evaluates only the **angle** (semantic direction) between two vectors while ignoring their magnitudes:
`cosine_similarity(A, B) = (A · B) / (||A|| * ||B||)`


* **Eliminating Magnitude Bias:**
* Unnormalized embeddings often differ in length (`||A||`) due to text length, term frequency, or model artifacts that do not reflect actual semantic differences.
* Applying `faiss.normalize_L2()` rescales each vector so its norm equals `1` (`||A|| = 1` and `||B|| = 1`).


* **How Normalization Achieves Cosine Similarity in FAISS:**
* **With `IndexFlatIP`:** Since `||A|| * ||B|| = 1 * 1 = 1`, the cosine similarity formula reduces directly to the dot product:
`cosine_similarity(A, B) = A · B`
* **With `IndexFlatL2`:** Expanding squared Euclidean distance for unit-length vectors yields:
`||A - B||^2 = ||A||^2 + ||B||^2 - 2(A · B) = 1 + 1 - 2 * cosine_similarity(A, B) = 2 - 2 * cosine_similarity(A, B)`
* Because `2 - 2 * cos(theta)` decreases monotonically as `cos(theta)` rises, **the vector with the lowest L2 distance is guaranteed to have the highest cosine similarity**.


* **Key Requirement:** Both the **indexed database vectors** and every **incoming query vector** must be L2-normalized for this equivalence to work properly.

---

## Q3: FAISS uses ANN (Approximate Nearest Neighbour) search. What does "approximate" mean here and why is it acceptable?

### 1. What "Approximate" Means

* **Exact vs. Approximate Search:** Exact k-NN indexes (like `IndexFlatL2`) compare the query vector against **every single vector** in the dataset (`O(N)` complexity). While 100% accurate, exhaustive comparison becomes too slow and memory-heavy at scales of millions or billions of vectors.
* **Heuristic Pruning & Compression:** Scalable FAISS ANN indexes—such as **IVF** (`IndexIVFFlat`, which groups vectors into Voronoi clusters), **HNSW** (`IndexHNSWFlat`, which traverses multi-layer proximity graphs), and **PQ** (`IndexIVFPQ`, which compresses vectors via Product Quantization)—narrow the search to only the most relevant neighborhoods in vector space.
* **The Trade-off:** "Approximate" means the index is **not guaranteed to find the absolute closest mathematical neighbor 100% of the time**. Because certain clusters are skipped or distances are estimated on compressed representations, a true top-k match lying near a partition boundary can occasionally be missed.

### 2. Why It Is Acceptable in Production Systems (e.g., RAG)

* **Major Speed & Memory Efficiency:** ANN drops query latency from seconds down to **a few milliseconds** across millions of vectors, while quantization methods like PQ can shrink RAM consumption by 10x–30x.
* **High Tunable Recall:** Well-configured ANN indexes typically deliver **95%–99%+ Recall@k** (controlled via parameters like `nprobe` in IVF or `efSearch` in HNSW), producing results nearly identical to brute-force search.
* **Embeddings Are Naturally Probabilistic:** Dense embeddings are statistical representations of meaning rather than exact keys. In a RAG workflow, fetching the 2nd or 3rd nearest text chunk instead of the strict 1st still supplies the LLM with virtually the same semantic context to generate a reliable answer. Giving up 1–2% mathematical precision for a 100x+ gain in speed is a practical necessity for real-time applications.
