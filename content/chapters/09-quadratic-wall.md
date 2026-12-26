## Chapter 9: The cost that defines the field

A request arrives carrying a long-document prompt of 100,000 tokens. The server has a shared KV pool of 262,144 positions and four concurrent streams. Admission reserves each stream an equal share of the pool, then subtracts the reply budget and round-batch overhead. That gives 262,144 / 4 = 65,536, then 65,536 − 32,768 − 16 − 2 = 32,750.

The prompt does not fit inside that ceiling. A 100,000-token prompt is roughly three times the 32,750-token limit, so admission would reject or chunk the request. Attention then does its work.

### The quadratic term in attention

A transformer block stacks an attention sublayer with a feed-forward network, and the quadratic cost lives in the attention sublayer. For each token, the model produces a query vector, a key vector, and a value vector.

For token i, attention scores its query against the key of every token j ≤ i (causal masking), so the score matrix is lower triangular with n(n+1)/2 entries, and n² serves as an upper bound for the quadratic scaling argument. The score is a dot product. Softmax turns the row of scores into weights that sum to one. The output for token i is the weighted sum of all value vectors. The cost comes from attending to every token j ≤ i.

For a sequence of length n, the score matrix has n rows and n columns. At 131,072 tokens, the entry count is 131,072 squared, or 1.718 × 10^10. Every entry requires a dot product of length d, the head dimension. Take d = 128.

The score computation costs 1.718 × 10^10 × 128 = 2.199 × 10^12 multiply-adds per head per layer. The value aggregation costs the same again. That is the quadratic term.

Double the context and the score work roughly quadruples.

### Why the score matrix never fits

As a dense fp16 array, that matrix is concrete arithmetic. Each entry takes two bytes. 10^10 entries × 2 bytes = 20 GB for one head in one layer. The on-chip SRAM of a GPU is measured in tens of megabytes, so the matrix is hundreds of times larger than the memory that feeds the compute units.

It is also about 10 percent of the 192 GB of HBM on an H100, since 20 / 192 comes to 0.104. Multiply by the head count and the layer count and the product passes the budget many times over, which is why no production kernel ever materializes this matrix; attention is computed in fused, streaming tiles.

The n² figure is a compute-cost illustration, not a memory budget. The wall a real server hits is the KV cache. At long context the per-stream KV footprint, its bandwidth demand, and allocator fragmentation across concurrent streams are what bind admission, not score storage.

### Flash Attention and the tiled softmax

Tri Dao and colleagues introduced Flash Attention in 2022 to change the memory schedule; the math stayed the same. Standard attention materializes the score matrix in HBM, the large but slow memory attached to the GPU. It writes scores, reads them back for softmax, writes probabilities, reads them back for the value multiply.

Each pass moves n squared entries through an HBM bus delivering roughly 1.5–3.3 TB/s on datacenter GPUs, far slower than the SRAM feeding the compute units.

The idea is to tile the score matrix. Load a block of queries and a block of keys into SRAM, compute the scores for that tile, apply softmax incrementally, multiply by the corresponding values, and write only the output. The n squared matrix never exists in HBM. The backward pass recomputes the tiles instead of storing them.

The arithmetic is identical to standard attention. The memory footprint is linear in n. HBM traffic is still quadratic in n for a fixed tile size, but with a much smaller constant: it drops to O(n^2/M) for SRAM size M, because K and V tiles are re-read for each query tile rather than materializing the full score matrix. Flash Attention is exact. It does not trade recall. It refuses to pay the HBM tax.

The incremental softmax is the part that makes the tiling work. For a full row, softmax needs the maximum score to subtract before exponentiating, and the sum of exponentials to normalize. When you process a row in tiles, you do not know the global maximum until you have seen every tile.

Flash Attention keeps a running maximum m and a running sum l. Start with m = −∞ and l = 0. For each tile, compute the tile maximum m_tile. The new running maximum is m_new = max(m_old, m_tile). Rescale the accumulated sum and output: l_new = l_old × exp(m_old − m_new) + Σ exp(s_tile − m_new); O_new = O_old × exp(m_old − m_new) + Σ exp(s_tile − m_new) × v_tile.

The factor exp(m_old − m_new) is at most 1, so the rescale never overflows. At the end, divide O by l. The result is numerically identical to the full softmax, up to the rounding of the exponentials.

Suppose the first tile yields scores [2, 4] and the second yields [6, 8]. After tile one, m = 4, l = exp(2−4) + exp(4−4) = 0.135 + 1 = 1.135. After tile two, m_new = 8. Rescale: l = 1.135 × exp(4−8) + exp(6−8) + exp(8−8) = 1.135 × 0.0183 + 0.135 + 1 = 0.0208 + 1.135 = 1.156.

The full softmax over [2,4,6,8] gives denominator exp(2−8)+exp(4−8)+exp(6−8)+exp(8−8) = 0.00248 + 0.0183 + 0.135 + 1 = 1.156. The running sum matches. The output accumulates the same way, with the same rescale applied to the partial value sum.

Dao's contribution was to fuse that recurrence with the value multiply and the backward pass so that the score matrix never touches HBM. The backward pass recomputes the score and probability tiles from Q and K, using the saved logsumexp and output for gradient scaling, which costs a second pass over the same arithmetic but saves the memory.

The tile order matters for rounding, not for the mathematical result. Summing in a different order changes the last bits of the floating-point result, and the recomputation in the backward pass uses the same order so the gradients are consistent with the forward pass.

### Sparse, linear, and state-space alternatives

Sparse attention took a different route. Child, Gray, Radford and Sutskever introduced the Sparse Transformer in 2019. Longformer followed in 2020 from Beltagy, Peters and Cohan, and BigBird also in 2020 from Zaheer and colleagues. The mechanism is a mask. Each token attends to a local window of nearby tokens and to a small set of strided or global tokens.

The score matrix still has n squared entries in principle, but most are masked out and never computed. Take a window of 4,096. At n = 131,072, the quadratic cost is 1.718 × 10^10 entries; the windowed cost is 131,072 × 4,096 = 536,870,912, a 32-fold reduction.

The trade is recall. A token can no longer attend to every other token directly. Information must hop through intermediate tokens. For exact retrieval of a fact placed far away, that hop loses precision. The mask is a bet that most long-range interactions are mediated by local structure.

Linear attention replaced the softmax with a kernel feature map. Katharopoulos and colleagues proposed this in 2020. Define phi as a positive feature map applied elementwise, for example phi(x) = elu(x) + 1. Instead of computing softmax(Q K^T) V, compute phi(Q) (phi(K)^T V), divided elementwise by the normalizer phi(Q)·Σ_j phi(K_j) (the row sums of phi(Q) phi(K)^T), which is what makes the result a weighted average rather than an unnormalized sum that grows with n.

Associativity does the work. phi(K)^T V is a d by d matrix that can be computed once and reused for every query. The cost becomes O(n d^2) instead of O(n^2 d). With d = 128, the crossover is at n = 128. At n = 131,072, linear attention costs 131,072 × 16,384 = 2,147,483,648 operations, against 2.199 × 10^12 for the quadratic form, a thousand-fold difference.

The trade is exactness. Softmax produces a sharp, competitive weighting; a kernel feature map produces a smoother weighted average. The model loses the ability to focus precisely on one token. That loss follows from the construction.

State-space models are the most recent subquadratic family. S4, from Gu, Goel and Ré in 2021, and Mamba, from Gu and Dao in 2023, use a recurrence with a fixed-size state. The mechanism is a linear recurrence over the sequence: h_t = A_t h_{t−1} + B_t x_t, y_t = C_t h_t. Each token updates the state, and the output is read from the state.

The recurrence itself is linear-time at inference, and Mamba’s selective scan is O(n); original S4 training uses an FFT convolution at O(n log n), so the family is subquadratic rather than uniformly linear.

The trade is memory. A fixed-size state cannot store every key and value. It must compress. For tasks that need exact recall of a token from 100k positions ago, a fixed state will forget. Mamba adds input-dependent selection: A_t, B_t and C_t are functions of x_t, so the state can decide what to write and what to drop at each step. That is a real improvement over the fixed linear recurrence of S4, but it does not recover exact recall.

Flash Attention is exact, so it does not trade quality for speed. Sparse attention, linear attention and state-space models trade exactness or recall for asymptotics. That trade is sometimes worth it. The field's dominant response to the quadratic wall has been to keep exact attention and optimize the memory hierarchy around it.

### The KV cache and the prefix cache

The KV cache is the other cost. It grows linearly with sequence length, not quadratically, but it dominates memory at long context. A 32-layer model at d = 4,096 holds 32 × 4,096 = 131,072 values per position for one of the two tensors, and both keys and values at two bytes each come to 2 × 131,072 × 2 = 524,288 bytes per position.

A 131,072-token context then costs 131,072 × 524,288 = 68,719,476,736 bytes = 68.7 GB. The quadratic compute cost appears in attention both during prefill, which is quadratic in prompt length, and during decode, where each generated token reads the full KV cache, so total decode cost is also quadratic in context length.

A serving engine also uses a prefix cache. It hashes the prompt prefix, looks it up in a radix tree of stored KV blocks, and reuses the matching blocks instead of recomputing them. When many requests share a long system prompt or a retrieved document, most of the prompt is already computed and the cache turns a quadratic recomputation into a lookup. Caching attacks the quadratic cost by not recomputing what you already have. It does not change the asymptotics, but it changes the constant.

The decode side has its own cost. Prefill processes the whole prompt in parallel and pays the quadratic term once. Decode generates one token at a time and attends to the KV cache. For each new token, the query scores against n cached keys, which costs O(n d) per head per layer, not O(n^2 d). The cache itself is 2 × n × d × layers × bytes.

At n = 131,072 and d = 128, one head stores 131,072 × 128 = 16,777,216 values per layer, and keys and values together double that. At two bytes each the pair is 67,108,864 bytes per head per layer, and across 32 layers that is 2,147,483,648 bytes = 2.1 GB per stream.

Multiply by concurrent streams and the cache dominates the memory budget at long context, which is what a position pool is sized for, not the score matrix.

### What actually binds admission

The pool is the binding constraint. At 262,144 positions shared across four streams, each stream gets 32,750 tokens after the reply budget and overhead. The model's native window is 1,048,576 positions, so a pool at a quarter of the window cannot serve even one stream at full length.

Closing that gap is cheap in memory terms and expensive in scheduling terms, because the admission reservation has to hold the line for every stream. The quadratic cliff is real, but the bill that arrives first is the cache.
