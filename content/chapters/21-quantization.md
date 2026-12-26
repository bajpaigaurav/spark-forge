## Chapter 21: Four bits and the outlier problem

A transformer layer is mostly matrix multiplication, and the matrices are where the parameters live. Training commonly uses 16-bit compute, and many checkpoints store weights in FP16 or BF16, though FP32 master weights and FP32 checkpoints are also common.

Serving does not need sixteen bits. A 70-billion-parameter model at sixteen bits needs 140 GB for weights alone, which fits on an H100 with 192 GB of HBM but leaves little room for anything else. At four bits the same weights take 35 GB, and the rest of the budget goes to the KV cache and the live streams. That is why four bits per parameter is the working default rather than a compression trick.

### The arithmetic behind four bits

With P parameters, the weight set at four bits is P/2 bytes; at sixteen bits it is 2P bytes, four times as large. Decode reads the weight set once per token, so at the 3,350 GB/s of an H100 the floor on time per token is (P/2)/(3,350×10⁹) seconds at four bits, and four times that at sixteen.

Take P = 70 billion. At four bits the weights are 35 GB, and 35 GB / 3,350 GB/s = 10.4 ms per token. At sixteen bits they are 140 GB, and 140 GB / 3,350 GB/s = 41.8 ms per token. The KV cache is not where the budget goes at any context the model supports: it grows with tokens stored, while the weight set is fixed and read in full on every step. The budget is weights.

The problem is how to turn a float into four bits without breaking the layer.

### How a linear layer is laid out and quantized

A linear layer computes y = Wx. W has one row per output feature and one column per input feature, so its shape is d_out × d_in. A transformer block holds six or seven of these: four in attention, plus two in a plain feed-forward sub-block or three in a gated one such as SwiGLU.

Checkpoints store W row-major, so the entries of one row sit next to each other, and a contiguous run of 128 entries is 128 consecutive input features of a single output channel. Every design choice below depends on that layout.

Affine quantization maps a real interval onto a fixed set of integers. Jacob, Kligys, Chen, Zhu and Tang published the formulation in 2017 as "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", at CVPR in 2018. Later formats differ in how they pick scales and which tensors they protect, but they all start here.

Four bits unsigned gives sixteen levels, 0 through 15. Two numbers define the map, a scale s and a zero point z. For a group running from min to max, s = (max − min)/15 and z = round(−min/s). Encoding is q = clamp(round(w/s) + z, 0, 15); decoding is ŵ = (q − z)·s.

A group running from −1 to 1 has a scale of 2/15 ≈ 0.1333 and a zero point of 8.

- A weight of 0.05 encodes as round(0.375) + 8 = 8 and decodes as 0.
- A weight of 0.2 encodes as round(1.5) + 8 = 10 and decodes as 0.2667, an error of 0.0667.

Every weight in the group pays at most half a step, and the bound is set locally rather than by the loudest number in the whole matrix.

The zero point exists so the interval need not be symmetric about zero. A one-sided distribution wastes levels if the map is forced to straddle zero, and the zero point spends them where the values are. For weights, whose distribution is roughly symmetric, the zero point often sits at 8 and the scale does the work.

For activations after a ReLU the zero point is what keeps zero exactly representable, and that is an activation-side property. A weight-only format does not preserve activation sparsity, and it does not need to, because it never quantizes an activation.

Storage is where the format becomes concrete. Two four-bit codes fit in one byte, low nibble first, so a group of 128 weights is 64 bytes of payload. The matrix-multiply kernel loads a 32-bit word, extracts eight codes with shifts and masks, subtracts the zero point, multiplies by the scale, and converts to fp16 for the tensor-core multiply. Only storage is four bits; the arithmetic runs at sixteen.

A common layout puts one fp16 scale (2 bytes) and one 8-bit zero point (1 byte) per group of 128. That is 3 bytes of metadata against 64 bytes of payload, an overhead of 3/64 = 4.7 percent, or 4.19 bits per weight.

Halve the group to 64 and the payload falls to 32 bytes while the metadata stays at 3, so overhead rises to 9.4 percent. Double it to 256 and overhead falls to 2.3 percent, but one outlier now contaminates 255 neighbours instead of 127.

A group of 128 sits where the tax is small enough to ignore and the group is small enough to isolate a bad channel.

### Why groups run along the input dimension

Groups run along the input dimension. Picture W as a grid, d_out rows down and d_in columns across. A group is 128 consecutive entries of one row, a contiguous 64-byte read in row-major storage. Cutting along the output dimension instead would stride through memory by d_in elements per entry, which costs a transpose or a gather before the kernel can use it.

An outlier in input feature j enters the output through column j of W, and every error in that column is multiplied by x_j. Suppose the weights in column j are ten times larger than their neighbours (the activation outlier does not itself enlarge them; it only multiplies the output error from that column).

With one scale per row, that column sets the step size for all d_in entries of the row, and the other d_in − 1 entries lose about log₂(10) ≈ 3.3 bits of resolution. With groups of 128 along the input dimension, the damage is confined to the 127 entries sharing a group with column j in each row. The affected fraction falls from nearly the whole matrix to 127/d_in, about 3 percent at d_in = 4096.

Take a group of 128 weights with magnitudes around 0.1 and one entry at 4.0. The range is [−4, 4], so for symmetric 4-bit quantization with qmax = 7, the scale is 4/7 ≈ 0.571 and the levels are integer multiples of 0.571, including 0.

A weight of 0.1 encodes as round(0.1/0.533) = 0, and so does 0.2, and 0.26. Every ordinary weight lands on level 0, so the group has effectively zero bits of resolution for 127 of its 128 entries.

Move the outlier into its own group and the remaining 127 entries get a scale of 0.4/15 ≈ 0.0267, which resolves 0.1 to within 0.013.

### GPTQ and AWQ: reconstruction versus salience

GPTQ, from Frantar, Ashkboos, Hoefler and Alistarh in October 2022, is the reconstruction answer. It descends from their own Optimal Brain Quantization earlier that year, and further back from LeCun's Optimal Brain Damage in 1989 and Hassibi and Stork's Optimal Brain Surgeon in 1993.

The objective is least squares on the layer's output. For one row w, the output over a calibration set is wX, where X is d_in × n and column i of X is the input vector for calibration example i.

Quantization introduces the error (w − ŵ)X, and minimizing its squared norm over ŵ gives a quadratic form governed by H = 2XXᵀ, the Hessian of that objective with respect to w. H is d_in × d_in and is estimated once per layer. The GPTQ paper draws 128 sequences of 2048 tokens from C4 and adds a damping term to the diagonal so H stays invertible.

GPTQ works one column at a time. Quantize column j, compute the error, then adjust the columns not yet quantized to absorb it. The optimal compensation, derived by minimizing (w − ŵ)H(w − ŵ)ᵀ with ŵ_j held at its rounded value, sets the remaining entries to ŵ_k = w_k − (w_j − ŵ_j)·[H⁻¹]_{kj}/[H⁻¹]_{jj}.

A two-column row is w = [1.2, 0.4] with H = [[4, 2], [2, 4]], so H⁻¹ = (1/12)[[4, −2], [−2, 4]]. Quantize column 0 with a step of 0.5 and it rounds to 1.0, an error of 0.2. For k = 1 the update gives ŵ₁ = 0.4 − 0.2 × (−1/6)/(1/3) = 0.4 + 0.1 = 0.5. Column 1 moves up by 0.1 to absorb column 0's error, and 0.5 lands on a level.

Without compensation the error vector is [0.2, 0] and its weighted norm is 4 × 0.04 = 0.16. With compensation it is [0.2, −0.1], and the weighted norm is 0.16 − 0.04 − 0.04 + 0.04 = 0.12. A quarter of the error is gone.

Done naively, each column update costs a full inverse-vector product. What made GPTQ practical on models with tens of billions of parameters was the blocking. Compute H⁻¹ via a Cholesky factorization of H once per layer (O(d_in²) memory), then process columns in blocks of 128 and update the trailing block with a single matrix multiply. The inverse is never formed again after the factorization.

Error from a column is distributed across the remaining columns according to H⁻¹; in practice this often lands in less salient columns, but GPTQ does not guarantee that later columns have spare dynamic range.

AWQ, from Lin, Tang, Tang, Yang, Dang, Gan and Han in June 2023, is the salience answer. The channels that matter are the ones multiplied by large activations, and that is a property of the input statistics rather than of the weight magnitudes. Lin and colleagues report that keeping about one percent of channels at higher precision, chosen by activation magnitude, recovers most of the gap to fp16 on the models they tested.

The mechanism is a per-channel scale. For channel j, multiply W[:, j] by s_j and divide x_j by s_j. The product Wx is unchanged, so the layer computes the same function. What changes is where the channel's weights sit inside their quantization group.

A group whose largest entry is 1.0 has a scale of 0.1333 and levels 0, 0.1333, 0.2667, and so on. A salient channel carries a weight of 0.05 and is multiplied by an activation of 40.

- At s = 1 the weight encodes as round(0.05/0.1333) = 0, so it dequantizes to zero and the full 0.05 error is multiplied by 40 into 2.0 at the output.
- Set s = 5 and the weight becomes 0.25 before quantization, which encodes to level 2 and dequantizes to 0.2667. Divide by 5 and the error is 0.0033, or 0.133 at the output.
- The group's range did not grow, because 0.25 is still below 1.0, so the other 127 entries pay nothing.
- Push s to 40 and the weight becomes 2.0, the range doubles to [−2, 2], the scale doubles to 0.2667, and every ordinary entry loses a bit of resolution. That trade is what the search balances.

AWQ sets s_j = (mean |x_j|)^α and searches α over a small grid on each layer, scoring each candidate by the layer's output error on the calibration set. α = 0 recovers no scaling; α = 1 scales each channel by its average activation magnitude. The paper reports that a single exponent near the middle of the range works well across the models it tests, and the search is cheap because it is one scalar per layer.

AWQ consumes a calibration set and inherits whatever that set gets wrong about deployment traffic; GGUF k-quants are data-free and depend only on the weights.

### GGUF k-quants and the evaluation protocol

GGUF is the file format llama.cpp reads, and its k-quants, contributed by Kawrakow in 2023, take the mixed-precision route. Q4_K is the four-bit member. The unit is a super-block of 256 weights, split into 8 sub-blocks of 32. The super-block carries an fp16 scale d and an fp16 minimum m, 4 bytes together.

The 8 sub-block scales and 8 sub-block minimums are stored at 6 bits each, packed into 12 bytes. The weights are 256 four-bit codes, 128 bytes. Total 144 bytes for 256 weights, which is 4.5 bits per weight.

Dequantization is w = d·s_k·q − m·m_k, where q is the 4-bit code and s_k and m_k are the 6-bit sub-block values for the sub-block containing it. A single large weight raises d for the whole super-block; its own sub-block then needs a smaller s_k, and the other seven sub-blocks lose resolution along with it.

The M in Q4_K_M is a mixture. The recipe promotes a short list of tensors to six bits, and that list is written into llama.cpp's quantize.cpp rather than inferred at runtime. Among the promoted tensors are the value projection and the feed-forward down projection. Everything else stays at Q4_K. A six-bit tensor costs 50 percent more storage than a four-bit one, so the mixture lands between four and five bits per weight overall, depending on how many parameters sit in the promoted tensors.

The threshold where quantization starts to hurt is an empirical question, answered by a protocol rather than a rule of thumb. Fix the calibration set and the group size. Quantize the same checkpoint at 8, 4, 3 and 2 bits. Measure perplexity on a held-out corpus such as WikiText-2, and measure task accuracy on benchmarks that stress reasoning and long context, because perplexity is a poor proxy for both. Run each configuration at several model sizes.

The published tables from GPTQ and AWQ do roughly this, and they show 4-bit staying close to fp16 on perplexity across the OPT, BLOOM and Llama families they test, with 3-bit visibly worse and 2-bit worse again. Eight-bit weight quantization is usually reported as lossless on perplexity, since 256 levels with a group scale put the rounding error below the noise in the evaluation. The exact crossover differs by model and by benchmark, so a single number for the cliff is not something the published results support.

### Activation outliers and why weight-only won

Everything above concerns weights, which are fixed at export and converted back to floats inside the kernel on the fly. Activations are computed at runtime, and their distribution depends on the input. The outlier structure Dettmers, Lewis, Belkada and Zettlemoyer reported in LLM.int8() in 2022 is an activation phenomenon, and it breaks per-tensor activation quantization outright.

Suppose one feature dimension carries a magnitude of 1000 while the rest sit near 1. An 8-bit symmetric scale is set by 1000, so the step is about 1000/127 ≈ 7.9, and activations near 1 round to 0; only values around 4 or above map to the first nonzero level, ≈7.9. The output for those channels is destroyed.

Even with a good scale, an error of 0.01 in a weight multiplied by that 1000-magnitude activation contributes 10 to the output, which can be larger than the output itself. That is why activation quantization needs per-channel/feature-wise scales, or mixed-precision decomposition that keeps outlier dimensions in higher precision; per-token scales alone do not fix a persistent outlier feature because that feature still sets each token’s scale, and why weight-only four-bit formats became the default.

Prefill moves the whole prompt through the weights at once; decode moves one token. At P = 70 billion and four bits, prefill reads 35 GB of weights once and reuses them across every prompt token, so a 1,000-token prompt costs one weight read and 1,000 tokens of arithmetic. Decode reads that same 35 GB for every single token, which is why the decode floor is 10.4 ms and the prefill floor for the whole prompt is the same 10.4 ms.
