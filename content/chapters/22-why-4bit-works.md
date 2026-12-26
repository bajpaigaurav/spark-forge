## 22. Why four bits is enough

### The KV pool budget and the cost of raising it

The KV pool is the other half of the budget, and [[10-kv-cache]] works its arithmetic. The cost of a larger window is linear in positions. A rank is one process holding a shard of the model and cache, and the cache per rank scales with the positions it stores.

At four bits each element is half a byte, so the same bytes hold twice the positions of an eight-bit cache and four times the positions of a sixteen-bit one. The weight format decides how much budget is left for it, and that is the whole argument for four-bit weights.

### Quantization grids and rounding error

A transformer block takes a residual stream, normalizes it, runs self-attention, adds the attention output back, normalizes again, runs a feed-forward network, and adds that output.

Attention forms queries, keys and values from the stream. Each output position is a softmax-weighted sum of value vectors. Layer normalization subtracts the mean across channels, divides by the standard deviation, then applies a learned scale and bias.

Quantization maps a real value to a finite grid with a scale and sometimes a zero-point. Symmetric quantization uses a signed grid over [-m,m]; with an even number of levels, zero falls between two levels. Asymmetric quantization adds a zero-point so zero is exactly representable and the grid can cover [min,max]. Clipping sets values beyond m to ±m. Group size is the number of contiguous weights sharing a scale; smaller groups reduce outlier contamination and cost more scale bits.

A symmetric four-bit group with m=1.0 has sixteen signed levels over [-1,1], 15 intervals, so the step is 2/15 = 0.1333. The levels are -1, -0.8667, -0.7333, .. 1. A weight of 0.41 rounds to 0.4667, an error of +0.0567, which is less than half a step, 0.0667.

### Why independent rounding errors add in quadrature

A linear layer computes y = sum_i w_i x_i over N terms. Quantize each w_i to q_i and let e_i = q_i - w_i. The output error is sum_i e_i x_i.

With N=4,096, a half-step of 0.067, and an input RMS of 0.5, each term contributes at most 0.067 × 0.5 = 0.0335 to the output error. If every e_i had the same sign and every x_i the same sign, the total would be 4,096 * 0.0335 = 137.2.

If the e_i are independent with zero mean, the variance is sum_i Var(e_i x_i) plus covariance terms. With zero covariance, the standard deviation is at most sqrt(4,096) * 0.0335 = 64 * 0.0335 = 2.14; using the actual per-term std for uniform rounding, (step/√12)·x_rms ≈ 0.0385·0.5 ≈ 0.0192, gives ≈ 1.23. The ratio between the linear and quadrature totals is 64, the square root of N, which is what independence buys.

The quadrature step requires cov(e_i x_i, e_j x_j) to be near zero. Rounding error e_i is a deterministic function of the fractional part of w_i/step. For fixed rounding errors, Cov(e_i x_i, e_j x_j) = e_i e_j Cov(x_i, x_j), so the covariance is small only when either the rounding-error product is small or the corresponding inputs are uncorrelated; correlated inputs can keep it nonzero regardless of fractional-part/sign alignment.

GPTQ (Frantar, Ashkboos, Hoefler and Alistarh, 2022) uses a second-order approximation of the layer-wise reconstruction error to update the remaining weights after each rounding, so later weights compensate for earlier quantization errors. Its objective is ||WX - ŴX||^2 = (W-Ŵ) H (W-Ŵ)^T with H = XX^T. The Hessian tells you which directions in weight space change the layer output little. GPTQ rounds weights in an order that lets later weights compensate earlier errors, pushing error into low-curvature directions.

AWQ (Lin and colleagues, 2023) scales weight channels with large activation magnitude before quantization so those channels get a finer effective quantization step, at the cost of reduced clipping headroom. Both methods are ways to handle correlated inputs and weights; neither makes the independence assumption true in general.

### How layer normalization bounds perturbation growth

The residual stream adds another layer. Each block adds its output to the stream, so the final logits are a sum of the embedding contribution and every block's contribution. If the weight errors in different blocks are independent, their contributions add in quadrature.

Layer normalization sits between the stream and each block. Let x be the stream, μ its mean, σ its standard deviation, and δ a perturbation. The normalized vector is z = (x-μ)/σ. To first order, the perturbation in z is Δz = (δ - mean δ)/σ - z * (mean(z δ)/σ).

The first term removes the mean shift. The second removes the component along z that would change the variance. The remaining perturbation is orthogonal to the constant vector and to z, with norm at most ||δ||/σ.

Layer normalization does not make δ vanish. It projects out two directions and rescales by 1/σ. If σ is small, the perturbation can grow. Layer normalization normalizes the input to each block to a fixed scale before the learned scale and bias. The perturbation entering the next block is measured against that fixed scale, so it does not compound multiplicatively with the stream's magnitude. The residual connection adds block outputs; it does not multiply them.

### The bandwidth roofline check

The bandwidth argument needs a roofline check, and [[29-roofline]] does the full arithmetic. At batch one, decoding reads the weight matrix once per token and does little arithmetic per byte.

Four-bit weights are half the bytes of eight-bit and a quarter of sixteen-bit, so the read time falls in proportion if nothing else binds. At concurrency four, if the four streams were fused into one weight read and KV traffic were negligible, the ceiling would approach four times the single-stream rate.

With KV reads scaling with batch, the ceiling is below 4×. Real engines get partial reuse, and the gap comes from KV traffic, attention math, and batch formation. The roofline moves from memory-bound toward compute-bound but does not reach the ideal 4×.

### Why four bits is near the floor, and where outliers break it

Four is close to a floor for weights. At four bits the step is m/7. At three bits it is m/3. At two bits it is m/1. If the largest weight in a group is about 3σ, the half-step at four bits is 0.2σ, at three bits 0.43σ, at two bits 1σ.

Once the half-step approaches σ, rounding stops being a perturbation and starts being a different function. The exact quality depends on group size and model, so four is an empirical default, not a theorem.

The failure mode at four bits lives in the tail. Suppose a group has weights 0.1, 0.2, 0.3 and 4.0. The scale is m=4.0, the step is 2*4/15 = 0.533, and the first three weights all round to 0.2667. The outlier sets the grid and the small weights collapse to one level.

If the group is split so 4.0 is alone, the other three get m=0.3, step 0.04, and they are represented with much finer resolution. Group quantization gives separate scales to small blocks so one outlier contaminates only its own block.

Activations have a different shape. LLM.int8() (Dettmers and colleagues, 2022) reported that a small set of hidden dimensions carries much larger magnitudes than the rest, and that the same dimensions recur across tokens in the batches they studied.

A single per-tensor scale set by an outlier makes ordinary channels coarse. If an ordinary channel's values are mostly positive and the grid step is larger than their spread, they all round to the same level. The error is level minus value, with the same sign across tokens. That is a bias.

Averaging over more tokens reduces the variance of independent noise and does nothing to a bias. The correlation comes from the shared scale and from the channel's own distribution, not from a claim that every token in every sequence is identical.

SmoothQuant (Xiao, Lin, Seznec, Wu, Demouth and Han, 2022) moves the difficulty from activations to weights. An activation channel j with values around 10 and weight column j with values around 0.1 gives a product of 1. Scale the activation down by s=0.1 and the weight up by 1/s=10. The activation becomes 1, the weight becomes 1, and the product is still 1. The activation dynamic range is reduced by 10, the weight range is increased by 10, and the product is unchanged.

Choose s to balance activation and weight quantization error; equalizing the two ranges is the special case α=0.5, but α is tuned because over-migrating outliers into weights can hurt 4-bit weight accuracy.

Per-token scaling gives each token's activation vector its own scale, so a token with a large outlier does not set the step for other tokens. That removes token-to-token correlation from the scale. Channels within a token can still be correlated. Four-bit activations need outlier handling and per-token scaling; the methods are not interchangeable with weight-only quantization.

Keys and values fail differently. The output of an attention head is a weighted average of value vectors whose weights sum to one. If value errors e_j were independent across positions, the error variance would be sum_j a_j^2 Var(e_j), and the errors would average in quadrature. Positions are correlated through attention and context, so e_j can covary. Per-token value quantization removes the shared-scale source of correlation, not all of it.

Keys are compared against queries and passed through a softmax. For two logits 0 and 0, p=(0.5,0.5). Perturb the first logit by 0.1. The new p1 is e^0.1/(e^0.1+1) = 0.525, a change of 0.025. The first-order formula is p1(1-p1)Δ = 0.5*0.5*0.1 = 0.025. A key error changes an attention weight by p(1-p)Δ, with the largest effect near p=0.5.

Keys also carry channel-outlier structure, with certain dimensions consistently large across positions. KIVI (Liu, Yuan, Jin, Zhong, Xu, Braverman, Chen and Hu, 2024) quantizes keys per-channel and values per-token. The axis you can average over decides the format. For values it is the token axis. For keys it is the channel axis.
