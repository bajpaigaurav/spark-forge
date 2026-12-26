## The one lane everything writes into

Deep transformers train because a block can add to its input instead of replacing it. In 2015 Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun at Microsoft Research put "Deep Residual Learning for Image Recognition" on arXiv, and it was published at CVPR in 2016. The idea inside it is what lets you train a transformer with forty layers instead of four, though normalization, initialization, attention scaling, and optimization also matter.

They were training convolutional networks on ImageNet and hit a wall that had nothing to do with overfitting. In the 2015 ResNet paper, a 56-layer plain network on CIFAR-10 had higher training error than a 20-layer plain network on the same data; on ImageNet, a 34-layer plain net had higher validation error than an 18-layer one. Overfitting would show up as a gap between training and test error; here the training loss itself refused to come down. Adding layers had made the optimization problem harder.

### The residual path and the gradient product

The fix was to stop asking a block to compute the whole transformation. Each block computes a correction F(x), and the layer outputs F(x) + x. The original input is added back, unchanged, at every block.

The backward pass decides whether it trains. A Jacobian is the matrix of partial derivatives of a vector output with respect to a vector input. Its spectral norm is its largest singular value, which bounds how much it can stretch a vector. For a plain stack, the gradient reaching the first block is a product of L Jacobians. If each has spectral norm s, the product has norm at most s^L.

- For two layers with s=0.9, the product norm is at most 0.81.
- With s=1.1, it is at most 1.21.
- At 56 layers, the bound is about 0.003 for the first case and 208 for the second. The first vanishes, the second explodes.

With the residual, the layer map is x_{l+1}=x_l+F_l(x_l). Its Jacobian is I + J_l, where J_l is the Jacobian of F_l. The product over L layers is ∏(I+J_l). Expand for two layers: (I+J_1)(I+J_2)=I+J_1+J_2+J_1J_2. For L layers, the product is I plus every ordered product of a subset of the J_l, including the empty product I.

The identity path has derivative exactly I. Even if each J_l is small, that term still delivers a gradient to the first layer. The expansion is usable when the J_l are small enough that the higher-order products do not dominate. Initialization and normalization are chosen to keep them small at the start. He et al. trained a 110-layer ResNet on CIFAR-10 and a 152-layer one on ImageNet, so depth stopped being a gamble.

They were not first. Srivastava, Greff and Schmidhuber published highway networks earlier in 2015, with y=T(x)H(x)+(1-T(x))x, where T is a learned gate. ResNet dropped the gate and used a bare identity. A plain addition has no parameters, cannot be trained to close itself off, and costs nothing. The gated version could learn something richer, but the ungated one scaled further in practice.

### Residual sublayers and the persistent stream

Vaswani and colleagues built the 2017 transformer on the same spine. Every sublayer in the encoder and decoder ends by adding its output to its input. Encoder layers have two residual sublayers (self-attention and the feed-forward network), so the encoder stream is written to twice per layer. Decoder layers have three (masked self-attention, cross-attention, and the feed-forward network), so the decoder stream is written to three times per layer.

It is natural to draw a transformer as a stack of blocks, each handing a transformed representation to the next, the way a CNN hands feature maps up a hierarchy. That drawing misses the object that persists. There is one vector per token, its width is set once and never changes, and it lasts from the embedding lookup to the final unembedding. Attention and the feed-forward network do not replace it. They read from it and add to it.

Concretely, attention projects the stream three ways into queries, keys and values. Each head computes a weighted sum over the values at all positions up to and including the current one; causal masking blocks only future positions. The heads' outputs are concatenated, projected back up to the stream's width by an output matrix, and added.

The feed-forward network reads the stream, expands it into a wider hidden layer, applies a nonlinearity, projects back down, and adds. Neither sublayer carries state from one layer to the next. The only thing that survives the whole depth is the stream itself.

Attention is the only operation that moves information between positions. Everything else in the block is per-token. The feed-forward network is where a token does its own computation, reading what attention brought in and writing conclusions back. Because the width never changes, any sublayer can read the stream at any depth without an adapter. The unembedding matrix at the end can be applied to the stream after layer three, provided the final layer norm is applied first, just as mechanically as after layer forty.

Deleting a layer at inference time can still yield coherent text. Deleting a block removes the sublayer computation and its write; the identity path still carries the stream forward, but every later block now reads a different vector. Coherence after deletion is an empirical property of trained networks, not a theorem.

### Pre-norm, post-norm, and stream growth

The placement of layer normalization determines what the stream looks like. The 2017 paper put the norm after the residual addition, so each block computed LayerNorm(x+Sublayer(x)). That renormalizes the stream at every layer, keeping its magnitude bounded, but it also puts a rescaling operation directly in the identity path. Post-norm transformers in practice used learning-rate warmup.

GPT-2 in 2019 used pre-norm instead, normalizing the input to the sublayer and then adding the sublayer's raw output to the unnormalized stream. Xiong and colleagues analyzed the two arrangements in 2020 and showed that pre-norm gives better-behaved gradients at initialization, which is why warmup can be dropped. GPT-3 in 2020 and LLaMA in 2023 also use pre-norm.

For pre-norm, the block is y=x+F(N(x)). Its Jacobian is I+J_F J_N. The identity term I is separate; the LayerNorm Jacobian J_N multiplies only the branch. For post-norm, the block is y=N(x+F(x)). Its Jacobian is J_N(I+J_F)=J_N+J_N J_F. The identity path is multiplied by J_N.

LayerNorm's Jacobian is not the identity. With scale γ=1 and ignoring the derivative of the variance for a moment, it is (1/σ)(I-(1/n)11^T), which subtracts the mean and scales the mean-zero part by 1/σ. That factor sits on the identity gradient path in post-norm but not in pre-norm; in pre-norm it multiplies only the sublayer branch. At initialization, if the sublayer output is scaled small, J_F is small and the identity term dominates in pre-norm. That is the mechanism behind the warmup difference.

The consequence is that the stream is never renormalized. Every sublayer adds its output, so the norm of the stream grows with depth. If each write has variance v and the writes are independent, the sum of L writes has variance Lv and standard deviation √(Lv). With v=0.01 and L=40, the per-coordinate standard deviation is 0.1√40, about 0.63; the L2 norm also scales with √width. Positively correlated writes grow faster; negative correlations can make the variance grow more slowly. A final norm before the unembedding has to undo that growth.

Wang and colleagues at Microsoft proposed DeepNorm in 2022, with x_{l+1}=LN(α x_l+G_l(x_l)), α=(2N)^{1/4}, and sublayer initialization scaled by β=(2N)^{-1/4}. They trained post-norm transformers with a thousand layers. DeepNorm shows post-norm can be trained at that scale with a different residual scaling; it did not settle the practical choice.

### Superposition and interference in a fixed-width stream

The fixed width has a cost that shows up in interpretability work. Every attention head and every feed-forward neuron writes into the same vector. There is no separate channel for separate concepts. Elhage and colleagues at Anthropic described the stream in 2021 as a communication channel of limited bandwidth, and in their 2022 work on superposition they showed what happens when a model needs to represent more features than the channel has dimensions.

A toy case makes the interference concrete. Take a two-dimensional stream and three unit features placed at 0°, 120° and 240°. The dot product between any two feature directions is cos 120° = -0.5. If the stream holds a u1 + b u2 + c u3, reading feature 1 by projecting onto u1 gives a -0.5b -0.5c. The other features leak into the readout.

The model can represent three features in two dimensions, but it pays interference. Width bounds how many linearly independent directions the stream can carry, and hence how many orthogonal features it can represent. Superposition lets the model represent more features than that by using non-orthogonal directions, at a cost in interference. Whether width is the binding constraint in a given model is an empirical question, but the arithmetic sets a hard ceiling on orthogonal features.

### LayerNorm, attribution, and the logit lens

That same additivity is what makes the model tractable to inspect, with a caveat. At block boundaries the final stream is a sum of terms, and each term came from a specific head or neuron. But each write is a nonlinear function of the stream, so the terms are not independent. Zeroing a component changes the inputs to later sublayers and therefore changes their writes. Attribution is local and approximate.

You can project a single term through the final layer norm and the unembedding and ask what it alone would predict, but the final norm blocks a clean linear decomposition. LayerNorm is nonlinear. Take x=(2,0), a=(1.5,0.5), b=(0.5,-0.5), γ=1, β=0.

- For x, the mean is 1 and the standard deviation is 1, so LN(x)=(1,-1).
- For a, the mean is 1 and the standard deviation is 0.5, so LN(a)=(1,-1).
- For b, the mean is 0 and the standard deviation is 0.5, so LN(b)=(1,-1).

Then LN(a)+LN(b)=(2,-2), while LN(a+b)=LN(x)=(1,-1). The norm does not commute with addition. A logit lens that applies the final norm and then the unembedding is not a sum of per-term logits. To attribute a term, you linearize the norm at the actual stream, or you compare ablations. Meng and colleagues used causal tracing (activation patching) in 2022 to follow factual associations through the layers.

The logit lens, posted by nostalgebraist in 2020, shows this directly. Take the stream at an intermediate layer, apply the final layer norm and the unembedding matrix, and read off a distribution over next tokens. Early layers produce a broad, high-entropy distribution. Middle layers produce plausible continuations. Late layers sharpen them. The model has a usable guess long before its last layer, and the remaining depth refines it.

That lens works when the stream stays in a consistent basis across depth. A basis here means the coordinate system in which the stream vector is expressed. If the map from layer l to the final stream changes with l, applying the final unembedding early reads the vector in the wrong coordinates. Pre-norm helps because it leaves the stream unnormalized and preserves a clean identity path, but it does not guarantee a fixed basis.

Belrose and colleagues introduced the tuned lens in 2023, training a small affine map per layer before the unembedding. In their paper, the tuned lens reported lower KL divergence from the model's final distribution than the raw logit lens across the layers they tested. That improvement is consistent with basis drift, but it does not isolate drift as the cause. A trained affine map also adds capacity that the raw unembedding lacks. You would need a capacity-matched probe to separate the two.

### Live stream versus KV cache at scale

For scale, take a long-document workload, a prompt of 100,000 tokens and the order of magnitude for a book-length document. During prefill the whole prompt is in flight at once. Every one of those tokens carries a live stream vector at whatever layer is being computed, and each layer reads and writes that vector twice.

At the Llama-scale width of 4,096 dimensions and two bytes per element, the live stream is 100,000 × 4,096 × 2 = 819,200,000 bytes, about 0.82 GB. That figure scales with the number of tokens in flight, so a longer prompt costs proportionally more.

The stream is transient. It exists only for tokens in flight. The KV cache is persistent: it holds keys and values for every position in the context for the whole generation. A 32-layer model at d = 4,096 holds 32 × 4,096 = 131,072 values per position for one of the two tensors, and the cache stores both keys and values at two bytes each, so 2 × 131,072 × 2 = 524,288 bytes per position, half a megabyte.

A 131,072-token context then costs 131,072 × 524,288 = 68,719,476,736 bytes = 68.7 GB. The stream is the smaller of the two at this length, but at long context it is the part that decides how many tokens can be pushed through at once, because it scales with the number of tokens in flight while the KV pool scales with the number of positions reserved.
