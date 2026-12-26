## Chapter 7: The function that turns scores into shares

Attention produces a row of raw scores that can be any real number. Softmax turns that row into a probability distribution, and the transformation shapes what a head can learn.

A query vector leaves the residual stream at one position, gets multiplied by that head's $W_Q$, and then meets every key in the context. Each meeting is a dot product. Each dot product is a scalar with no upper bound and no lower bound. At the 131,072-token context length used throughout this book, a single head at a single layer produces 131,072 of these scalars for one query. They are raw affinities, and attention cannot average value vectors with raw affinities.

Softmax converts them. It exponentiates each score and divides by the sum of the exponentials. The output is non-negative and sums to one, which is exactly what a weighted average of value vectors requires.

### Why exponentials and shift invariance

The exponential is the only function that gives shift invariance. Add the same constant to every score in the row, and the shares should not change, because a constant added to all affinities says nothing about which key is better.

With exp that holds exactly: $\exp(s_i + c) = \exp(s_i)\exp(c)$, and the $\exp(c)$ appears in numerator and denominator and cancels. With any other monotone function it fails. Take $f(x) = 1 + x$ on scores 2.0, 1.0 and 0.1. The normalized shares are 3/6.1, 2/6.1 and 1.1/6.1, roughly 0.49, 0.33 and 0.18. Add 10 to each score and the shares become 13/36.1, 12/36.1 and 11.1/36.1, roughly 0.36, 0.33 and 0.31.

The ranking survived. The distribution did not. The exponential is the unique continuous function, up to a change of base and a scale on the argument, whose normalized form depends only on differences of scores. The same function shows up in Gibbs' statistical mechanics in 1902 and in multinomial logistic regression decades before anyone pointed it at attention.

John Bridle named it softmax in 1990, in a paper on interpreting classification network outputs. Bahdanau, Cho and Bengio used it in 2014 to normalize their additive attention scores. Vaswani and colleagues used it in 2017 on scaled dot products, and the $1/\sqrt{d_k}$ factor exists partly to keep scores in a range where the softmax does not saturate.

On three scores 2.0, 1.0 and 0.1, $\exp(2.0) = 7.389$, $\exp(1.0) = 2.718$, $\exp(0.1) = 1.105$. The sum is 11.212. The shares are 0.659, 0.242 and 0.099. The first key gets two thirds of the value vector.

Now add 100 to each score. The exponents become enormous and the shares are identical to three decimal places. A row carries no information about the absolute scale of its scores.

### Overflow and the row-maximum shift

The naive implementation of that arithmetic overflows. IEEE 754 binary16, which most inference kernels use for activations, tops out at 65,504. $\exp(11.09)\approx65{,}513$, already above the 65,504 maximum (fp16 overflows just above $\ln(65{,}504)\approx11.0899$).

A row that reaches 12 produces inf in the numerator and inf in the denominator, and inf/inf is NaN. Once a NaN enters a softmax it propagates through every downstream layer and the request dies. Even in fp32 the ceiling arrives at $\exp(88.7)$.

The fix is to subtract the row maximum before exponentiating. With scores 2.0, 1.0 and 0.1 the maximum is 2.0, so the shifted scores are 0, $-1.0$ and $-1.9$. $\exp(0) = 1$, $\exp(-1.0) = 0.368$, $\exp(-1.9) = 0.150$. The sum is 1.518 and the shares are 0.659, 0.242, 0.099, unchanged.

The largest exponent is now 1, so no numerator can overflow, and the denominator is at most the row length. The cost is one pass to find the maximum, which is cheap when the whole row sits in registers. When it does not, as in the tiled kernels Dao and colleagues introduced with Flash Attention in 2022, the maximum has to be tracked incrementally. Milakov and Gimelshein published that online normalizer in 2018, and it is the reason a kernel can stream a 131,072-token row through shared memory without ever materializing the full score vector.

### Underflow and temperature

Underflow is the quieter failure. $\exp(-20)$ is about $2\times10^{-9}$, which fp16 flushes toward zero, and a share that underflows receives no gradient. The shift does not fix this: it caps the largest exponent at 1, so it prevents overflow, not underflow; a score 20 below the row maximum still yields exp(-20) and can vanish.

Kernels therefore evaluate the exponentials in fp32 (or accept that vanishingly small shares lose their gradient), while the shift itself remains mandatory because overflow, unlike underflow, yields NaN and kills the request.

Temperature is a divisor placed inside the exponent. Replace $\exp(s_i)$ with $\exp(s_i/T)$. At $T=1$ nothing changes. At $T=0.5$ the scores are doubled before exponentiating, so the leader pulls further ahead and the row concentrates. At $T=2$ the scores are halved and the row flattens toward uniform. As $T$ approaches zero the softmax approaches a one-hot vector on the argmax.

Hinton, Vinyals and Dean used this in 2015 to soften targets in knowledge distillation, and the same knob appears in sampling, where it is called temperature for precisely this reason.

### Entropy as a measure of concentration

The entropy of a row, $H = -\sum_i p_i \log p_i$, is the number of nats of uncertainty the head carries about which key matters. For the three-score example above, $H$ is about 0.85 nats against a maximum of $\ln 3 = 1.10$. The row is moderately focused.

A row collapsed onto one key has $H$ near zero, and a row uniform over $n$ keys has $H = \ln n$. Entropy measures how concentrated a row is. It does not say whether the concentration reflects genuine selection or a degenerate sink.

### The attention sink and the cost of normalization

Softmax must put its mass somewhere. If no visible key is a good match, the head still has to emit a convex combination of values, and the best available behaviour is to attend to something inert.

In 2023 Xiao and colleagues showed that many heads in pretrained models dump most of their mass on the first token of the sequence. They called it an attention sink. Under causal masking the first token is the only position visible to every query, so it is always available as a null key, and gradient descent finds it. Remove that token from the window and perplexity explodes, which is why streaming inference schemes keep a few initial tokens resident even after evicting everything else.

Softmax forces competition. Every unit of mass given to one key is taken from another, and there is no way to say "attend to nothing."

Sigmoid attention, which Ramapuram and colleagues analyzed in 2024, drops the normalization and lets each key be weighted independently, at the cost of losing the shift-invariance argument above. Whether that trade is good remains unsettled. The denominator couples every key in the row to every other key, and that coupling is why the sink exists.

### Saturation, scaling, and the artifacts of softmax

Saturation is the other cost. The gradient of softmax with respect to a score is $p_i(1-p_i)$ along the diagonal and $-p_ip_j$ off it. When one share approaches 1, that gradient approaches zero, and the attention weights for that row stop being refined, though gradients to the value and output projections remain, so the head can still learn what to write, just not where to look. A head that locks onto a shortcut early in training can stay locked for the rest of it.

The $1/\sqrt{d_k}$ scaling prevents this. Without it, dot products of high-dimensional vectors have variance proportional to $d_k$, the softmax saturates almost immediately, and the gradients vanish. Vaswani's 2017 paper included the factor for that reason, and it remains the cheapest logit-variance stabilizer in the architecture.

Softmax won because it is differentiable, shift-invariant, has a clean gradient, and maps onto the categorical distribution that next-token prediction needs. It also brought two artifacts the field has spent a decade working around. A head that appears to do nothing may be redundant, near-uniform, or attending to an attention sink, and diagnosing which requires inspecting attention and value behavior rather than assuming a null-key mechanism.

A model that breaks when the first token is evicted is one whose heads had learned to dump surplus attention there. Softmax still normalizes over the remaining keys, but the distribution the heads were calibrated on is gone.

No-op heads often exploit the same need to allocate mass by collapsing onto a null key and value, but that is a common pattern rather than a consequence of normalization alone.
