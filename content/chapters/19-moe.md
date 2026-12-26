## More parameters without more arithmetic

In 2016 and into 2017, Noam Shazeer and a group at Google Brain were stuck on a straight line. Making a language model better meant making it bigger, and making it bigger meant every token paid for every parameter. A feed-forward layer twice as wide cost twice the multiply-adds per token, and that bill came due on every token the model would ever process. Quality went up, compute went up, in lockstep, with no lever in between. The paper they published in January 2017, "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", proposed breaking the lockstep.

### The expert block, the router, and the arithmetic

A Transformer layer's feed-forward block is two linear maps with a nonlinearity between them, taking a vector of width d_model up to d_ff and back down. That block holds 2·d_model·d_ff parameters and costs 2·d_model·d_ff multiply-adds per token.

An expert is a copy of that block with its own weights. A layer with E experts holds E of them, and each token visits k. In the 2017 paper the experiments used k = 4; the example below uses k = 2 for simplicity and the experts were feed-forward blocks stacked between LSTM layers, because the Transformer paper by Vaswani and colleagues would not appear until June.

The router is one learned matrix W of shape d_model × E, a row per expert. For a hidden vector x it computes scores s = x·W, then a softmax over those scores.

Take d_model = 4, E = 4, x = [1, 2, 0, 0], and rows w₁ = [1,0,0,0], w₂ = [0,1,0,0], w₃ = [1,1,0,0], w₄ = [-1,0,0,0].

- The scores come out [1, 2, 3, -1].
- Exponentiating gives [2.718, 7.389, 20.086, 0.368], summing to 30.561.
- The probabilities are [0.089, 0.242, 0.657, 0.012].
- Top-2 selects experts 3 and 2.
- Renormalizing over the selected pair gives 0.657/0.899 = 0.731 and 0.242/0.899 = 0.269.
- The layer output is 0.731·E₃(x) + 0.269·E₂(x).

Setting the unselected scores to negative infinity before the softmax produces the same two weights, because the dropped terms contribute zero to the denominator and softmax is shift-invariant.

Per token per MoE layer, the router costs d_model × E multiply-adds. The selected experts cost k × 2 × d_model × d_ff. With d_model = 4096, d_ff = 14336, E = 64 and k = 2, the router is 262,144 multiply-adds against 235 million for the experts, roughly a tenth of a percent.

Doubling E to 128 doubles the router term and leaves the expert term alone, while parameters go from 64 × 2 × 4096 × 14336 to twice that. The separation is real for arithmetic, and it is not free: the router cost grows with E, and every selected expert adds to the all-to-all.

### The router gradient and the exploration problem

Top-k selection is discrete, so there is no derivative of "which expert" with respect to W. Backprop treats the selection as a fixed mask and differentiates the gate weights. For a token routed to experts a and b, the output is y = g_a·E_a(x) + g_b·E_b(x), and the router gradient is the sum over the selected pair of (∂L/∂y)·E_j(x)·(∂g_j/∂s_i), each term multiplied by xᵀ.

Within the selected pair, ∂g_a/∂s_a = g_a(1 − g_a) and ∂g_a/∂s_b = −g_a·g_b. Unselected experts contribute nothing to that token's task gradient, so their router rows get no update from it.

That asymmetry is the whole feedback loop. An expert that wins early gets gradient; an expert that loses gets none, and the gap widens.

Shazeer's noisy variant attacks this at the source. It adds noise to the scores before selection, s = x·W + softplus(x·W_noise) ⊙ ε with ε drawn from a standard normal, and does not specify annealing the noise coefficient; later implementations sometimes anneal it toward zero.

Early on the noise dominates and routing is close to uniform, so every expert's row collects gradient. Late, the noise vanishes and routing becomes deterministic. The schedule matters more than the scale, because a router that never explores cannot recover.

### Capacity, drops, and the auxiliary loss

Each expert gets a buffer of rows sized as ceil(cf × kT / E), where T is the token count in the batch and cf the capacity factor. Take T = 4096, E = 8, cf = 1.25. Then T/E = 512 and capacity is 640.

Suppose the router's actual counts are 900, 700, 500, 500, 400, 400, 400 and 296, which sum to 4096. Expert 1 keeps 640 of its 900 and drops 260. Expert 2 keeps 640 of 700 and drops 60. Total dropped is 320, a drop rate of 7.8 percent.

Each expert then runs a dense block of 640 rows, and the experts that received fewer than 640 tokens pad up to that width. Here the padding is 140 + 140 + 240 + 240 + 240 + 344 = 1344 rows out of 8 × 640 = 5120, so just over a quarter of the expert arithmetic is spent on zeros.

Above one buys slack against imbalance and pays for it in padding. Below one cuts padding and raises the drop rate.

Dropped assignments do not vanish. In top-1 routing (Switch), a dropped token skips the expert transform entirely, passes through the residual connection unchanged, and its gate weight is zeroed in the dispatch mask, so no gradient reaches that expert from it.

In top-2 routing (GShard), a token that loses only one of its two slots is still processed by the surviving expert, with its output scaled by that expert. The router still receives gradient from the auxiliary loss.

Which tokens get dropped depends on the implementation. Switch drops by position in the batch, first come first served. GShard uses top-2 routing and drops the lowest-weight assignment to an over-capacity expert, so it keeps the assignments the router scored highest for that expert; this is not a top-1 confidence ranking of tokens.

The auxiliary loss is the counterweight. Shazeer's group added α·CV² to the objective, where CV is the coefficient of variation of the per-expert token counts.

Switch's form is easier to differentiate. For each expert j, let f_j be the fraction of the batch's tokens dispatched to it and P_j the mean router probability assigned to it. The loss is α·N·Σ f_j·P_j. The gradient with respect to P_j is α·N·f_j, which is positive and larger for over-used experts, so gradient descent pushes their probabilities down.

Run the numbers with N = 8, f = [0.22, 0.17, 0.12, 0.12, 0.10, 0.10, 0.10, 0.07] and P = [0.20, 0.18, 0.14, 0.12, 0.12, 0.10, 0.08, 0.06]. The products sum to 0.140, so the loss is 8 × 0.140 × α = 1.12α.

At perfect uniformity the loss is α, because N·(1/N)·(1/N)·N = 1. The N multiplier is what makes the floor independent of expert count, so one α works whether the layer has 8 experts or 128. Choosing α is empirical: the utilization histogram is watched and raised until it flattens without the task loss degrading.

### Switch's top-1 simplification and router precision

Switch Transformer, by Fedus, Zoph and Shazeer in January 2021, made an influential simplification, routing each token to exactly one expert; later MoE models often use top-2 or top-k routing instead. The argument was communication cost.

With top-2, every token is sent to two experts and both results come back. Take T = 4096 tokens, d_model = 4096, bf16 at two bytes per element. A top-1 dispatch moves 4096 × 4096 × 2 = 33,554,432 bytes per layer, and the combine moves the same again. Top-2 doubles both to 2 × 4096 × 4096 × 2 = 67,108,864 bytes per direction.

The per-token metadata, a 4-byte expert index and a 4-byte source rank, adds 32 KB, which is noise. Multiply by the layer count and the difference between top-1 and top-2 is gigabytes per forward pass.

Switch's authors kept the router in fp32 while the experts ran in bf16, and initialized router weights with smaller variance. bf16 carries seven explicit mantissa bits (eight bits of precision including the implicit leading 1), so a logit near 1.0 quantizes in steps of about 0.0078.

Because bf16 carries so few mantissa bits, nearby router logits are indistinguishable, so the router cannot express a fine preference. A large init variance compounds the problem by starting the router with opinions it has no evidence for, and the first few hundred steps harden those opinions into a routing pattern the auxiliary loss alone cannot undo.

Switch also skips renormalization. The gate value is the raw softmax probability over all E experts, so with E = 8 and near-uniform logits it sits around 0.125, and the expert output enters the residual stream multiplied by 0.125.

Pre-norm residual connections keep the identity path intact, so the attenuation shows up as a smaller effective step for the expert rather than as a vanishing signal. The layer still learns, just more slowly, and the residual stream's scale stays under control.

### Expert parallelism and the all-to-all

Experts live on different devices, so a token on one device may need an expert on another. The layer runs an all-to-all, a collective in which every device sends a different buffer to every other device, to ship each token to the owner of its expert, computes locally, then runs a second all-to-all to send results home.

Volume per layer is T·k·d_model·bytes in each direction. The fraction crossing a device boundary is 1 − 1/D when routing is uniform, so it saturates rather than scaling linearly. Two devices send half their volume remotely, eight send seven eighths, sixty-four send all but one sixty-fourth.

Imbalance is handled by sizing the all-to-all buffers to capacity, so tokens beyond an expert’s capacity are dropped or bypassed before dispatch, while unused buffer slots are sent as padding rows and discarded on arrival. The collective does not hang. It wastes bandwidth.

Overlap comes from chunking the dispatch and pipelining the chunks against expert compute, so the network is busy while the SMs are busy.

Ring all-reduce moves 2(N−1)/N times the message size per device, a symmetric pattern that does not depend on the data. All-to-all's cost depends on which device holds which expert and how the tokens fall, so it is data-dependent and its worst case is set by the hottest destination. That is why GShard, Lepikhin and colleagues in 2020, reads as much as a systems paper as a modeling one.

### Decode, prefill, and the memory budget

Decode involves two caches. The KV cache is per-token and per-layer, and it persists across decode steps. What does not persist is the set of expert weights resident in cache or shared memory on the previous step, because routing is recomputed per token and the selected experts change. Token one wants experts A and B, token two wants C and D, and the weights stream again.

A serving engine runs decode rounds many rows wide. For each layer, the bytes moved are the union of the experts selected by those rows, multiplied by the size of one expert. If all sixteen rows pick the same k experts, the union is k. If they pick disjoint sets, the union is 16k. Bytes per round therefore vary by a factor of 16, and sharing is what keeps the number near the low end.

A serving engine holds weights, caches and live streams in one resident set. Dividing the bus rate by the token rate gives an upper bound on bytes moved per token, which is what the bus would carry at full saturation. On an H100 the bus runs at 3,350 GB/s, so a single stream at a decode floor of 10.4 ms per token moves at most 35 GB per token.

Four concurrent streams share the weight read, so the per-token figure falls toward a quarter of that. A compute-bound machine would scale closer to 4× at concurrency 4, since a single stream leaves most SMs idle. Sublinear scaling is what a shared-bandwidth model predicts when the union of experts grows more slowly than the token count.

Prefill behaves very differently, and part of that is the prefix cache. When a workload shares a long system prompt, most prompt tokens never touch the weights: they hit the cache and skip the forward pass entirely. That inflates the apparent prefill-to-decode ratio well above what an uncached pass would show. Prefill is matrix-matrix work with high arithmetic intensity, decode is matrix-vector work bound by bandwidth, and the cache makes prefill look faster still.

Switch's coarse granularity was the obvious weakness, and DeepSeekMoE in January 2024 attacked it from two directions. The shared expert is always active, so the token-agnostic part of the feed-forward transform gets computed no matter what the router decides. The routed experts then model only the residual, token-specific part. Splitting each expert into m smaller ones with d_ff/m cuts the size of any single contribution.

Error is roughly the probability of a misroute times the magnitude of the contribution that gets missed. Segmentation shrinks the second factor by m. The shared expert shrinks the first, because the common component no longer depends on the choice. DeepSeek-V2 and V3 carry the design forward.

The KV pool holds 262,144 positions shared across 4 streams, so each stream gets 65,536 before admission overhead. Subtract the 32,768-token default reply budget, the 16 round rows and 2 rows of slack, and the per-stream prompt ceiling is 32,750 tokens.

Raising the pool to the model's native 1,048,576 positions costs 0.68 GiB per rank and lifts that ceiling to 229,358 tokens. That memory comes out of the same HBM budget the experts stream through at decode, over the same bus. Every expert you add takes memory that could have been a longer prompt.
