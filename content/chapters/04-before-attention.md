## Chapter 4: The bottleneck attention was invented to fix

By the end of 2014, neural machine translation had settled into a shape everyone used and a weakness everyone could see. The shape was the encoder–decoder. Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk and Bengio described it in a paper posted in June 2014; Sutskever, Vinyals and Le published a version of the same idea that September.

You feed the source sentence to a recurrent network one token at a time and let it run. At the end you have a single hidden state, a vector of a few hundred numbers. That vector is the entire sentence as far as the rest of the system is concerned. A second recurrent network starts from it and emits the translation, one token per step, feeding each emitted token back in.

### The fixed-vector bottleneck and its workarounds

The bottleneck lives inside the encoder's mechanism. In a plain recurrent network, at each step the network takes the current token's embedding, multiplies it by a weight matrix, multiplies the previous hidden state by another weight matrix, adds the two results, and squashes the sum through a nonlinearity. The new hidden state replaces the old one.

An LSTM or GRU does keep cell and gate state across steps. An LSTM carries a cell state \(c_t = f_t \odot c_{t-1} + i_t \odot g_t\) and a hidden state \(h_t = o_t \odot \tanh(c_t)\), while a GRU carries a single state with update and reset gates.

Those internal states persist, but the decoder still receives only the encoder's final hidden state or a small set of final states, not the sequence of intermediate annotations. Whatever the network knows about the sentence after reading the tenth word is compressed into that final vector, and the decoder has no direct access to the earlier states.

Two distinct failures follow as sentences get longer. The first is interference. Every step multiplies the state by a matrix and folds in a new token. Information about the first word has to survive that operation dozens of times, and each pass mixes it with everything else.

A related failure appears in the backward pass. Training pushes error backward through every step of the unrolled network, and each step contributes a Jacobian. For a scalar recurrence \(h_t = \tanh(w h_{t-1} + x_t)\), the derivative from the last step back to the first is \(\partial h_T/\partial h_1 = \prod_{t=2}^{T} w \tanh'(a_t)\). With \(w=0.5\) and \(\tanh'=0.8\) at each step, each factor is \(0.4\); over twenty steps the product is \(0.4^{19} \approx 2.7\times10^{-8}\). The earliest tokens receive almost no learning signal.

If \(w=2\) and \(\tanh'=0.8\), each factor is \(1.6\) and the product grows instead. Whether a Jacobian product shrinks or explodes depends on the norms and eigenvalues of the matrices involved, so the vanishing-gradient story is a tendency, not a universal law.

The second failure is capacity. A fixed vector has a fixed number of floats, and a sentence of five words and a sentence of fifty must both fit inside it. Take a hidden width of 256 floats. Five source tokens carry 1,280 floats of embeddings; fifty carry 12,800. The summary has 256 slots for either sentence. The decoder has no way to ask for a particular part of the source. It receives the summary or it receives nothing.

Sutskever, Vinyals and Le reported a crude workaround. They reversed the source sentence before feeding it. That places the first source word at the last encoder step, next to the first decoder step, so the gradient from the first target token to the first source word passes through fewer recurrent steps. It shortened the path for early source-target pairs and helped in their experiments. It was also an admission that the architecture had a distance problem.

### Bahdanau attention scores every annotation

Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio attacked that problem directly in a paper posted in September 2014 and presented at ICLR the following spring. Bahdanau's change fits in a paragraph. Stop discarding the encoder's intermediate states; keep every one of them and call them annotations.

Their encoder ran in both directions. A forward RNN read the source left to right, a backward RNN read it right to left, and the annotation at position \(j\) was the concatenation \(h_j = [\overrightarrow{h}_j; \overleftarrow{h}_j]\). If each directional state has width \(d\), then \(h_j \in \mathbb{R}^{2d}\). The decoder's initial state was set from the final backward state, often through a learned projection.

At each decoding step, compare the previous decoder state \(s_{i-1} \in \mathbb{R}^{d'}\) against every annotation and produce a score for each. The scoring function they chose is a small feedforward network. For decoder state \(s_{i-1}\) and annotation \(h_j\), the score is \(e_{ij} = v^\top \tanh(W s_{i-1} + U h_j)\), where \(W \in \mathbb{R}^{k \times d'}\), \(U \in \mathbb{R}^{k \times 2d}\), and \(v \in \mathbb{R}^{k}\) are learned.

That is a two-layer network evaluated once per pair of decoder step and encoder position, and its only job is to emit a single number saying how relevant that annotation is right now. The score uses the previous decoder state because the current state has not been computed yet.

A softmax turns the numbers into weights. Take three annotations scoring 2.0, 1.0 and 0.0. Exponentiating gives 7.389, 2.718 and 1.000, which sum to 11.107. Dividing gives weights of 0.665, 0.245 and 0.090. The context vector handed to the decoder is 0.665 times the first annotation plus 0.245 times the second plus 0.090 times the third.

Training pushes the score of whichever annotation would reduce the loss. If the decoder needs the verb it saw at position one, the gradient raises that score. Raise it to 4.0 while the others stay put. The exponentials are 54.598, 2.718 and 1.000, which sum to 58.316, and the weights become 0.936, 0.047 and 0.017. The distribution sharpens toward a hard choice without ever becoming one, and that is what keeps the whole operation differentiable.

To get the gradient through the softmax, let \(c_i = \sum_j \alpha_{ij} h_j\) be the context vector and let \(g = \partial L/\partial c_i\). Then \(\partial L/\partial \alpha_{ij} = g \cdot h_j\). Since \(\partial \alpha_{ij}/\partial e_{ik} = \alpha_{ij}(\delta_{jk} - \alpha_{ik})\), the score gradient is \(\partial L/\partial e_{ik} = \alpha_{ik}(g \cdot h_k - \sum_j \alpha_{ij} g \cdot h_j)\). The subtraction is a baseline that keeps the gradients across source positions summing to zero. That gradient then flows into \(W\), \(U\) and \(v\) through the tanh.

For source padding, set \(e_{ij} = -\infty\) before the softmax so padded positions receive weight zero. The context vector is concatenated with the previous target embedding \(y_{i-1}\) and fed into the decoder cell, so \(s_i = f(s_{i-1}, [y_{i-1}; c_i])\). The original formulation does not initialize the decoder with the context vector; initialization comes from the encoder's final backward state.

Bahdanau's scoring function is a small network rather than a dot product because the annotation and the decoder state emerge from different weight matrices, may have different widths, and live in coordinate systems that were never trained to agree. A dot product presumes the two vectors are already comparable coordinate by coordinate. The tanh network learns the comparison rather than assuming it, and that matters most when the two sides are unaligned.

### Luong's scoring functions and local attention

Thang Luong, Hieu Pham and Christopher Manning revisited the choice in a paper posted in August 2015 and presented at EMNLP. They set three scoring functions side by side.

- The dot product is \(e_{ij} = s_i^\top h_j\) and only applies when the vectors share a width.
- The general form is \(e_{ij} = s_i^\top W h_j\), which inserts a learned matrix between the two vectors and removes that width constraint at the cost of one matrix multiply.
- Bahdanau's additive form is the tanh network above.

Their experiments found the simpler scores competitive. They also introduced local attention, which predicts a single aligned position \(p_i\) for each decoder step and scores only a window from \(p_i-D\) to \(p_i+D\). With a source of 50 tokens and a window half-width of 2, each decoder step scores 5 positions instead of 50. The cost per step drops from \(O(m d)\) to \(O((2D+1)d)\), where \(m\) is the source length and \(d\) is the vector width.

### Why dot-product attention won on hardware

Hardware pushed the field from additive toward multiplicative scoring. One practical reason is that additive attention evaluates a tanh over every pair, and those evaluations are elementwise and memory-bound; they do not collapse into one large matrix multiplication. Dot-product and general attention are matrix multiplies.

For \(n\) decoder steps and \(m\) source positions, stack the decoder states into \(S \in \mathbb{R}^{n \times d'}\) and the annotations into \(H \in \mathbb{R}^{m \times 2d}\). A projected dot-product score matrix is \(S H^\top\), one GEMM producing an \(n \times m\) matrix.

Additive attention precomputes \(T = W S^\top \in \mathbb{R}^{k \times n}\) and \(U H^\top \in \mathbb{R}^{k \times m}\), which are also GEMMs, and then for every pair \((i,j)\) it forms \(T[:,i] + U[:,j]\), applies tanh, and dots with \(v\). The expensive part is not the projections but the \(n \times m \times k\) intermediate that no single GEMM can produce, because the tanh sits between the two reductions.

With \(n=20\), \(m=50\), \(k=128\) and \(d=512\), the two projections cost \(128 \times 20 \times 512 + 128 \times 50 \times 1024 \approx 7.86\) million multiply-adds, and the per-pair \(v\)-dot adds \(20 \times 50 \times 128 = 128{,}000\), for roughly 8 million in total. The dot product does \(20 \times 50 \times 1024 = 1{,}024{,}000\).

So additive is about 16 times the arithmetic here rather than orders of magnitude more; the exact ratio depends on n and m because the projection cost amortizes as the sequence lengths grow. The real penalty is the shape of the work: additive produces a \(k \times n \times m\) intermediate that is typically materialised and reduced. A fused per-pair implementation can avoid materialising the full tensor, but then it cannot be expressed as one large GEMM, while the dot product is one contiguous GEMM the hardware is built for.

The note that \(H\) has width \(2d\) reflects Bahdanau's bidirectional encoder, which concatenates a forward and a backward state. Luong's encoder was a unidirectional two-layer LSTM of width \(d\), so his \(H\) has width \(d\) and the projection arithmetic differs accordingly.

When Vaswani and colleagues built the transformer in 2017 they took the dot-product form and divided the result by the square root of the vector width. That scaling addresses dot-product variance. If the components of two independent \(d\)-dimensional vectors have variance \(\sigma^2\), their dot product has variance \(d\sigma^2\). Dividing by \(\sqrt{d}\) brings the variance back to \(\sigma^2\).

With \(d=512\) and \(\sigma^2=1\), raw scores have standard deviation about 22.6; scaled scores have standard deviation about 1. Large scores push the softmax into a region where its gradient is nearly flat. For scores 0 and 10, the softmax weights are \(4.5\times10^{-5}\) and \(0.99995\), and the derivative for the large weight is about \(4.5\times10^{-5}\). The scaling factor is a separate correction for the variance of a dot product, not an inheritance from Luong's general score.

Additive attention was dropped for reasons that had little to do with per-pair quality. A learned nonlinear comparison has a different inductive bias from a fixed inner product; it is not a strict expressiveness ordering. Additive attention lost ground because it could not be batched into one big multiply as cleanly as dot-product attention. The transformer's dot-product attention maps to dense matrix multiplies, which is why it became the default in that architecture.

### Attention weights are not explanations

Bahdanau's weights looked like alignments, and attention weights are sometimes read as explanations of what the model is doing. Philipp Koehn and Rebecca Knowles argued in their 2017 WMT paper on the challenges of neural machine translation that attention weights are a poor guide to what the model actually used, because they do not reliably behave like word alignments and can diverge sharply from what a human would call the correspondence. The weights are real numbers the model computed.

### The recurrence remained

What Bahdanau, Cho and Bengio did not do was remove the recurrence. The decoder still walked one token at a time and the encoder still read the source sequentially. They removed the bottleneck by letting the decoder consult every encoder state directly, and in doing so they made the cost of a translation grow with the product of source and target lengths.

The score matrix has \(n \times m\) entries, and each entry costs \(O(d)\) work, so the attention layer costs \(O(n m d)\). Take a source of 50 tokens, a target of 20, and width 512. The score matrix has 1,000 entries and costs about \(50 \times 20 \times 512 = 512{,}000\) multiply-adds for the scores, with a similar cost for the weighted sum. For self-attention, where source and target are the same length \(L\), the cost becomes \(O(L^2 d)\). The transformer kept the query-key-value lookup and replaced recurrence with self-attention, positional encodings, multi-head attention, residual connections, and layer normalization.
