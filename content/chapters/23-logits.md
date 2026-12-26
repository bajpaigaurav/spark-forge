## From a vector to a word

A transformer's last block leaves a vector in the residual stream. The model still has to turn that vector into a token. The final linear map and the softmax that follows are the narrow gate a prediction passes through, and they have changed less than the blocks behind them.

### The head as a matrix of token directions

In 2003 Yoshua Bengio, Réjean Ducharme, Pascal Vincent and Christian Jauvin published "A Neural Probabilistic Language Model". They replaced n-gram lookup tables with a dense vector for context, multiplied that vector against a matrix with one row per vocabulary word, and turned the scores into a probability distribution.

The output matrix and the softmax that follows it remain the final stage in the standard decoder-only transformer language model. Variants exist. Sampled softmax handles large vocabularies by scoring a subset of candidates, mixture-of-experts architectures change where parameters sit, and some models replace softmax with other normalizers. The core pattern is still a vector multiplied by a vocabulary-sized matrix and normalized into probabilities. Two decades of work changed what produces the vector. The final readout has changed less than the blocks that produce it.

A decoder-only transformer processes a sequence through blocks. Each block reads a residual stream, runs attention over earlier positions, applies a feedforward update, and writes back into the stream. The residual stream is a vector per position, and its width is d_model. Attention lets a position mix information from previous positions.

By the time the final block finishes, the stream holds a vector h at the last position. For a batch of B sequences with T positions, the final hidden states form a B by d_model matrix after selecting the last non-padding position of each sequence.

The head is a matrix W with V rows and d_model columns, where V is the vocabulary size. Most modern heads omit a bias. If one is present, it is a vector b of length V. The logits are s = h W^T, a vector of length V. For batch input, the same product gives a B by V matrix. Row w of W is a direction in the same d_model space as h. The dot product h·W_w measures how far h points along that direction.

Training shapes those directions through cross-entropy. For a target token y, the loss is L = -log p_y = -s_y + log Σ_j exp(s_j). The derivative with respect to logit s_j is p_j - 1[j=y]. With rows W_j, the derivative with respect to W_j is (p_j - 1[j=y]) h. The derivative with respect to h is Σ_j (p_j - 1[j=y]) W_j.

A gradient step with learning rate η changes W_y by η(1-p_y)h when y is the target. That step moves row y toward the hidden state that predicted it. Non-target rows move away from h by η p_j h. The same step moves h toward W_y and away from the other rows.

Over many examples, row y becomes aligned with the hidden states that tend to precede token y. A token scores high because its row points along the direction the model has learned to write when that token should come next. The head is a set of directions. Training sets them, and grammar or facts live in the residual stream that produces h.

### The vocabulary and tied embeddings

The row count is fixed by the tokenizer before training begins. Byte-pair encoding, applied to machine translation by Sennrich, Haddow and Birch in 2016, starts from characters and repeatedly merges the most frequent adjacent pair. SentencePiece, from Kudo and Richardson in 2018, applies a similar merge or unigram model to raw text, uses a marker for spaces, and can fall back to bytes for unseen characters when byte fallback is enabled; otherwise they map to an unknown token. Both produce a fixed list of token IDs.

Special tokens such as beginning-of-sequence, end-of-sequence, padding, and chat markers occupy their own rows. Row i of W corresponds to token ID i.

Swapping tokenizers changes the segmentation and the ID-to-string mapping, so row i no longer means the same token. The embedding matrix must be rebuilt: rows for tokens shared with the old vocabulary can be copied over by token string, new rows must be initialized, and the model usually still needs retraining or fine-tuning because the new vocabulary changes the input distribution. A model can be retrained. A vocabulary is a commitment.

The matrix is often tied to the input embedding. Press and Wolf made the case in 2016 in "Using the Output Embedding to Improve Language Models". Let E be the input embedding matrix, also V by d_model. If W is tied to E, then the score for candidate w is h·e_w. The same vector e_w is written into the residual stream when w appears as input and read out as a direction when w is a candidate output. Training therefore shapes one set of vectors to serve both roles.

The geometry here is the arrangement of token vectors in d_model space. Angles and distances between e_w and e_v determine both how the model represents input tokens and how it scores output tokens. With separate matrices, input rows and output rows can settle into different arrangements. With tied rows, the two roles share one arrangement, and the gradient to e_w receives contributions from both the input lookup and the output head.

Press and Wolf reported perplexity improvements in their experiments. The choice remains architecture-specific. The parameter saving is concrete. With V = 50,000 and d_model = 4,096, the head alone has 50,000 × 4,096 = 204,800,000 parameters. Tying removes that entire block from the parameter count, about 205 million parameters.

### Softmax and the arithmetic of the head

Logits are unbounded real numbers. Softmax exponentiates each score and divides by the sum. Suppose the head returns three scores, 2, 1, and 0. The exponentials are e² ≈ 7.389, e ≈ 2.718, and 1. Their sum is about 11.107. The probabilities are about 0.665, 0.245, and 0.090.

Shift all three scores down by 2 and the distribution is identical because the same factor cancels from every term. Only the gaps between scores matter. Exponentiation makes every score positive and exaggerates differences. A gap of one in logits becomes a factor of e in probability space. A gap of ten becomes e¹⁰, about 22,026 to 1. Implementations subtract the largest logit before exponentiating. That leaves the distribution unchanged and keeps the exponentials from overflowing.

The head has a concrete arithmetic cost. For each token, the matrix-vector product h W^T performs d_model × V multiply-adds, or 2 d_model V FLOPs, before the softmax normalizer. At d_model = 4,096 and V = 50,000, this gives 204,800,000 multiply-adds per token. A transformer layer at the same width with a 4d feedforward block performs about 12 d_model² multiply-adds in its linear projections, which is about 201,300,000.

The head is comparable in arithmetic to one layer. Its parameter count is also comparable. In small models with large vocabularies, the head can be one of the largest parameter blocks. In large models with small vocabularies, it can be smaller than a layer. The comparison is d_model V against the layer's 12 d_model². Weight tying is attractive because it removes the head's parameter block without removing its arithmetic.

### The head as a fixed interface

The head maps a d_model vector to V scores, and its matrix has d_model × V parameters. That can be a large block, sometimes comparable to a transformer layer and sometimes larger. The real constraint is readout. Everything the model has built in the residual stream must be legible through one linear map and a softmax.

Whatever the model knows about syntax, arithmetic, or reference has to become a direction before the softmax can act on it. The softmax is where the model commits. Before it, the vector could still support many continuations. After it, there is a distribution, and a decoding rule has to choose.
