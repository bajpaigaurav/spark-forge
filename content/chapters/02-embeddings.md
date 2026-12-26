## Chapter 2: A vector is a coordinate, not a meaning

The tokenizer hands the model an integer, and that integer is a name badge. Byte-pair encoding builds it in a fixed order. Training starts with 256 single-byte symbols, then repeatedly counts adjacent pairs across the corpus, merges the most frequent pair into a new symbol, and assigns that symbol the next free id.

A token produced by an early merge gets a low number. One assembled late gets a high number. The id records when a merge happened and nothing else. The id for "cat" is not close to the id for "kitten," and the id for "the" sits wherever the merge order dropped it. Nothing in the number is ordered, weighted, or comparable to anything else.

### The token id carries no geometry

So the first operation in every language model throws the integer away and replaces it with a vector.

The obvious construction is one-hot. Give the vocabulary a hundred thousand entries, and each token becomes a list of a hundred thousand numbers, all zero except a single one at the token's own position. The dot product of two distinct one-hot vectors is exactly zero, because no position holds a one in both. Every word is equally unrelated to every other word.

A linear layer over one-hot inputs does have a gradient. Feed it "cat" and the row at cat's index receives a nonzero update. That row moves. What the loss never does is compare two input rows. "Cat" and "kitten" are trained against separate output slots, and no term in the objective pulls their input rows toward each other. Each row learns a private association with the output vocabulary. The table stays a lookup, and no geometry forms.

The dense representation is the same linear layer viewed as a lookup table: one row per vocabulary entry, each row a few thousand numbers wide, learned rather than assigned. The geometry comes from training those rows under a shared prediction objective, not from replacing one-hot with dense.

Yoshua Bengio and colleagues did this in 2003 in "A Neural Probabilistic Language Model" (JMLR), learning a distributed representation for each word as a side effect of predicting the next one. Ronan Collobert and Jason Weston made the representation the point in 2008 in "A Unified Architecture for Natural Language Processing" (ICML). Tomas Mikolov and colleagues at Google turned it into a standard tool in 2013 with "Distributed Representations of Words and Phrases and their Compositionality" (NIPS).

### Scoring pairs with dot products and softmax

The dot product of two vectors is the sum of their coordinatewise products. It is a single number that grows when the vectors point the same way. The softmax turns a list of scores into a probability distribution by exponentiating each score and dividing by the sum of all the exponentials.

The skip-gram objective explains why the resulting geometry is useful. Take a sentence, pick a center word, then pick a context word from a window around it. The model keeps two vectors per vocabulary item, one for when the word is the center and one for when it is context, and scores the pair with their dot product. Write v_c for the center vector and u_o for the context vector.

A softmax over the whole vocabulary would turn the score into a probability. The denominator needs one exponential per vocabulary entry for every training pair. At fifty thousand tokens and a few billion pairs, that is on the order of a hundred trillion exponentials.

Negative sampling avoids the denominator. For each real center-context pair, draw a handful of words from the corpus, label them noise, and train a binary classifier. The negatives come from the unigram distribution raised to the 0.75 power, which dampens the dominance of "the" and "of" without flattening the distribution entirely. With k negatives the loss for one pair is

L = -log σ(v_c · u_o) - Σ_{i=1}^{k} log σ(-v_c · u_{n_i})

where σ is the logistic function. The cost per pair is k+1 sigmoid evaluations instead of fifty thousand exponentials. With k=5 that is a factor of roughly eight thousand.

The gradient on the positive term is what pulls the two vectors together. Differentiate L with respect to u_o and you get -(1-σ(v_c·u_o)) v_c. A worked example makes the update concrete:

- Start with v_c = (0.5, -0.2) and u_o = (0.3, 0.4).
- The score is 0.15 - 0.08 = 0.07, and σ(0.07) = 1/(1+e^{-0.07}) = 0.517. The positive loss is -ln(0.517) = 0.659.
- The gradient with respect to u_o is -0.483 × (0.5, -0.2) = (-0.241, 0.097).
- With a learning rate of 0.1, stochastic gradient descent updates u_o ← (0.3, 0.4) - 0.1 × (-0.241, 0.097) = (0.324, 0.390).
- The new score is 0.162 - 0.078 = 0.084, higher than before. The context vector has moved toward the center vector. The negative terms do the reverse, pushing noise vectors away.

Over billions of pairs the geometry settles. At equilibrium the positive gradient and the summed negative gradients balance. Then v_c is pulled toward a frequency-weighted combination of the context vectors it actually co-occurred with, corrected by the negative-sampling term over frequency-sampled non-contexts, not simply their average. Words that keep turning up in the same neighborhoods end up with similar averages, so their vectors point in similar directions. "Cat" and "kitten" share contexts, and their vectors converge because they are pulled toward the same mean.

### Other routes to the same geometry

Jeffrey Pennington, Richard Socher and Christopher Manning reached a similar geometry in 2014 from the opposite direction. GloVe, published at EMNLP as "GloVe: Global Vectors for Word Representation," factorizes a word-word co-occurrence matrix instead of running a prediction task. Its objective is a weighted least-squares fit to the log of the co-occurrence counts, and the vectors it produces behave much like word2vec's. Two routes arriving at the same place suggest the geometry tracks language use rather than the algorithm.

Piotr Bojanowski and colleagues added a third route with fastText, "Enriching Word Vectors with Subword Information," which went up on arXiv in 2016 and appeared in TACL volume 5 in 2017. Each word's vector is the sum of vectors for its character n-grams, for n from 3 to 6, plus a vector for the whole word.

"Running" is the sum of the vectors for <ru, run, unn, nni, nin, ing, ng>, with angle brackets marking word boundaries, plus a vector for the whole word. A word never seen in training still gets a vector, assembled from whatever n-grams it shares with known words. That is why morphology leaks into fastText's geometry, and why it handles rare and misspelled tokens better than a pure lookup table.

### Cosine similarity and the anisotropic cone

Once you have vectors, you need a way to compare them. Cosine similarity is the dot product divided by the product of the two lengths.

- Take a = (3, 4) and b = (4, 3). The dot product is 12 + 12 = 24, both lengths are 5, and the cosine is 24/25 = 0.96.
- Scale a by ten to (30, 40). The dot product with b is 120 + 120 = 240, the lengths are 50 and 5, and the cosine is 240/250 = 0.96. Length changed by a factor of ten and the angle did not move.
- Compare a with c = (0, 5). The dot product is 20, the lengths are 5 and 5, and the cosine is 0.8, an angle of about 37 degrees.

Training with an unnormalized dot product lets frequent words drift to large magnitudes, because a big vector scores high against everything. Cosine discards the length and keeps the angle.

Two random words from a trained table do not give a cosine near zero. They give something comfortably positive. Kawin Ethayarajh measured this in 2019 in "How Contextual are Contextualized Word Representations?" (EMNLP) and confirmed the pattern across layers of several models. The name for it is anisotropy. The vectors occupy a narrow cone rather than filling the space around the origin.

A toy table shows the mechanism. Let the mean vector of the table be m = (1, 1), and let two rows be a = (1.6, 1.05) and b = (1.05, 1.6).

- Their dot product is 1.68 + 1.68 = 3.36. Each length is √(2.56 + 1.1025) = 1.914, so the cosine is 3.36/3.662 = 0.917.
- Now subtract m from both. The rows become a' = (0.6, 0.05) and b' = (0.05, 0.6).
- The dot product is 0.03 + 0.03 = 0.06, each length is √0.3625 = 0.602, and the cosine is 0.06/0.3625 = 0.166.

Same two words, same table, and the similarity fell from 0.917 to 0.166 once the shared component came out.

Where does the shared component come from? Negative sampling draws its negatives from the unigram distribution raised to the 3/4 power. The exponent flattens the distribution somewhat, but frequent words still dominate. Every center vector is pushed away from the same small set of very frequent words. That push adds a common direction to the whole table. The softmax denominator does something similar, since every prediction is normalized against the same vocabulary. Frequent words dominate both terms, and their direction spreads to everything else.

The fix is unglamorous and takes two steps. First, compute the mean of all rows and subtract it from every row. Second, compute the top few principal components of the centered table and remove each vector's projection onto them, v' = v - Σ (v · p_i) p_i over the components you keep. Mu and Viswanath published this recipe in 2018 as "All-but-the-Top" (ICLR). To check whether it worked, sample ten thousand random word pairs, record the mean cosine before and after, and watch it fall toward zero.

### Analogies and the embedding table

The parallelogram is the standard demonstration. Take man = (1.0, 0.2), woman = (0.9, 0.7), king = (0.8, 0.1), queen = (0.7, 0.6). The offset from man to woman is (-0.1, 0.5). Add it to king and you get (0.7, 0.6), which is queen exactly, so the cosine between the query and queen is 1.0.

The arithmetic works because the training data made the two offsets nearly parallel. Anna Rogers, Aleksandr Drozd and Bofang Li showed in 2017, in "The (too many) problems of analogical reasoning with word vectors" (*SEM), that the result is fragile. They took the standard analogy test set, added small random perturbations to the vectors, and re-ran the ranking. Accuracy fell sharply, a warning about reading too much into any single nearest neighbor.

A second piece of housekeeping is about memory rather than linguistics. A transformer needs two matrices that touch the vocabulary. The input embedding E has shape V × d, where V is the vocabulary size and d is the model width. The output projection W has shape d × V, turning the final hidden vector h into a score per vocabulary item. If W = Eᵀ, the logits are h Eᵀ, which is the dot product of h with every row of E.

Press and Wolf described the trick in a 2016 preprint published at EACL 2017, "Using the Output Embedding to Improve Language Models," and Inan and colleagues proposed it independently in a 2016 preprint that appeared at ICLR 2017, "Tying Word Vectors and Word Classifiers."

Tying changes the gradient. The embedding lookup contributes a scatter of the incoming gradient into the rows that appeared in the batch. The output projection contributes an outer product of the logits gradient with h, transposed back into the same shape. Both land on E and sum. The direction that means "cat" when the model reads is the direction that scores "cat" when it writes, and both losses shape it.

The savings are easy to count. GPT-2 small has V = 50,257 and d = 768, so the embedding matrix holds 38,597,376 parameters. GPT-2 ties its matrices, and its published 124 million parameters already count that matrix once.

Untie them and the model would carry a second copy of the same 38.6 million. The total would rise from about 124 million to about 163 million, so tying saves roughly 24 percent of the untied weight count. Not every model ties. LLaMA-7B has V = 32,000 and d = 4,096, an embedding of 131 million parameters, and it leaves the two matrices untied.

Training the transformer table works differently from training word2vec. The embedding is optimized by the language-modeling loss, and the gradient reaches only the rows for tokens that appear in the batch. A batch of B sequences of length T touches at most B × T rows out of V, so the update is sparse.

The row itself stays static. What changes across sentences is the output of the block stack, where attention mixes projected hidden states derived from those rows. "Bank" gets the same input row in both sentences, and a different contextual vector at the end, because the surrounding tokens pull different rows into the mix.

Computationally the lookup is a gather. Multiplying a one-hot row by the table selects one row and adds a row of zeros. Every implementation notices this and indexes directly into a contiguous array. The memory cost is exactly V × d × bytes, with no sparsity tricks available. A vocabulary of 128,256 against 4,096 dimensions comes to 525,336,576 numbers. At two bytes each that is about 1.05 GB, and at four bytes it doubles.

Vocabulary size is a design decision with teeth. Multilingual models pay for their coverage partly in this currency. Larger vocabularies also raise output-layer and optimizer memory and softmax compute, and tokenizer fertility affects sequence length.

### What cosine actually measures

Nearest-neighbor and cosine benchmarks measure distributional overlap, not meaning. A high cosine says two vectors were pulled toward similar context averages. It does not say the model understands either word. Report the postprocessed number, the sample size, and the model.
