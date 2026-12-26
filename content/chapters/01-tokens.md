## Chapter 1: Text is not numbers yet

Ask a language model to add 1234 and 5678. It often gets the answer wrong in a way that looks less like faulty reasoning and more like a transcription error.

The cause sits upstream of every weight in the network. A model never sees the string you typed. It sees a sequence of integer token IDs. Each ID indexes a row in an embedding matrix whose shape is vocabulary size by model width. At the other end, an output projection maps the final hidden vector back to a score for every vocabulary entry. Those weights are often stored in fp16, two bytes per parameter.

Before any matrix multiply happens, a tokenizer turns text into those IDs. Byte-level tokenizers first encode the text as UTF-8 bytes; character-level BPE, as in Sennrich et al., works on Unicode characters. UTF-8 is a variable-width encoding. ASCII characters take one byte, many accented and Cyrillic characters take two, and emoji can take four. The tokenizer turns that byte stream into pieces that trade sequence length against vocabulary size, and the model inherits every choice in that trade.

None of those choices is linguistic. A tokenizer built for compression has no idea what a digit or a word means, and its choices surface later as arithmetic failures, expensive non-English text, and glitch tokens. This chapter follows them from a 1994 compression paper to the vocabulary a model indexes today.

### A compressor becomes a tokenizer

Byte-pair encoding was not invented for language models. Philip Gage published it in the *C Users Journal* in 1994 as "A New Algorithm for Data Compression."

Take a stream of symbols. Count every adjacent pair. Find the pair that occurs most often. Replace every instance of that pair with a new symbol that did not previously exist. Repeat. Each round replaces every occurrence of that pair with the new symbol, shrinking the stream by one symbol per occurrence, and adds exactly one entry to the dictionary. After enough rounds the stream is much shorter than what you started with. The procedure knows nothing about grammar, morphology, or meaning.

For twenty-one years it stayed a compressor. In 2015 Rico Sennrich, Barry Haddow, and Alexandra Birch were building a neural machine translation system and hit a wall. Their model produced output one word at a time from a fixed vocabulary, and any word outside it became a single unknown token. Rare names, compounds, inflections, and loanwords all collapsed into that symbol. They borrowed Gage's algorithm, ran it on the training corpus, and let the model work on subword units instead of words. Frequent words stayed whole, and rare words split into pieces the model had already seen.

The paper was called "Neural Machine Translation of Rare Words with Subword Units," and it ran its experiments on the WMT 2015 shared translation task. It appeared at ACL 2016. Subword tokenization became a standard part of neural translation and later language-model pipelines.

### The merge loop and rank order

Almost every strange behavior downstream traces back to this merge procedure. Start with a corpus and a base alphabet. The original formulation used characters; the byte-level variant uses the 256 possible byte values.

Count adjacent pairs across the whole corpus. Suppose the pair `e` followed by `r` is the most frequent. Write a merge rule, "e r → er," give it rank zero, and rewrite the corpus so every `er` is a single symbol. Recount the pairs, find the next most frequent one, and write rank one. Do this tens of thousands of times. The ordered list of merges is the tokenizer. Nothing in the process consults meaning.

A small corpus makes the mechanics concrete. Take `low` five times, `lower` twice, and `lowest` once, with an end-of-word marker `</w>` on each word. The initial symbols are:

- `l o w </w>` five times
- `l o w e r </w>` twice
- `l o w e s t </w>` once

The pair `l o` occurs eight times, and so does `o w`. A deterministic tie-break such as lexicographic order picks `l o` for rank 0 and rewrites every `l o` as `lo`. The corpus becomes `lo w </w>`, `lo w e r </w>`, and `lo w e s t </w>`.

Now `lo w` occurs eight times, so rank 1 is `lo w → low`. The corpus becomes `low </w>`, `low e r </w>`, and `low e s t </w>`.

The pair `low </w>` occurs five times, so rank 2 is `low </w> → low</w>`. Next `low e` occurs three times, so rank 3 is `low e → lowe`. Both `lowe r` and `r </w>` occur twice; lexicographic order picks `lowe r` for rank 4. Then `lower </w>` occurs twice for rank 5. That ordered list is the tokenizer.

At inference time the loop is short. For rank r from 0 to N-1, scan the current symbols left to right. Whenever the current pair matches that rank's pair, replace it with the merged symbol. Continue until no rule applies.

Rank order matters because merges can conflict. Suppose rank 0 is `a b → ab` and rank 1 is `b c → bc`. On the unseen string `abc`, rank order produces `ab c`. A longest-match-first pass could produce `a bc`. The ranks decide which merge wins.

On the unseen word `lowest`, the same loop applies rank 0 to get `lo w e s t </w>`, rank 1 to get `low e s t </w>`, rank 3 to get `lowe s t </w>`, and then stops when no later rule matches. The final pieces are `lowe`, `s`, `t`, and `</w>`. The model has never seen `lowest` as a whole word, but it knows every piece in it.

### Byte-level BPE and SentencePiece

Byte-level BPE, introduced with GPT-2 in 2019 by Radford and colleagues, changed the base alphabet from characters to bytes. That matters because 256 byte values cover every string that can exist, including emoji, Cyrillic, and broken UTF-8. There is no unknown token, ever. GPT-2's vocabulary of 50,257 decomposes exactly into 256 base byte tokens, 50,000 learned merges, and one end-of-text marker.

Before BPE runs, a pre-tokenization regex splits text into chunks. GPT-2's regex groups contractions, letter runs with an optional leading space, number runs, punctuation, and whitespace. Llama 3's regex, described by Dubey and colleagues in 2024, differs in the number branch. It groups digits in runs of up to three, so `1234` is offered to BPE as `123` and `4`. GPT-2's regex groups all consecutive digits into one chunk, so `1234` is offered as a single unit. The regex decides what the merge model is allowed to see. The learned merges decide whether that unit becomes one token.

Special tokens such as beginning-of-sequence, end-of-sequence, padding, and unknown markers are reserved before pre-tokenization and are never split by merges. At inference time, production byte-level tokenizers first split the input into chunks via pre-tokenization and handle special tokens. They then apply the merge rules in rank order, greedily and left to right, within each chunk. Merges are not applied across chunk boundaries.

SentencePiece, published by Taku Kudo and John Richardson at Google in 2018, attacked a different annoyance. Character-based and byte-based tokenizers still needed a pre-tokenization step that split on whitespace. Whitespace splitting is a language-specific decision. It breaks for Chinese and Thai and is awkward for anything with unusual spacing. SentencePiece treats the raw input as a stream of characters after normalization and represents a space with a visible marker, conventionally `▁`. Whitespace becomes an ordinary symbol the algorithm can merge across, and decoding replaces `▁` with a space.

Normalization can change the string before tokenization, for example by applying Unicode compatibility rules, so round-tripping is not always byte-identical. SentencePiece supports byte fallback, which encodes any character outside the vocabulary as a sequence of UTF-8 byte tokens such as `<0xE4>`. That keeps the tokenizer reversible even for rare scripts.

It also supports two training algorithms. BPE learns an ordered merge list. Unigram starts with a large candidate vocabulary, assigns each piece a probability, and prunes pieces that contribute little likelihood until the vocabulary reaches the target size. Segmentation then chooses the most probable sequence of pieces. T5 and many open-weight families, including Llama 1 and 2, use SentencePiece or a descendant. Llama 3 switched to a tiktoken-style byte-level BPE tokenizer.

### The vocabulary-size trade

Vocabulary size buys shorter sequences and costs parameters. A larger vocabulary compresses text into fewer tokens. That shrinks the attention matrix, since attention cost grows with the square of sequence length, and it shortens generation, since every token produced needs a full forward pass. The price is paid at the two ends of the network. The input embedding table has one row per vocabulary entry, and the output projection has one column per entry.

Llama 3 uses 128,256 tokens. At a model width of 4,096 and two bytes per weight, the embedding table alone is 128,256 × 4,096 × 2 = 1,050,673,152 bytes, just under a gibibyte. The untied output projection is the same size again. GPT-2's 50,257 entries at the same width would cost 411,705,344 bytes each. Meta accepted roughly two and a half times the embedding cost in exchange for shorter sequences and better compression of non-English text, which had been a weakness of Llama 2.

The attention saving follows from a stated workload rather than a measured one. Take a prompt of 131,072 tokens, the context length the book uses elsewhere. Attention work over a prompt scales with the square of that length. Halving the token count cuts attention work to a quarter.

Generation savings are different. With KV caching, each new token attends to the current context, so attention cost per generated token grows with context length. The main saving from fewer output tokens is fewer forward passes. Take a reply of 600 generated tokens, where each generated token needs a forward pass. A 10% reduction removes about 60 forward passes per request. Those savings are real, but they are paid for with embedding parameters and with a vocabulary that must be trained on a corpus broad enough to cover the languages you care about.

### Fertility and digit composition

Fertility is the average number of tokens a tokenizer spends per word, and it is not constant across languages. English sits comfortably. A language with rich inflection, or one written in a script that the merge process rarely encountered during tokenizer training, can cost more tokens for the same content.

A byte-level example shows the worst case. The English sentence "The quick brown fox jumps over the lazy dog." is 44 UTF-8 bytes. With no merges, byte-level BPE spends 44 tokens on it. A 44-character Cyrillic sentence starts at 88 bytes, because Cyrillic characters take two bytes in UTF-8, so before merges it costs twice as many tokens. Merges trained mostly on English may not cover those Cyrillic pairs, so the gap can persist. The same context window then holds less text, the same request costs more, and the model's effective capacity in that language is lower.

Arithmetic fails for a related structural reason. If `1234` is a single token, the model has no access to the digits `1`, `2`, `3`, `4` as separate objects. Gradient updates touch the embedding row for that whole numeral, and the model has no explicit digit-level token positions to compose over. Its embedding can still encode digit-related features internally, but without separate digit subpieces, learning digit-wise procedures and generalizing to unseen numerals is substantially harder.

Llama 3's regex groups digits in runs of up to three, so `1234` is offered as `123` and `4`; `5678` is offered as `567` and `8`. That gives the model repeated digit subpieces across many numbers and a chance to learn position-dependent digit operations. The tokenizer change does not guarantee arithmetic, but it changes what the model can learn compositionally.

### Glitch tokens and trailing spaces

There are also glitch tokens. In 2023 Jessica Rumbelow and Matthew Watkins cataloged tokens in GPT-3's vocabulary that produced bizarre behavior when prompted. `SolidGoldMagikarp` became the famous example. The tokenizer is trained on one corpus, and the model on another. A token can survive into the final vocabulary because it was frequent in the tokenizer's data, then never appear in the model's training data at all.

If input and output embeddings are untied, the input-embedding row for a token that never appears in the context receives no input-side gradient. But the softmax denominator still gives every output row a small nonzero gradient, and with tied embeddings the shared row is updated. So such a row is typically under-trained rather than frozen at initialization.

In practice the boundary is blurrier than that. Rumbelow and Watkins reported only that these tokens had very little involvement in training. Later work by Land and Bartolo in 2024 characterized glitch tokens as under-trained rather than untouched, using embedding norms as the indicator. Either way, the row is a slot in the table pointing at noise, and the model has no idea what to do when you hand it one.

GPT-2-style byte-level BPE tokenizers attach an optional leading space to the following word chunk, so `hello` and ` hello` are different token strings with different embeddings. A prompt that ends in a trailing space is asking the model to predict a continuation from a token boundary it did not expect. If an API normalizes trailing whitespace before tokenization, the final token changes before the model sees it, and the continuation shifts.

### Training the tokenizer is a data decision

Tokenizer training corpus selection is its own design decision. The corpus should sample the distribution the model will serve, with enough balance across languages and scripts that common pairs get merges. Deduplication matters because repeated text inflates pair counts. Normalization matters because it decides which strings are equivalent.

Evaluation should go beyond fertility. Bits-per-byte on held-out text normalizes cross-entropy by UTF-8 bytes and lets you compare tokenizers with different vocabularies. Round-trip decoding checks reversibility. Downstream task accuracy checks whether the pieces preserve the distinctions the model needs.

A common recipe is byte-level BPE or SentencePiece, vocabulary in the tens of thousands to low hundreds of thousands, digit grouping chosen deliberately, and tokenizer training data balanced across languages. A tokenizer is a compression scheme with a vocabulary-construction procedure (a BPE merge list or unigram probabilities) and a normalization policy. Every model built on top of it inherits the choices made by whoever ran the merge loop. The embedding table the next chapter opens is indexed by these arbitrary pieces, not by words.
