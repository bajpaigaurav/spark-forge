## 28. Splitting a model across devices

A model that does not fit on one device has to be cut somewhere. Where you cut decides where the communication goes. Cut through the layers and you get pipeline parallelism, which sends activations between stages and leaves devices idle during fill and drain. Cut through the matrices and you get tensor parallelism, which keeps every device busy and pays for it with collectives inside every block. Megatron-LM’s 2019 paper named the two halves of the tensor-parallel pattern f and g. GPipe, from Huang and colleagues in 2019, introduced the micro-batch schedule that made pipeline parallelism usable.

### Column-parallel f and row-parallel g

Tensor parallelism starts with a linear layer computing y = xW. Let x have shape B×H, where B is the batch of tokens and H is the hidden width. Let W have shape H×K. Split W by columns into N slices W_i of shape H×(K/N). Rank i computes y_i = xW_i, which has shape B×(K/N). The full output is the concatenation of the y_i along the feature dimension. No rank needs another rank’s y_i to form its own slice, so the forward pass has no collective. Megatron-LM calls this f.

The next layer projects back down. Let its weight V have shape K×M. Split V by rows into N slices V_i of shape (K/N)×M. Rank i computes z_i = y_i V_i, which has shape B×M. The true output is z = sum_i z_i. Each rank holds a partial sum over its slice of the input features, so the forward pass needs an all-reduce sum across ranks. Megatron-LM calls this g.

### Two all-reduces per block and their volume

An f layer followed by a g layer has one all-reduce at the end of the pair. A transformer block contains two such pairs. The QKV projection is column-parallel f, and the attention output projection is row-parallel g. The MLP up-projection is column-parallel f, and the down-projection is row-parallel g.

That gives two all-reduces per block in the forward pass; during training, backward through each f layer adds another all-reduce, for four per block per training step.

The count of collectives per block is fixed at two, so the total count grows linearly with the number of blocks L. The volume per collective depends on B, H, and the number of tensor-parallel ranks N.

For a ring all-reduce over N ranks, each rank sends 2(N−1)/N times the B×H partial-sum matrix per collective. At N=2 that is B×H elements sent per rank per collective. At N=8 it is 1.75 B×H. A tree all-reduce trades that volume for log N latency. The per-layer cost is fixed in count but not in volume as N grows.

### The per-collective latency budget

The cost has a latency part and a volume part. Every device must wait for every other device before the next block can begin, and a round trip does not shrink when you add more compute at either end. At decode batch sizes of a few tokens the all-reduce volume is small. At prefill batch sizes of thousands it is not, which is why prefill and decode stress tensor parallelism differently.

A concrete decode rate puts the latency part in proportion. A 70B model at four bits reads 35 GB of weights per token, and on an H100 at 3,350 GB/s that sets a floor of 10.4 ms per decode step.

A 32-block model runs two collectives per block, so 64 collectives per forward pass. The budget per collective is 10.4/64 = 0.1625 milliseconds. If the link’s round trip is above that, the schedule cannot reach the memory-bound floor. The forward pass would spend its whole budget waiting. A slower interconnect does not just add latency, it changes which phase is the constraint.

### Pipeline stages and the micro-batch bubble

Pipeline parallelism avoids the per-block barrier by putting whole layers on each rank. Rank 0 holds layers 0 through k−1, rank 1 holds the rest, and the only communication is rank 0 handing rank 1 the activations for the tokens it has just processed. That is a point-to-point send rather than a barrier.

The volume per send is B_micro×S×H values, where B_micro is the micro-batch size, S is the sequence length, and H is the hidden width. For M micro-batches and P stages, the step has M(P−1) sends. That volume is small compared with tensor parallelism’s per-block collectives, but it is not zero.

The naive pipeline is miserable, because rank 1 sits idle while rank 0 works and rank 0 sits idle while rank 1 works. GPipe mitigates it by splitting the batch into micro-batches. Rank 0 can start micro-batch 2 while rank 1 is still chewing on micro-batch 1, and in steady state every rank has something to do only when M is large enough relative to P, roughly M ≥ P. At decode batch sizes of a few tokens M is small, so the bubble stays large.

What remains is the fill and drain at the two ends of the step, which everyone calls the bubble. With P stages and M micro-batches the pipeline takes M + P − 1 slots, of which P − 1 are bubble. The idle fraction is (P−1)/(M+P−1). Four stages and eight micro-batches leave 3 of every 11 slots idle. Sixteen micro-batches leave 3 of every 19. Doubling M cuts idle time by well under half.

PipeDream, from Narayanan and colleagues later in 2019, made its contribution on memory. GPipe’s schedule keeps every in-flight micro-batch’s activations alive, so raising M raises memory. PipeDream’s 1F1B schedule alternates one forward pass and one backward pass per rank. The steady state holds only a bounded number of micro-batches, so activation memory does not grow with M. That made deep pipelines practical rather than a scheduling curiosity.

The trade is coarse. Each rank holds whole layers, so with two devices each holds half the model. A layer count that does not divide evenly forces you to imbalance the stages. Tensor parallelism is finer, because it splits inside each matrix, but it demands that head counts and hidden widths divide by the device count too. Neither is free of arithmetic constraints.

### Message counts, sequence parallelism, and expert parallelism

Pipeline parallelism sends M(P−1) messages per direction per step, so 2M(P−1) total. Tensor parallelism issues 4L collectives per micro-batch, so 4LM collective operations per step. With P=2 and L=32, tensor parallelism issues 64 collective operations for every pipeline send, before counting the extra rounds a ring all-reduce uses when N is larger than two. That is tens of times more collective operations, not orders of magnitude in every case.

The cutoff for tensor parallelism is a per-collective budget set by the link and the workload, not a fixed number. It moves with the model, the batch, the concurrency, and the collective size. Pipeline parallelism tolerates latency because it has one send per micro-batch per boundary and overlaps micro-batches. The choice comes down to the per-collective budget against the link’s round trip.

The hybrid that large training runs settled on puts tensor parallelism inside a node, where the link is NVLink, and pipeline parallelism across nodes. Narayanan and colleagues laid out the combination in 2021. The rule of thumb that tensor parallelism stays inside the fast domain has held.

Sequence parallelism, from Korthikanti and colleagues in 2022, splits the sequence dimension for the operations that are replicated across tensor-parallel ranks. LayerNorm, dropout, and the residual add act on the full hidden vector, so every tensor-parallel rank holds a copy.

Let the hidden state have shape B×S×H. In the sequence-parallel region each rank holds B×(S/N)×H. At the entry to the tensor-parallel region, an all-gather along S restores B×S×H on every rank.

Then f produces B×S×(H/N) per rank, attention works per head, and g produces B×S×H partial sums. The all-reduce over tensor-parallel ranks gives the full B×S×H. At the exit, a reduce-scatter along S returns B×(S/N)×H per rank for the next sequence-parallel region. The ordering is all-gather before f and reduce-scatter after g. The win is activation memory, which raises M, which shrinks the bubble.

Expert parallelism changes the model rather than the schedule. Shazeer and colleagues introduced sparsely-gated mixture-of-experts layers in 2017. GShard in 2020 and the Switch Transformer in 2021 scaled them. Each token is routed to a few experts. Experts live on different devices, so the dispatch is an all-to-all. Each device sends its tokens to the devices holding the selected experts and receives tokens routed to its local experts.

The traffic matrix is not symmetric because routing counts vary by expert and by batch. If one expert receives more tokens than its capacity, the device holding it becomes the bottleneck while other devices idle. A capacity factor c sets per-expert capacity to c times the average tokens per expert. Tokens beyond capacity are dropped, or capacity is padded; under top-2 gating, a token may still be processed by its other selected expert. That bounds the imbalance but wastes computation and can change model quality.

### The bandwidth and stall budget of a split

Splitting a bandwidth-bound job across devices buys nothing unless each device brings its own memory pipe. Decode is bandwidth-bound, and the arithmetic units sit idle for most of the step. Two devices each holding half the weights, each with its own HBM3 pipe, halve the read per device and therefore halve the step time. That is the case tensor parallelism is built for, and it is why the split is worth its collectives when the link is fast.

Two devices sharing one memory pool get the opposite result. Each rank still draws from the same pipe, so the step time does not fall, and the collectives add latency on top. Splitting across ranks that share a memory bus is a capacity move, not a speed move. It lets a model that does not fit become loadable, and it costs throughput rather than buying it.

The stall side of the ledger needs both terms. Let C be compute time and S stall time per step. A split that halves C but doubles S gives C/2 + 2S. It beats the unsplit C + S only when S < C/2. So a split pays while the communication stall stays below half the compute it removes.

The two quantities are measurable before deployment. Take the per-collective budget from the model's layer count and the step's floor, and the link's round trip from a ping. A split that fails that test is not worth the collectives.

Pipeline parallelism is under-chosen for inference and tensor parallelism is over-chosen, largely because tensor parallelism was the first thing Megatron-LM made easy and because the NVLink topology of a training node rewarded it. On a pair of machines joined by anything slower than NVLink, pipeline is the safer default, and the bubble is a number you can compute before you deploy rather than discover afterwards.
