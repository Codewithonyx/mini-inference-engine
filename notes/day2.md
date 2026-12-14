# Day 2 notes: PagedAttention and how nano-vLLM is organised

Write these answers in your own words after reading. Short is fine.

## Reading

- vLLM paper: "Efficient Memory Management for Large Language Model Serving with PagedAttention" (Kwon et al., SOSP 2023), section 3
- nano-vLLM: the `engine/` folder (scheduler, block manager, sequence) and the Qwen3 model file

## Questions

1. If a server reserves one contiguous chunk of KV cache memory per request, sized for the maximum possible length, where does memory get wasted? (Name the different kinds of waste the paper describes.)
The paper names three kinds of waste:

Reserved slots: space set aside for tokens the request will produce later. It is unused now but can't be lent to anyone else.
Internal fragmentation: most requests finish well short of the maximum length, so the tail of their chunk is never used at all.
External fragmentation: the allocator leaves gaps between differently sized chunks. Those gaps are too small to fit a new request.

The paper measured existing systems actually using only about 20–40% of KV cache memory for real token states. There's a fourth, related loss: the KV cache can't be shared. Parallel samples or beam candidates with the same prompt each keep their own copy of it.

2. How do fixed-size blocks ("pages") fix that? What is a block table?

The KV cache is cut into equal-sized blocks, each holding the keys and values for a fixed number of tokens. A sequence takes a new block only when its current one fills up, and its blocks can sit anywhere in GPU memory.

Nothing is reserved ahead of time.
Internal waste is limited to the unfilled part of each sequence's last block.
External fragmentation disappears because every block is the same size.

A block table is the per-sequence map from logical block numbers (block 0, 1, 2… of this sequence) to physical block IDs in GPU memory. It works like an OS page table. Because two sequences can point at the same physical block, sharing becomes possible. Reference counts track how many sequences use a block, and copy-on-write applies when one of them needs to change it.

3. In nano-vLLM, what does the scheduler decide at every step, and what does the block manager do?
The scheduler keeps a waiting queue and a running queue. At every step it chooses between two kinds of batch:

Prefill: it admits new sequences from waiting as long as they fit the token budget (max_num_batched_tokens), the sequence cap (max_num_seqs), and the block manager confirms there are enough free blocks. Prefill takes priority.
Decode: if nothing new was admitted, it runs one decode step for the running sequences. Before each one, it checks that the sequence can get a new block if it's about to need one.

The block manager does the bookkeeping for physical blocks:

It keeps the free list and reference counts.
It allocates blocks for a sequence and fills in its block table.
It appends a block when a sequence crosses a block boundary.
It frees blocks when a sequence finishes or is preempted.
It handles prefix caching by hashing full blocks of token IDs. A new sequence whose prefix matches an existing block reuses that block instead of recomputing it.
4. What happens when the GPU runs out of free KV blocks in the middle of generating?

The scheduler preempts. It evicts a running sequence, usually the most recently admitted one, and frees all of its blocks. The paper describes this as all-or-nothing: a sequence keeps all of its blocks or none.

The paper gives two ways to bring an evicted sequence back:

Swapping: copy its blocks to CPU memory and copy them back later.
Recomputation: throw the blocks away and re-run prefill over prompt plus generated tokens when it's rescheduled.

nano-vLLM only does recomputation. The preempted sequence goes back to the front of waiting, and its KV is rebuilt from scratch when it's readmitted. If the sequence that needs a block is the only one left, it preempts itself.

5. Using our numbers (112 KiB per token, ~13 GB free on a T4 after the weights), roughly how many tokens of KV cache fit? If a block holds 16 tokens, how many blocks is that?
The 112 KiB per token matches Qwen3-0.6B: 2 (K and V) × 28 layers × 8 KV heads × 128 head dim × 2 bytes = 114,688 bytes.

If 13 GB means 13 × 10⁹ bytes: 13 × 10⁹ / 114,688 ≈ 113,000 tokens.
If 13 GB means 13 GiB: ≈ 121,700 tokens.

So roughly 115–120k tokens. With 16-token blocks, that's about 7,100–7,600 blocks, call it ~7,000.

That's enough for about 28–30 sequences at 4,096 tokens each, or many more short ones. The real number will be a bit lower because activations and the gpu_memory_utilization margin also take memory. Also note that nano-vLLM's default block size is 256 tokens, not 16, which would give about 450–475 blocks.
## Things I did not understand

-
