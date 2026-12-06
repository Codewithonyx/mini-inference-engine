# Day 2 notes: PagedAttention and how nano-vLLM is organised

Write these answers in your own words after reading. Short is fine.

## Reading

- vLLM paper: "Efficient Memory Management for Large Language Model Serving with PagedAttention" (Kwon et al., SOSP 2023), section 3
- nano-vLLM: the `engine/` folder (scheduler, block manager, sequence) and the Qwen3 model file

## Questions

1. If a server reserves one contiguous chunk of KV cache memory per request, sized for the maximum possible length, where does memory get wasted? (Name the different kinds of waste the paper describes.)

2. How do fixed-size blocks ("pages") fix that? What is a block table?

3. In nano-vLLM, what does the scheduler decide at every step, and what does the block manager do?

4. What happens when the GPU runs out of free KV blocks in the middle of generating?

5. Using our numbers (112 KiB per token, ~13 GB free on a T4 after the weights), roughly how many tokens of KV cache fit? If a block holds 16 tokens, how many blocks is that?

## Things I did not understand

-
