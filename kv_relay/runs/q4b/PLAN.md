# KV-relay m-sweep with Qwen3-4B (NF4 4-bit weights, bf16 compute; greedy; non-thinking; max_new=160; terse prompt)
Difficulty ladder (hidden info lives only in Agent 1's prompt; Agent 2 sees only the question). n=6 per level.
 L1 reg_lookup_r5      5-row registry, 1 lookup
 L2 reg_lookup_n30_8   30-row registry, 1 lookup
 L3 eq_linear_n8       3 linear functions, evaluate one: g(5)
 L4 eq_compose_n8      3 linear functions, compose two: h(g(5))
 L5 reg_2hop           30-row registry, 2 lookups (the manager's attribute)
 L6 squad              natural-language passage (<=220 words)
 L7 hotpot             2 supporting + 2 distractor paragraphs, multi-hop
Settings: A (oracle) C (none) D (text relay) B0/B10/B40/B80 (full KV + m latent) E40 (KV of another item) Lps0/Lps40 (latent-only, prefix kept)
