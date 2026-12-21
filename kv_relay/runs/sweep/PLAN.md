# KV-relay m-sweep (Qwen3-0.6B, greedy, non-thinking, max_new=64, always-guess prompt)
Hidden info: reg_lookup_n20 (30-row registry, Agent 1 only) and eq_linear_n20 (3 linear functions, Agent 1 only). Agent 2 sees only the question.
Settings: A oracle | C no info | D text relay | B<m> full KV relay (prompt KV + m latent) | E40 full KV of another item
          L<m> latent-only (prompt masked out, repo --latent_only semantics: Agent-2 positions restart at m)
          Lp<m> latent-only, original positions kept | LE40/LpE40 latent-only from another item
m in {0,5,10,20,40,80} (B), {5,10,20,40,80} (L, Lp).  n=20 per dataset. Observation only, no statistics.
