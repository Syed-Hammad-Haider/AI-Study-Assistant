# Results summary (all numbers from results.csv, note "finetuned embeddings")

**Model:** BAAI/bge-small-en-v1.5 fine-tuned with PyTorch (in-batch-negatives contrastive loss, AdamW, lr 2e-5, batch 16, 3 epochs, seed 42; Colab T4).
**Data:** 754 LLM-written question-to-chunk pairs from the benchmark chunks only; 2 near-duplicates of golden questions removed -> 752 used. Golden questions and gold passages never used for training.
**Design:** leave-one-document-out (3 models, each tested on the document it never saw).

| Held-out document | Train | Val | Val loss (base -> epoch 3) |
|---|---|---|---|
| Internetworking_IP | 414 | 48 | 0.84 -> 0.24 |
| TCP_Congestion_Control | 581 | 66 | 0.65 -> 0.16 |
| Transport_UDP_TCP | 356 | 39 | 0.61 -> 0.18 |

| Model | Mode | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|---|
| base | vector | 69% | 91% | 100% | 0.82 |
| fine-tuned | vector | 80% | 93% | 98% | 0.87 |
| base | hybrid | 73% | 91% | 96% | 0.82 |
| fine-tuned | hybrid | 78% | 91% | 98% | 0.86 |

Vector: 7 questions better, 3 worse, 35 same. Hybrid: 5 better, 2 worse, 38 same. 45 questions, one seed: a small promising gain, not proven.
**Tests:** 81 passed in ~59 s.
