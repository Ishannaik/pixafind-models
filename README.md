---
license: apache-2.0
base_model: sentence-transformers/all-MiniLM-L6-v2
pipeline_tag: sentence-similarity
tags:
  - onnx
  - sentence-transformers
  - retrieval
---

# pixafind-minilm-tuned-onnx

ONNX export of `sentence-transformers/all-MiniLM-L6-v2` fine-tuned for
document retrieval in [PixaFind](https://pixafind.com), a local, private file
search app.

## Training

Fine-tuned with MultipleNegativesRankingLoss on 6,375 synthetic query-passage
pairs. Queries were written by an LLM over 239 public US government documents
(IRS, SSA, Medicare, CFPB, NIST, Census). No private or user data was used.
Trained 3 epochs, batch 128, lr 2e-5 on a T4.

## Evaluation

On a held-out fixture of 229 human-written paraphrase queries over 425 files
(exact hit@k, dense cosine at 256d):

| model | hit@1 | hit@5 | hit@20 |
|---|---|---|---|
| all-MiniLM-L6-v2 (base) | 63 | 130 | 177 |
| this model | 75 | 148 | 189 |

McNemar exact p=0.0014 at hit@5. The ONNX fp32 export matches the PyTorch
checkpoint exactly on this fixture; the dynamic-uint8 file is a statistical
tie (p 0.58 to 1.0) at a quarter of the size.

## Files

- `onnx/model.onnx` fp32, 90 MB
- `onnx/model_quint8_avx2.onnx` dynamic uint8, 23 MB
- `tokenizer.json`, `config.json` unchanged from the base model

## Usage

Encode with mean pooling over the attention mask, L2 normalize, truncate to
256 dims, L2 normalize again. Max sequence length 256 tokens.
