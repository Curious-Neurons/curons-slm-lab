# Curons SLM Lab

An open AI engineering lab for benchmarking, fine-tuning, aligning, and quantizing **Small Language Models (SLMs)** for messy, multi-party Indian business documents—built as the R&D engine behind **[Curons](https://curons.ai)**.

The goal of this repository is to bridge the gap between generalist open-weight models and production-grade document extraction: strict Pydantic schemas, verbatim `[Page X]` citations, disciplined abstention on damaged scans, and fast single-GPU throughput—all built on a **24 GB MacBook Air (Apple Silicon)** and **Google Colab (NVIDIA L4)**.

---

## Core Design Principles

* **AI reads; deterministic code calculates:** SLMs extract structured fields with verbatim source snippets and `[Page X]` citations at `temperature = 0.0`. All arithmetic, date overlaps, checksums, and cross-document rules run 100% in Python—never in an LLM.
* **Abstention over hallucination:** Models are explicitly trained and rewarded to emit `"not found"` (absent) or `"unreadable"` (blurred, stamped, or cut off) rather than guessing digits.
* **Eval before training:** Every fine-tuning, alignment, and quantization run is measured against a deterministic failure-discovery harness across six error buckets before anything ships.
* **Clean commercial provenance:** Strictly **Apache 2.0 / MIT** base weights, **Apache 2.0 / MIT / CC-BY-4.0 / CDLA-Permissive** public datasets, and synthetic documents—zero closed-API distillation and zero real PII.

---

## Current Architecture & Hardware Split

| Layer | Choice | Role |
| :--- | :--- | :--- |
| **Flagship Base Model** | `google/gemma-4-12B-it` *(Apache 2.0, 256K ctx, multimodal)* | Unified vision + text base for custom domain fine-tuning (`Curons-Doc-12B`) and modular Multi-LoRA adapters. |
| **Local Dev & Evals** | MacBook Air M4 (24 GB) · LM Studio (`MLX`) + `mlx-lm` / `mlx-vlm` | Failure-discovery benchmarks, tokenizer inspection, local 4-bit/8-bit MLX & GGUF quantization shootouts. |
| **Training & Alignment** | Google Colab (NVIDIA L4, 24 GB) · Unsloth | QLoRA / DoRA fine-tuning, DPO, GRPO (RLVR with Python verifier rewards), and AWQ / FP8 exports. |
| **Serving Target** | OpenAI-compatible `vLLM` (4-bit QAT / FP8 + Multi-LoRA + MTP) | Single-L4 production inference with hot-swappable vertical pack adapters. |

---

## Engineering Roadmap

- [ ] **Stage 1 — Baseline & Failure Discovery (Mac):** Measure untuned `Gemma 4 12B` (`MLX 4bit`, Thinking OFF vs. ON, and `QAT`) on synthetic document packets across 6 failure buckets.
- [ ] **Stage 2 — Dataset Engineering & Open-Weight Distillation:** Build verified JSONL extraction datasets with hard negatives (missing fields, stamped/skewed scans) using synthetic pipelines + permissive public corpora.
- [ ] **Stage 3 — QLoRA + DoRA Fine-Tuning (Colab L4):** Train domain extraction adapters (`r=16`, attention/MLP + vision projection layers) and distill thinking-mode accuracy into fast non-thinking outputs.
- [ ] **Stage 4 — Quantization Shootout (Mac + Colab):** Compare BF16 vs. MLX 8-bit/4-bit, domain-calibrated `imatrix` GGUF, QAT, and INT4-AWQ/FP8—tracking digit drift on PANs, GSTINs, dates, and currency amounts.
- [ ] **Stage 5 — Post-Training Alignment (DPO & GRPO):** Use Python verifier rewards (valid schema, verbatim citation match, strict abstention) to suppress hallucinated values.
- [ ] **Stage 6 — Multi-LoRA & Constrained Decoding:** Serve one base checkpoint with lightweight (~50 MB) vertical adapters and logit-level JSON grammar enforcement.

---

## Repository Structure

```text
curons-slm-lab/
├── scripts/          # Eval harnesses, tokenizer audits, dataset prep, quant benchmarks
├── notebooks/        # Google Colab L4 notebooks (Unsloth QLoRA, DPO, GRPO, AWQ/FP8)
├── datasets/         # Dataset cards, allowlists, and synthetic schema definitions (raw data gitignored)
├── eval_runs/        # Local benchmark scorecards and failure logs (gitignored)
└── README.md
