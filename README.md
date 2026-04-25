

# Multilingual NLLB Fine-Tuning Pipeline


![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Transformers](https://img.shields.io/badge/Transformers-4.40+-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Project-Active-brightgreen.svg)
![MT](https://img.shields.io/badge/Task-Machine%20Translation-orange.svg)

The scripts directory contains a pipeline for fine-tuning the **AfriNLLB** model (a specialized variant of Meta's NLLB-200) to support low-resource language translations between **English (eng_Latn)**, **Swahili (swh_Latn)**, **Kikuyu (kik_Latn)**, and **Kalenjin (kln_Latn)**.

The pipeline utilizes **Parameter-Efficient Fine-Tuning (PEFT)** via **LoRA** (Low-Rank Adaptation) to achieve high translation accuracy while minimizing computational requirements.

**AfriNLLB-12enc-8dec-iterative-548m-ft** is created using iterative layer pruning of AfriNLLB-12enc-12dec-full-ft-kd. It is fine-tuned on both the AfriNLLB-train and AfriNLLB-train-distilled datasets.

**Model Link:** https://huggingface.co/AfriNLP/AfriNLLB-12enc-8dec-iterative-548m-ft

## Pipeline Features
* **Hugging Face Hub Integration:** Direct streaming and loading of datasets from remote repositories.
* **Multi-Directional Training:** Automatically trains on all available language pairs in both directions (e.g., Swahili -> Kalenjin and Kalenjin -> Swahili).
* **Robust Data Handling:** Implements a strict schema via `datasets.Features` to handle sparse multilingual data and prevent crashes during tokenization.
* **PEFT/LoRA Optimization:** Fine-tunes only a small subset of parameters (adapters), preserving the original model's knowledge while adapting to specific dialects.

<p align="center">
<img src="afrinllb_fine-tuning_diagram.png" alt="pipeline diagram" title="AfriNLLB Fine-Tuning Pipeline" width="300" height="500" />
</p>

---

## 📊 Dataset 
**Raw datasets used to curate the Fine-Tuning corpus**

1. AfriVoices KE: https://huggingface.co/datasets/MCAA1-MSU/anv_data_ke
2. CGIR: https://huggingface.co/datasets/CGIAR/KikuyuEnglish_translation
3. Waleghwa/ThinkKenya: https://zenodo.org/records/13355021
4. Thiomi dataset: https://huggingface.co/datasets/thiomi/thiomi-5k/tree/main

**Curated Dataset Size:** 197,016 Transcripts (34.2 MB)
```json
DatasetDict({
    train: Dataset({
        features: ['translation'],
        num_rows: 189136
    })
    validation: Dataset({
        features: ['translation'],
        num_rows: 3939
    })
    test: Dataset({
        features: ['translation'],
        num_rows: 3941
    })
})
```

The pipeline expects a `.jsonl` format where each entry is a nested dictionary. Missing languages in a specific row are handled as `null` and skipped during the training of that specific direction.

**Schema Definition:**
```json
{
  "translation": {
    "swh_Latn": "Maandishi kwa Kiswahili",
    "kik_Latn": "Andũ maugĩte atĩ..."
  }
  "translation": {
    "eng_Latn": "Text in English",
    "kln_Latn": "Kichomiet nebo..."
  }
}
```

**Training Directions Covered:**
* Swahili <-> Kikuyu
* Swahili <-> Kalenjin
* English <-> Kikuyu
* English <-> Kalenjin

---

## 🛠️ Technical Configuration

### Model & Adapter Settings
* **Base Model:** `AfriNLP/AfriNLLB-12enc-8dec-iterative-548m-ft`
* **LoRA Rank (r):** 32
* **LoRA Alpha:** 64
* **Target Modules:** Query, Value, Key, and Output projections (`q_proj`, `v_proj`, `k_proj`, `o_proj`).

### Hyperparameters

| Parameter | Value | Detail |
| :--- | :--- | :--- |
| **Learning Rate** | 1e-4 | Optimized for adapter stability. |
| **Batch Size** | 8 | Per device. |
| **Gradient Accumulation** | 4 | Effective batch size of 32. |
| **Epochs** | 5 | Sufficient for adaptation without overfitting. |
| **Max Length** | 128 | Sentence truncation limit. |

---


### Data Tokenization (`preprocess_function`)
The script uses a batched preprocessing logic. It dynamically switches the `tokenizer.src_lang` for every translation direction. It includes a safety filter to ensure that only rows containing non-empty strings for both the source and target languages are passed to the model.

### Evaluation Metrics
During the evaluation phase (every 10 steps), the model generates full sentences (`predict_with_generate=True`) and calculates:
1. **SacreBLEU:** Measures word-level overlap.
2. **chrF:** Measures character-level n-gram overlap (highly recommended for morphologically rich African languages).

---

## 📦 Requirements

```bash
pip install transformers datasets peft accelerate evaluate sacrebleu chrf
```