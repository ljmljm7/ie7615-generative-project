# Image Captioning with CLIP and GPT-2

**IE 7615 Deep Learning for AI · Generative Project · Group 3**
Jongmin Lee, Heewon Myeong

This project builds an image captioning model that writes a sentence for an unseen photo. A frozen CLIP image encoder turns each image into a 512-dimensional embedding, a small mapping network converts it into a prefix of GPT-2 input vectors, and a pretrained GPT-2 decoder continues the prefix as a caption (prefix conditioning, following ClipCap). Milestone 3 compares fine-tuning strategies for GPT-2 and evaluates all models on the test set.

```
image ──► CLIP ViT-B/32 (frozen) ──► 512-d ──► mapping network (trained) ──► 10 × 768 prefix ──► GPT-2 ──► caption
caption ──► GPT-2 tokenizer ──► token ids (decoder input and training target)
```

## Milestones

| Milestone | Scope | Due | Status |
| --- | --- | --- | --- |
| 1 | Dataset preparation, environment setup, image → embedding pipeline, GPT-2 tokenization | Nov 2026 | Done |
| 2 | CLIP–GPT-2 integration (prefix conditioning), training, baseline captions, decoding strategies | Nov 22 | Done |
| 3 | Fine-tuning strategies (prefix tuning, LoRA, full fine-tuning), BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore, parameter sensitivity | Nov 28 | Done |
| 4 | Final report, captions gallery, slides and demo video | Dec 4 | In progress |

## Repository structure

```
├── README.md
├── Generative_Milestone1_Group3.ipynb   # M1: dataset preparation, CLIP embeddings, tokenization
├── Generative_Milestone2_Group3.ipynb   # M2: model, training, caption generation, decoding strategies
├── Generative_Milestone3_Group3.ipynb   # M3: fine-tuning comparison (Part A) and evaluation (Part B)
├── data/                                # M1 outputs
│   ├── coco_captions_clean.csv          # 5,000 cleaned image–caption pairs with split labels
│   ├── data_summary.json                # preprocessing config and counts
│   └── clip_image_embs.pt               # CLIP image embeddings (1,000 × 512) with image ids
└── results/
    ├── milestone2/
    │   ├── training_log.csv             # train / validation loss per epoch
    │   ├── training_summary.json        # best epoch, best validation loss, settings
    │   ├── loss_curve.png
    │   ├── generated_captions.csv       # 10 test images × 3 decoding strategies
    │   └── caption_samples.png
    └── milestone3/
        ├── training_comparison.csv      # 5 models: trainable parameters, best validation loss
        ├── training_log_*.csv, summary_*.json
        ├── loss_curves.png, caption_check.png
        └── eval/
            ├── metrics_main.csv         # 5 models with beam search (main results)
            ├── metrics_decoding.csv     # 5 models × 3 decoding strategies
            ├── metrics_by_decoding.png
            ├── sensitivity.csv          # beam width and temperature
            ├── sensitivity.png
            ├── qualitative_examples.png
            └── generated_all.csv, sensitivity_captions.csv, metrics_all.csv
```

COCO images are not stored in this repository; the notebooks download them. The model checkpoints (`mapping_net.pt` 126 MB, and the Milestone 3 checkpoints up to about 600 MB each) are above GitHub's 100 MB file limit and are kept in the team's Google Drive folder.

## Dataset

COCO Captions **val2017** (5,000 images, 25,014 captions), used as the full data pool and re-split by image.

| Item | Value |
| --- | --- |
| Images used | 1,000 (random, seed 42) |
| Captions per image | 5 |
| Image–caption pairs | 5,000 |
| Split (images) | train 800 / val 100 / test 100 |
| Caption length | 10.4 words, 11.1 GPT-2 tokens on average (max 34) |

Preprocessing: pair images and captions by `image_id`; lowercase, normalize whitespace and punctuation spacing, drop the trailing period; remove captions shorter than 5 or longer than 30 words and duplicate captions; check every image for corruption; split by `image_id` so no image appears in two splits. No data augmentation is used: the CLIP embeddings are precomputed once, and each image already has five different captions.

## Model

| Component | Configuration | Parameters | Trained |
| --- | --- | --- | --- |
| CLIP image encoder | ViT-B/32, embeddings precomputed in M1 | — | No |
| Mapping network | MLP 512 → 384·P → 768·P, reshaped to P × 768 (P = 10 by default) | 31,468,800 (P = 10) | Yes |
| GPT-2 decoder | `gpt2` (12 layers, 768 hidden units) | 124,439,808 | Depends on the strategy |

The L2-normalized CLIP embedding is mapped to P prefix vectors, which are placed in front of the caption token embeddings and fed to GPT-2 as `inputs_embeds`. The loss is cross-entropy on caption tokens with teacher forcing; prefix and padding positions are set to −100.

Fine-tuning strategies compared in Milestone 3 (all with the same data, seed, and early-stopping rule):

| Model | GPT-2 | Trainable parameters |
| --- | --- | --- |
| prefix5 / prefix10 / prefix20 | Frozen, only the mapping network is trained (prefix tuning) | 8.4M / 31.5M / 121.9M |
| lora | LoRA (rank 8, alpha 16) on the attention projection `c_attn` of all 12 layers | 31.8M |
| full_ft | Fully fine-tuned (GPT-2 learning rate 2 × 10⁻⁵) | 155.9M |

Here, prefix tuning means training only the mapping network with GPT-2 frozen (ClipCap style). Cross-attention was not implemented; the embedding injection is analyzed through the prefix length instead.

## How to run

Open the notebooks in Google Colab with a **GPU** runtime (T4 is enough) and run them **in order: Milestone 1 → 2 → 3**. Each notebook saves its outputs to Google Drive, and the next one loads them.

**Milestone 1** — `Generative_Milestone1_Group3.ipynb`
1. Set `DRIVE_OUT_DIR` in the Part A configuration cell to the output folder. Part B saves `clip_image_embs.pt` to `save_dir`, which should point to the same folder.
2. Part A must run before Part B, because Part B uses the Part A table (`sub`) and image folder (`IMG_DIR`).

**Milestone 2** — `Generative_Milestone2_Group3.ipynb`
1. Set `DATA_SOURCE` in the configuration cell: `'drive'` reads the M1 outputs from `DRIVE_DIR`, `'github'` clones this repository and reads `data/`. Outputs go to `OUT_DIR` (`DRIVE_DIR/milestone2`).
2. Sections 0–8 train the mapping network and save `mapping_net.pt`; sections 9–12 load it and generate captions.
3. If you re-run the model cell, re-run the optimizer cell and the training cell after it. Otherwise the optimizer keeps updating the old model and the loss does not change.

Main settings: prefix length 10, GPT-2 frozen, batch size 32, AdamW (lr 2 × 10⁻⁴, 100 warmup steps, linear decay), up to 20 epochs with early stopping (patience 3), max caption length 30 tokens.

**Milestone 3** — `Generative_Milestone3_Group3.ipynb`
1. Run the first cell to install `peft`, then restart the session (Runtime → Restart session) and continue from the next cell.
2. **Part A (training)**: each experiment in `EXPERIMENTS` has a `run` flag. All are set to `False` because the checkpoints are already saved; set one to `True` to train it again. Outputs go to `DRIVE_DIR/milestone3`.
3. **Part B (evaluation)**: run sections 0–4 first, then sections 11–17. Section 11 installs `pycocoevalcap` and Java for METEOR. Generated captions are cached in `milestone3/eval/`; set `REGENERATE = True` to generate them again.

### Shared Google Drive folder

`/content/drive/MyDrive/...` points to the Drive of whoever runs the notebook. To use a folder a teammate shared with you, add a shortcut to it in **My Drive** (right-click the folder in *Shared with me* → Organize → Add shortcut → My Drive) and remount Drive with `drive.mount('/content/drive', force_remount=True)`.

### Loading the outputs

```python
import pandas as pd, torch

df  = pd.read_csv('data/coco_captions_clean.csv')
emb = torch.load('data/clip_image_embs.pt', weights_only=False)   # {'ids': [...], 'embs': tensor(1000, 512)}
model, ckpt = load_model('.../milestone3/lora.pt', device)        # load_model is defined in the M2 and M3 notebooks
```

`weights_only=False` is needed because the saved image ids are NumPy integers, which recent PyTorch versions do not load in the default safe mode. The LoRA weights are merged into GPT-2 before saving, so `peft` is not needed to load `lora.pt`.

## Results

### Milestone 1

- 1,000 images embedded into a **1,000 × 512** tensor.
- Sample 5 image–caption test: CLIP picked the correct caption out of 5 for **5 of 5** images (retrieval sanity check).
- All 5,000 captions tokenized with the GPT-2 tokenizer; 4 captions longer than 30 tokens were truncated in M2.

### Milestone 2

| | Value |
| --- | --- |
| Best epoch | 3 of 6 (early stopping) |
| Best validation loss / perplexity | **2.674 / 14.49** |
| Training time | about 30 s per epoch on a T4 |

- Validation loss was lowest at epoch 3 and then rose while training loss kept falling, which indicates overfitting on the 800 training images.
- Captions for 10 test images with greedy decoding, beam search (5 beams), and nucleus sampling (top-p = 0.9): greedy and beam search fell into repetition loops, which `no_repeat_ngram_size = 3` removed. Beam search with this setting is the baseline.
- The model usually captures the main subject and scene but misses actions, small objects, and counts.

### Milestone 3

Test set (100 images, 5 references each), beam search with `no_repeat_ngram_size = 3`. Scores × 100.

| Model | Val loss | BLEU-4 | METEOR* | ROUGE-L | CIDEr | CLIPScore |
| --- | --- | --- | --- | --- | --- | --- |
| prefix5 | 2.751 | 15.3 | 35.8 | 42.7 | 57.0 | 64.4 |
| prefix10 | 2.674 | 18.0 | 38.6 | 45.5 | 63.9 | 66.5 |
| prefix20 | 2.655 | 14.5 | 37.2 | 43.2 | 61.8 | 66.6 |
| **lora** | 2.579 | **18.7** | 39.5 | **46.0** | **74.4** | **68.7** |
| full_ft | **2.485** | 17.5 | **39.7** | 45.4 | 67.6 | 65.9 |

\* METEOR was computed with NLTK because the Java METEOR failed in Colab, so its values are higher than the official COCO METEOR. CLIPScore of the human reference captions: 74.5.

- **LoRA** gave the best captions on most metrics, while **full fine-tuning** had the lowest validation loss, so the validation loss did not rank the models in the same order as the generation metrics.
- A prefix length of 10 gave the highest CIDEr; 20 did not help despite about 4× more trainable parameters.
- **Decoding**: beam search had the highest CIDEr for every model; nucleus sampling roughly halved CIDEr but doubled the word diversity (distinct-1).
- **Sensitivity** (full_ft): beam width 1–10 changed CIDEr only between 66.3 and 68.8; raising the temperature from 0.5 to 1.3 lowered CIDEr from 61.3 to 19.4 while distinct-1 rose from 0.23 to 0.45.

## Environment

Tested on Google Colab with an NVIDIA T4 GPU.

| Package | Version / note |
| --- | --- |
| Python | 3.13 (Colab default) |
| PyTorch | 2.14.1 (CUDA build) |
| Hugging Face Transformers | 5.22.1 |
| peft | Installed in M3 for LoRA |
| pycocoevalcap | Installed in M3 for BLEU, ROUGE-L, CIDEr (METEOR via NLTK) |

Pretrained weights from the Hugging Face Hub: `openai/clip-vit-base-patch32` (CLIP) and `gpt2` (GPT-2 and tokenizer). Milestones 1 and 2 use only packages that Colab already includes; Milestone 3 installs `peft` and `pycocoevalcap` in its notebook.

## Data license

COCO annotations are released under CC BY 4.0. The images come from Flickr and remain subject to the Flickr terms of use. See [cocodataset.org](https://cocodataset.org).

## Acknowledgments

- ClipCap: R. Mokady, A. Hertz, and A. H. Bermano, "ClipCap: CLIP prefix for image captioning," 2021.
- CLIP: A. Radford et al., "Learning transferable visual models from natural language supervision," ICML 2021.
- GPT-2: A. Radford et al., "Language models are unsupervised multitask learners," OpenAI, 2019.
- LoRA: E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," ICLR 2022.
- COCO: T.-Y. Lin et al., "Microsoft COCO: Common objects in context," ECCV 2014.
- CLIPScore: J. Hessel et al., "CLIPScore: A reference-free evaluation metric for image captioning," EMNLP 2021.
