# Free Web GPU Training

This guide runs `SavageLLM` on free web notebooks with GPU.

## 1) Google Colab (free)

1. Enable GPU:
   - `Runtime` -> `Change runtime type` -> `Hardware accelerator: GPU`
2. Run:

```bash
!git clone https://github.com/<your-user>/<your-repo>.git
%cd <your-repo>
!python -m pip install -r requirements.txt
!nvidia-smi
```

3. Build mixed high-quality corpus:

```bash
!python scripts/prepare_web_mix.py --config configs/web_free_data_mix.yaml
```

Data mix includes:
- General quality text: `HuggingFaceFW/fineweb-edu`, `wikimedia/wikipedia`
- Science text: `ccdv/pubmed-summarization`, `maartengr/arxiv_nlp`
- Code text: `codeparrot/codeparrot-clean` (permissive licenses), `google-research-datasets/mbpp`, `openai/openai_humaneval`
- Optional local files from `data/raw_files` in many formats

4. Train with auto-resume:

```bash
!python scripts/train_resume.py --config configs/savage_web_free_colab.yaml
```

If `runs/savage_web_free_colab/checkpoints/last.pt` exists, training resumes automatically.

## 2) Kaggle Notebooks (free)

1. Create a Kaggle notebook and set `Accelerator: GPU`.
2. Put the project under `/kaggle/working`.
3. Run:

```bash
!python -m pip install -r requirements.txt
!python scripts/prepare_web_mix.py --config configs/web_free_data_mix.yaml
!python scripts/train_resume.py --config configs/savage_web_free_kaggle.yaml
```

## 3) Your own multi-format files (optional)

Put files under `data/raw_files/`, for example:
- `.txt`, `.md`, `.rst`, `.py`, `.ipynb`, `.json`, `.csv`, `.tex`, `.html`
- `.js`, `.ts`, `.java`, `.cpp`, `.go`, `.rs`, `.sql`, `.sh`, `.yaml`, `.yml`

The source `local_multiformat_files` is already configured in `configs/web_free_data_mix.yaml`.

## 4) Evaluate and generate

```bash
!python scripts/evaluate.py \
  --checkpoint runs/savage_web_free_colab/checkpoints/best.pt \
  --val-bin data/web_free_mix/val.bin \
  --batch-size 4 \
  --seq-len 512 \
  --eval-batches 50
```

```bash
!python scripts/generate.py \
  --checkpoint runs/savage_web_free_colab/checkpoints/best.pt \
  --tokenizer data/web_free_mix/tokenizer.json \
  --prompt "Savage AI LLM explains quantum computing in Python:" \
  --max-new-tokens 160 \
  --temperature 0.8 \
  --top-k 50 \
  --top-p 0.95
```

