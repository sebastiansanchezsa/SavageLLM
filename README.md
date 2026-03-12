# Savage AI LLM

Entrenamiento de un modelo GPT-style desde cero con PyTorch.

Incluye:
- Transformer causal implementado desde cero.
- Tokenizador BPE entrenable.
- Pipeline de preparacion de corpus, entrenamiento, evaluacion y generacion.
- Mezcla de datos para web gratis: general + programacion + cientifico + archivos locales multiformato.

## Requisitos

```bash
py -m pip install -r requirements.txt
```

## Entrenar gratis en la web (GPU)

Detalles completos: `docs/WEB_FREE_TRAINING.md`
Notebook listo para Colab: `notebooks/savage_free_web_train_colab.ipynb`
Guia en espanol para principiantes: `docs/GUIA_PASO_A_PASO_ES.md`

### 1) Preparar mezcla de datos de calidad

```bash
py scripts/prepare_web_mix.py --config configs/web_free_data_mix.yaml
```

Genera:
- `data/web_free_mix/tokenizer.json`
- `data/web_free_mix/train.bin`
- `data/web_free_mix/val.bin`
- `data/web_free_mix/metadata.json`

### 2) Entrenar y reanudar automaticamente

```bash
py scripts/train_resume.py --config configs/savage_web_free_colab.yaml
```

Si existe `runs/savage_web_free_colab/checkpoints/last.pt`, continua desde ahi.

## Entrenamiento local clasico

### Preparar corpus simple (ejemplo con wikitext)

```bash
py scripts/prepare_corpus.py ^
  --dataset-name wikitext ^
  --dataset-config wikitext-103-v1 ^
  --text-field text ^
  --train-split train ^
  --val-split validation ^
  --vocab-size 32000 ^
  --min-frequency 2 ^
  --out-dir data/wikitext103
```

### Entrenar

```bash
py scripts/train_savage.py --config configs/savage_tiny.yaml
```

## Evaluar perplexity

```bash
py scripts/evaluate.py ^
  --checkpoint runs/savage_tiny/checkpoints/best.pt ^
  --val-bin data/wikitext103/val.bin ^
  --eval-batches 100
```

## Generar texto

```bash
py scripts/generate.py ^
  --checkpoint runs/savage_tiny/checkpoints/best.pt ^
  --tokenizer data/wikitext103/tokenizer.json ^
  --prompt "Savage AI LLM" ^
  --max-new-tokens 120 ^
  --temperature 0.8 ^
  --top-k 50 ^
  --top-p 0.95
```

## Smoke test (pipeline completo)

```bash
py scripts/smoke_train.py
```
