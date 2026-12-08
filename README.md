# ChestX-ray14 Generalization Pipeline

Compact, single-entry-point PyTorch pipeline comparing:
- **Model 1 (`baseline`)**: ImageNet `DenseNet-121` on `[X, X, X]` (224x224).
- **Model 2 (`anatomical`)**: ImageNet `DenseNet-121` on `[normalized X-ray, bilateral lung mask, heart+mediastinum mask]` with identical spatial transforms and training-only Patch Dropout (Cutout).

## Project Structure

```text
chestxray_generalization/
  config.yaml
  pipeline.py          # Single entry point for all pipeline stages
  app.py               # Streamlit inference & Grad-CAM audit UI
  test_pipeline.py     # Pytest suite
  requirements.txt
  README.md
  .gitignore
```

## CLI Usage

```bash
python pipeline.py validate [--download] [--dry-run]
python pipeline.py prepare [--dry-run]
python pipeline.py sample [--dry-run]
python pipeline.py segment [--limit-images N] [--dry-run]
python pipeline.py train --model baseline|anatomical [--limit-images N] [--resume] [--dry-run]
python pipeline.py evaluate [--limit-images N] [--dry-run]
python pipeline.py explain [--limit-images N] [--dry-run]
python pipeline.py all [--limit-images N] [--download] [--dry-run]
```

## Tests & App

```bash
pytest test_pipeline.py -v
streamlit run app.py
```

> **Disclaimer:** `app.py` and all outputs are research prototypes for model auditing only and are not clinically validated.
