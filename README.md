# VTGT — Visual Triplet-based Graph Transformation

Pure-PyTorch, Windows-compatible implementation of *LLM-powered scene graph representation learning for image retrieval via visual triplet-based graph transformation* (Jeong et al., *Expert Systems With Applications* 286, 2025, 127926), designed for both **academic reproduction/ablations** and **real-world image search** powered by a **3-key Groq VLM pool**.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install PyTorch (CUDA wheel if you have an NVIDIA GPU, else CPU wheel)
pip install -e ".[pretrained,dev]"
```

Copy `.env.example` to `.env` and fill in your 3 Groq API keys (`GROQ_API_KEY_1`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`).

## Quick Smoke Test (Offline, Zero API Cost)

```powershell
vtgt create-demo-dataset --output-dir runs/demo --num-images 18
vtgt extract-local --work-dir runs/demo --backbone dummy
vtgt train --work-dir runs/demo --feature-mode local_only --epochs 10 --batch-size 6
vtgt evaluate --work-dir runs/demo --feature-mode local_only
vtgt index --image-dir runs/demo/images --checkpoint runs/demo/checkpoints/best_vtgt.pt --index-path runs/demo/app_index.pt --backbone dummy
vtgt search --query-image runs/demo/images/demo_0000.jpg --checkpoint runs/demo/checkpoints/best_vtgt.pt --index-path runs/demo/app_index.pt --top-k 5 --backbone dummy
```

## Full Research Reproduction (VG-COCO + 3 Groq API Keys)

```powershell
vtgt prepare-vg-coco --vg-image-data data/vg/image_data.json --coco-captions data/coco/captions_train2014.json data/coco/captions_val2014.json --image-roots data/vg/VG_100K data/vg/VG_100K_2 --output-dir runs/vg_coco
vtgt extract-local --work-dir runs/vg_coco --backbone pretrained --sgg-backend precomputed --sg-json data/vg/egtr_scene_graphs.json
vtgt extract-global --work-dir runs/vg_coco --backbone pretrained
vtgt train --work-dir runs/vg_coco --config configs/default.yaml
vtgt evaluate --work-dir runs/vg_coco --config configs/default.yaml
```

Ablation presets live in `configs/ablations/` (Tables 3–7).
