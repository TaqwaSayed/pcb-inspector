# PCB Inspector

PCB Inspector is a local web application for comparing a defect-free PCB reference image with a test image, locating common board defects, reviewing classification results, and exploring an image-derived 3D relief. It combines classical image processing with an optional Random Forest classifier and a Three.js interface.

> The 3D view is a visual relief inferred from image data. It is not a metrology tool and does not reconstruct actual manufacturing layers or components.

**Author:** Taqwa Sayed  
**GitHub:** [TaqwaSayed](https://github.com/TaqwaSayed)  
**Repository:** [TaqwaSayed/pcb-inspector](https://github.com/TaqwaSayed/pcb-inspector)

## Problem and objectives

PCB production inspection needs to find small visual defects while accounting for differences between a known-good reference board and a tested board. This project provides an inspectable local workflow that:

- Aligns and compares reference and test images.
- Detects and labels common PCB defect types.
- Presents image evidence, defect locations, and saved evaluation artifacts.
- Provides an interactive 3D-style relief for visual review.
- Keeps the original DeepPCB dataset available locally without requiring it to be committed to this repository.

## Features

- **Inspection:** select one of five included DeepPCB sample pairs or upload a custom reference/test pair. Uploads support click-to-browse and drag-and-drop, previews, replace/remove actions, and basic image validation.
- **Detection and classification:** run the existing morphological detection pipeline with rules only or the available morphology-fingerprint + Random Forest classifier. CNN and fusion options are present in the interface, but require optional CNN weights and PyTorch (see [Detection and classification](#detection-and-classification)).
- **Inspection feedback:** a scan-line animation runs while the browser is waiting for the inspection request and stops when that request succeeds or fails. It does not report internal backend stages.
- **Results:** review the detection overlay, defect counts and types, bounding-box coordinates, available classifier confidence, and source/processed image comparison.
- **Interactive 3D relief:** explore the mesh with mouse/touch drag rotation and scroll zoom. The viewer includes solid and wireframe modes, reset and fullscreen controls, visualization-method selection, defect highlighting, and clickable defect markers.
- **Electronic-lab interface:** a dark navy/charcoal engineering theme with subtle connected circuit paths, light pulses, glowing nodes, a technical grid, and reduced-motion support.
- **Morphology Lab:** an optional advanced tool that reuses the selected sample's test image or the uploaded test image. It retains the existing erosion, dilation, opening, closing, gradient, top-hat, black-hat, Otsu, thinning, and thickening operations.
- **Metrics dashboard:** reads the saved detection, classification, few-shot, and ablation JSON artifacts under `results/`. It does not calculate new benchmark results in the browser.

## Detection and classification

The primary detector in `core/pipeline.py` is an image-processing pipeline, not an end-to-end neural detector. Its current steps include illumination flattening, Otsu binarization and cleanup, ORB/RANSAC alignment, binary difference analysis, connected-component filtering, morphology-based defect rules, and local skeleton analysis.

`core/classify.py` can refine those detections using a 21-value morphology fingerprint and the saved scikit-learn Random Forest at `models/morph_rf.joblib`. The supported modes in code are `rule`, `morph`, `cnn`, and `fusion`. The `cnn` architecture is in `core/cnn.py`; no `models/cnn.pt` file is present in this project snapshot. PyTorch is also commented out of the default `requirements.txt`. Without those optional CNN assets, CNN mode cannot run a trained CNN; fusion can use the available Random Forest path.

The six displayed defect categories are open, short, mousebite, spur, pin-hole, and spurious copper.

## Interactive 3D visualization

The backend derives a heightfield from the inspected image and copper mask in `core/shape3d.py`, then makes a closed mesh in `core/mesh.py`. The browser renders mesh regions with separate green substrate and metallic copper materials and uses class-colored markers for detected regions. The 3D presentation can emphasize relief and color, but source images do not contain verified board thickness, layer stack, component geometry, or physical height measurements.

Available visualization methods are hybrid relief, shape-from-shading, and copper-mask relief. Defect markers are generated from detected bounding boxes and can be selected to focus the corresponding region.

## Saved evaluation artifacts

The following numbers were read from the existing files in `results/`; they were **not recomputed while preparing this README**. They describe the stored evaluation artifacts, not a newly run test of the current interface.

| Artifact / mode | Evaluation | Precision | Recall | F1 | Other reported value |
|---|---|---:|---:|---:|---:|
| `detection_metrics.json` | Detection-only, 500 DeepPCB test pairs, IoU threshold > 0.33 | 52.72% | 94.62% | 67.72% | Mean alignment error: 3.37 px before to 0.98 px after |
| `classification_metrics.json` — rules | Class-aware results | 31.38% | 56.31% | 40.30% | Type accuracy: 59.51% |
| `classification_metrics.json` — morphology + RF | Class-aware results | 80.12% | 78.69% | 79.40% | Type accuracy: 83.17% |

The detection-only row counts localization irrespective of class; the class-aware rows include defect class. The saved ablation artifact contains six configurations evaluated on 60 images. Per-class and few-shot values are available in the JSON files and the application metrics view.

## Technologies

- **Backend:** Python, FastAPI, Uvicorn, `python-multipart`
- **Image processing and numerics:** OpenCV, NumPy, scikit-image, SciPy
- **Classification:** scikit-learn and joblib
- **Frontend:** HTML, CSS, browser JavaScript, and Three.js r128 loaded from a CDN
- **Optional deep model:** PyTorch, only when a compatible `models/cnn.pt` is provided

## Architecture and workflow

1. The user selects a sample or supplies a reference and test image in the browser.
2. `frontend/index.html` sends the pair to the FastAPI application in `api.py`.
3. `api.py` calls `core.pipeline` and, if selected and available, `core.classify`.
4. The API returns detection metadata and encoded image views. `core.shape3d` and `core.mesh` build the relief on request for the viewer.
5. The browser displays the overlay, results, and interactive Three.js mesh. Morphology Lab calls the existing `/api/lab` endpoint with the currently selected test image.
6. The metrics page reads saved JSON from `results/` using the existing metrics endpoints.

## Project structure

```text
pcb-inspector/
├── api.py                     # FastAPI endpoints and frontend serving
├── core/
│   ├── pipeline.py            # Alignment, preprocessing, detection, skeleton analysis
│   ├── classify.py            # Rule, Random Forest, optional CNN/fusion refinement
│   ├── cnn.py                 # Optional CNN architecture
│   ├── shape3d.py             # Image-derived relief construction
│   ├── mesh.py                # Heightfield mesh and STL serialization
│   └── metrics_cls.py         # Classification metric helpers
├── frontend/
│   ├── index.html             # UI, interactions, and Three.js viewer
│   └── gallery_samples/       # Five reference/test preview pairs
├── models/
│   └── morph_rf.joblib        # Saved morphology Random Forest
├── results/
│   ├── detection_metrics.json
│   ├── classification_metrics.json
│   └── ablation.json
├── DeepPCB/                   # Local dataset clone; excluded from Git
├── ablation.py
├── eval_detection.py
├── make_patches.py
├── train_morph.py
├── colab_train.ipynb
├── requirements.txt
├── REPORT.md
└── .gitignore
```

## Setup and run on Windows

Use Python 3.11 and run these commands from the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The default dataset path is `DeepPCB/PCBData`. If the dataset is not already present, clone the original repository into `DeepPCB`:

```powershell
git clone https://github.com/tangsanli5201/DeepPCB.git DeepPCB
```

Start the local app from the project root:

```powershell
python -m uvicorn api:app --reload
```

Open <http://127.0.0.1:8000>. The dataset clone is only needed for gallery sample inspection; manual uploads do not require the dataset. The included gallery preview images are in `frontend/gallery_samples/`.

The optional CNN/Fusion path needs a compatible `models/cnn.pt` and a separately installed PyTorch package. PyTorch is intentionally not in the default requirements file.

## Dataset and attribution

This project uses **DeepPCB**, which contains 1,500 aligned template/test image pairs and annotations for six common PCB defect categories. Its provided split lists 1,000 training/validation images and 500 test images. The full dataset directory is excluded from this project with `.gitignore`; users should obtain it from the original source.

Original dataset and project: [tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB).  
Paper: Sanli Tang, Fan He, Xiaolin Huang, and Jie Yang, “[Online PCB Defect Detector On A New PCB Defect Dataset](https://arxiv.org/abs/1902.06197),” 2019.

The original DeepPCB README states that the dataset is for research use. Review the original repository's dataset terms before using or redistributing dataset images. The ten small files under `frontend/gallery_samples/` are preview copies of five DeepPCB pairs; they are not the complete dataset.

## Screenshots

Screenshots were not available in the inspected workspace. Add presentation screenshots here when captured:

| View | Screenshot |
|---|---|
| Inspection dashboard and sample gallery | _Screenshot placeholder_ |
| Detection results | _Screenshot placeholder_ |
| Interactive 3D viewer | _Screenshot placeholder_ |
| Morphology Lab and metrics | _Screenshot placeholder_ |

## License

No top-level license file was present in the inspected project. Add a project license if you intend to grant reuse rights. Dataset terms are separate; see the original DeepPCB repository.
