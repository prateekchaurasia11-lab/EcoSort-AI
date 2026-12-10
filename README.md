<div align="center">

# EcoSort AI

**Exploring computer vision for better waste sorting.**

![Project status](https://img.shields.io/badge/status-Research%20in%20progress-16a34a?style=flat-square)
![Technology](https://img.shields.io/badge/built_with-Python%20%2B%20PyTorch%20%2B%20YOLO-334155?style=flat-square)

[Explore the code](https://github.com/prateekchaurasia11-lab/EcoSort-AI) · [Future plans](#future-plans) · [About me](#about-me)

</div>

---

## About the project

EcoSort AI explores waste-image classification and multi-object detection across six categories: **cardboard, glass, metal, paper, plastic, and trash**.

The repository includes ResNet18 classification work and a separate YOLO-based detection pipeline with a Streamlit interface. The classifier assigns an image category; the detector is designed to locate individual objects and report their categories, counts, and disposal guidance.

## Current status

| Track | What is present | What still needs work |
| --- | --- | --- |
| Image classification | Training notebooks, ResNet18 inference script, recorded test reports | Matching trained weights must be supplied for inference |
| Multi-object detection | Dataset checks, training wrapper, protocol writer, evaluation, Streamlit UI | A real trained waste detector and independent real-scene evaluation |
| Results | A historical classifier report records 84.3% accuracy on 383 images | This does not establish detector performance or real-world sorting reliability |

The E6 workflow records only synthetic pipeline validation so far. Synthetic detector metrics are not waste-detection results. See the [workflow and status](Documentation/E6_DETECTOR_WORKFLOW.md) and [recorded classifier report](Results/EcoSort_Updated_Test_Results.txt).

## From image to guidance

```mermaid
flowchart LR
    A[Waste image] --> B{Task}
    B --> C[ResNet18 image classification]
    B --> D[YOLO object detection]
    C --> E[Image category and model scores]
    D --> F[Boxes and per-object categories]
    F --> G[Counts and disposal guidance]
```

## Get started

```bash
git clone https://github.com/prateekchaurasia11-lab/EcoSort-AI.git
cd EcoSort-AI
python -m venv .venv
```

Activate the environment using the command for your operating system. Then choose a workflow.

### Classification

```bash
python -m pip install -r requirements-inference.txt
python Src/predict.py path/to/waste-image.jpg
```

The script expects `Models/ecosort_resnet18_wrappers.pth` containing `class_names` and `model_state_dict`. The checkpoint is not included in the current tracked files; obtain or train the matching model before running inference. Training notebooks are in [NoteBook](NoteBook).

### Multi-object detection

```bash
python -m pip install -r requirements-detector.txt
python -m unittest discover -s tests -v
python -m streamlit run app_detect.py
```

For actual predictions, first follow the [E6 training workflow](Documentation/E6_DETECTOR_WORKFLOW.md). Place a trained `best.pt` and its hash-matched `protocol.json` in `Models/e6/`, or set `ECOSHOT_E6_DIR` to another model directory. Without those artifacts the UI displays a missing-model message and does not draw predictions.

## Research map

- [Training notebooks](NoteBook): classification and E6 detector experiments.
- [Classifier inference](Src/predict.py): single-image ResNet18 predictions.
- [Detector modules](Src/detector): data validation, training, inference, and evaluation.
- [Streamlit interface](app_detect.py): uploads, annotated results, and JSON/image downloads.
- [Results](Results): recorded classification outputs.
- [Tests](tests): detector validation and evaluation behavior.

## Future plans

Proposed priorities, grounded in the gaps recorded in the E6 workflow:

- [ ] Freeze and validate the real waste-detection dataset, including scene/group leakage checks.
- [ ] Train an actual six-class waste detector and preserve its model and protocol metadata.
- [ ] Select thresholds on validation data and evaluate the frozen test set separately.
- [ ] Measure per-class precision/recall, small-object recall, and latency on independent mixed-scene photos.
- [ ] Compare direct detection with a detector-plus-crop-classifier approach.
- [ ] Explore score calibration, unknown-object handling, and locally relevant disposal guidance.

## Long-term aim

Help people understand what waste is in an image and make more informed sorting decisions. Progress should be measured by reproducible results on realistic scenes, clear failure cases, and practical usefulness.

## Limits and dependencies

Model scores are uncalibrated and do not guarantee correctness. The current detector cannot reliably identify an unknown category. Disposal guidance is general and should be checked against local facilities. The workflow notes that Ultralytics YOLO uses AGPL-3.0; review upstream terms before redistribution or commercial use.

The public repository contains the project material available here; trained artifacts are required separately.

## About me

I'm **Prateek Chaurasiya**, a B.Tech Information Technology student at **HBTU Kanpur** and a full-stack developer working with React, Next.js, REST APIs, Supabase, AWS, and practical AI workflows. I enjoy turning project ideas into useful web experiences and learning through implementation.

[GitHub](https://github.com/prateekchaurasia11-lab) · [Portfolio source](https://github.com/prateekchaurasia11-lab/portfolio) · [LinkedIn](https://www.linkedin.com/in/prateek-chaurasiya-5b113b20b)

## Contributing

Have an idea or found a problem? [Open an issue](https://github.com/prateekchaurasia11-lab/EcoSort-AI/issues) with the steps to reproduce it or the outcome you want. For larger changes, discuss the approach first. Keep credentials and private data out of examples.
