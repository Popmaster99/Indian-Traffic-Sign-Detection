# Indian Traffic Signal Detection using RF-DETR Nano and YOLO26 Nano

Roadview detects 78 classes of Indian road signs and traffic lights in camera feeds, videos, and images. The desktop app displays confidence scores and plays spoken alerts offline.

## Pipeline

```mermaid
flowchart LR
    A[Road images and labels] --> B[Map labels and remove duplicates]
    B --> C[Locate signs and lights<br/>5 epochs]
    C --> D[Recognize 78 classes<br/>50 epochs]
    D --> E[Live detection and voice alerts]
```

Both models first learned to locate signs and lights using **15,931 training images**, then fine-tuned on **5,150 images** with specific class labels.

## Training results

Peak validation scores on **1,399 images**, selected by mAP@0.50–0.95. This metric measures how well a detector identifies and locates objects across multiple box overlap thresholds.

| Model | Best epoch | mAP@0.50 | mAP@0.50–0.95 |
|---|---:|---:|---:|
| RF-DETR Nano (EMA) | 23 | **97.39%** | **88.02%** |
| YOLO26 Nano | 50 | 62.17% | 53.85% |

![Validation scores over 50 recognition epochs](docs/validation.png)

[View all 50 epochs](docs/validation.csv) · Scores come from each model’s own validation run. Training settings differed.

## Run on Windows

![Desktop app with detector selection, confidence and voice controls](docs/desktop.png)

Install Git and Python 3.11. Open PowerShell and run the following commands.

```powershell
git clone https://github.com/Popmaster99/Indian-Traffic-Signal-Detection.git
cd Indian-Traffic-Signal-Detection
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch torchvision
& $py -m pip install -r requirements.txt
& $py -m unittest test_detectors test_live
& $py realtime_detection.py
```

For NVIDIA acceleration, use the [PyTorch installer](https://pytorch.org/get-started/locally/) to choose a compatible CUDA build for the PyTorch step. CPU inference also works.

**The UI and tests run without weights. Detection requires a trained checkpoint.** Datasets and trained weights are excluded from this repository. Choose one of the following options.

### Use your own checkpoint

Run the command matching your trusted 78-class checkpoint. Replace the example path with the file on your PC.

```powershell
& $py realtime_detection.py --model rfdetr --weights "C:\models\checkpoint_best_total.pth"
& $py realtime_detection.py --model yolo26 --weights "C:\models\best.pt"
```

### Train locally

Obtain the [original dataset](https://universe.roboflow.com/naseer-2uxt8/traffic-lights-and-signs-fvuv2/dataset/4) in YOLO detection format. Place the `train`, `valid` and `test` folders beside [data.yaml](data.yaml), each with `images` and `labels` subfolders. Verify that the class IDs match the order in that file.

```powershell
& $py train.py --model yolo26 --data data.yaml --epochs 50 --batch 2
& $py realtime_detection.py --model yolo26
```

For RF-DETR, replace `yolo26` with `rfdetr` in both commands. This example trains directly on the original dataset. The reported scores used the two-stage, multi-source pipeline above.

After local training, double-click `Roadview.cmd`, select the trained detector and choose **Open file** or **Start camera**. The app finds the newest best checkpoint under `runs` for that detector. Press **M** to mute or **Esc** to exit.

## Credits

- **Models** — [RF-DETR by Roboflow](https://github.com/roboflow/rf-detr) and [YOLO26 by Ultralytics](https://github.com/ultralytics/ultralytics).
- **Voice alerts** — Pre-rendered using [Piper’s Amy voice](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/amy/medium).
- **Original dataset** — [Traffic Lights and Signs v4 by Naseer](https://universe.roboflow.com/naseer-2uxt8/traffic-lights-and-signs-fvuv2/dataset/4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Additional datasets** — [India Driving Dataset, IIIT Hyderabad](https://idd.insaan.iiit.ac.in/), [INTSD](https://adityamishra-ml.github.io/INTSD/download.html), [Mysuru by Thushar Harikrishna](https://www.kaggle.com/datasets/thusharharikrishna/multiple-traffic-signs-mysuru-karnataka-india), [Indian Roads by Kaustubh Rastogi](https://www.kaggle.com/datasets/kaustubhrastogi17/traffic-signs-dataset-indian-roads), and [Indian Signboard by DataCluster Labs](https://www.kaggle.com/datasets/dataclusterlabs/indian-signboard-image-dataset).

The supplied IDD terms restrict the dataset and models trained on it to noncommercial use.
