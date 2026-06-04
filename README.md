# Precision Farming in Nepal: A Machine Learning Perspective

This repository contains the code and reproducible implementation for the
research paper **"Precision Farming in Nepal: A Machine Learning Perspective"**
published in the *International Journal of Environmental & Agriculture Research
(IJOEAR), Vol. 10, Issue 12, December 2024*.

The project explores how machine learning can support agriculture-focused
decision making for Nepali farmers through three prediction tasks:

1. **Crop recommendation** from soil nutrients and environmental conditions.
2. **Fertilizer recommendation** from crop, soil, moisture, and nutrient data.
3. **Plant disease prediction** from leaf images using a Convolutional Neural
   Network (CNN).

## Repository Contents

```text
.
├── Crop_recommendation.csv
├── Fertilizer Dataset.csv
├── filtered_data.csv
├── croprecommendation.ipynb
├── Fertilizer Model.ipynb
├── Fertilizer Analysis.ipynb
├── plantdisease.ipynb
├── neural_network_tabular.py
├── TABULAR_MODELS.md
├── trainingcode.py
├── disease_prediction_cnn.py
├── predict_disease_image.py
├── main.py
├── plant_disease_labels.json
├── training_hist.json
├── TRAINING_REPORT.md
└── requirements-neural-network.txt
```

## Research Tasks

### 1. Crop Recommendation

The crop recommendation component predicts suitable crops using:

- Nitrogen (`N`)
- Phosphorus (`P`)
- Potassium (`K`)
- Temperature
- Humidity
- Soil pH
- Rainfall

The original research workflow compares traditional machine-learning models.
The script `neural_network_tabular.py` additionally provides an MLP neural
network version for the tabular crop recommendation datasets.

Dataset summary:

| Dataset | Rows | Target | Classes |
|---|---:|---|---:|
| `Crop_recommendation.csv` | 2,200 | `label` | 22 |
| `filtered_data.csv` | 867 | `label` | 17 |

Why this task matters: crop recommendation helps farmers match soil and climate
conditions to crops that are more likely to grow successfully. The soil nutrient
features (`N`, `P`, `K`) describe fertility, while temperature, humidity, pH,
and rainfall describe environmental suitability.

### 2. Fertilizer Recommendation

The fertilizer recommendation component predicts a fertilizer class using:

- Temperature
- Humidity
- Moisture
- Soil type
- Crop type
- Nitrogen
- Potassium
- Phosphorous

The paper reports Decision Tree-based modeling for this component. The included
tabular neural-network script can also train an MLP baseline for comparison.

Dataset summary:

| Dataset | Rows | Target | Classes |
|---|---:|---|---:|
| `Fertilizer Dataset.csv` | 99 | `Fertilizer Name` | 7 |

Why this task matters: fertilizer recommendation supports nutrient management.
The model uses soil, crop, moisture, and nutrient indicators to recommend a
fertilizer class such as `Urea`, `DAP`, or NPK formulations.

More detailed crop and fertilizer documentation is available in
`TABULAR_MODELS.md`.

### 3. Plant Disease Prediction

The plant disease component uses a CNN to classify leaf images into disease
classes. This repository includes a segmented and heavily commented training
pipeline in `trainingcode.py`.

The training code is divided into research-friendly sections:

- Imports
- Reproducibility settings
- Project paths
- Hyperparameters
- Dataset loading
- CNN architecture
- Training
- Evaluation
- Artifact saving
- Accuracy plotting
- Confusion matrix generation

Each segment explains what is used and why it is used.

## Plant Disease Dataset

The image dataset is not committed to GitHub because it is large. Place the
dataset locally in one of these supported layouts.

### Option A: One Folder With Class Subfolders

```text
~/Downloads/Dataset/
  Apple___Apple_scab/
  Apple___healthy/
  Banana__Healthy_Leaf/
  Coffee__Rust/
  Tomato___Late_blight/
```

When this layout is used, `trainingcode.py` automatically creates an 80/20
training-validation split.

### Option B: Separate Train and Validation Folders

```text
research-main/
  train/
    Apple___Apple_scab/
    Apple___healthy/
  valid/
    Apple___Apple_scab/
    Apple___healthy/
```

## Environment Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-neural-network.txt
```

TensorFlow is pinned to `2.16.2` because newer TensorFlow builds caused native
runtime crashes on the macOS/Python setup used during this project.

## Train the Plant Disease CNN

```bash
python trainingcode.py
```

Training outputs:

```text
trained_plant_disease_model.keras
trained_plant_disease_model.best.keras
plant_disease_labels.json
training_hist.json
```

The `.keras` model files are ignored by default in `.gitignore` because they are
large. Use Git LFS or a release asset if you want to publish trained weights.

## Latest Retraining Result

The latest local retraining used:

- Dataset folder: `/Users/anamgiri/Downloads/Dataset`
- Valid images: `37,148`
- Classes: `24`
- Training images: `29,719`
- Validation images: `7,429`
- Best validation accuracy: `93.18%`

Detailed metrics are available in `TRAINING_REPORT.md`.

## Run the Streamlit App

After training the CNN or downloading a trained model file:

```bash
streamlit run main.py
```

The app loads:

```text
trained_plant_disease_model.keras
plant_disease_labels.json
```

## Predict One Image From the Terminal

```bash
python predict_disease_image.py /path/to/leaf_image.jpg
```

## Train Tabular Neural Networks

The tabular neural-network pipeline is implemented in
`neural_network_tabular.py`. It is split into research-friendly sections and
explains why each step is used.

The pipeline uses:

- `StandardScaler` for numeric values such as `N`, `P`, `K`, temperature, and
  rainfall.
- `OneHotEncoder` for categorical values such as soil type and crop type.
- `MLPClassifier` as the neural-network baseline.
- `Pipeline` so preprocessing and model inference are saved together.
- Stratified train/test splitting to preserve class balance.

Crop recommendation:

```bash
python neural_network_tabular.py --dataset crop
```

Nepal-filtered crop recommendation:

```bash
python neural_network_tabular.py --dataset crop_nepal_filtered
```

Fertilizer recommendation:

```bash
python neural_network_tabular.py --dataset fertilizer
```

Generated tabular artifacts:

```text
models/
reports/
```

These generated folders are ignored by Git and can be recreated by rerunning the
training commands.

## Reproducibility Notes

- Random seeds are set in the CNN training script for repeatability.
- Dataset labels are inferred from class folder names.
- `plant_disease_labels.json` stores the class order used by the CNN output
  layer.
- `training_hist.json` records epoch-level loss and accuracy values.
- The corrupt file `Coffee__Rust/2360.JPG` was quarantined during local
  training because TensorFlow could not decode it.

## Citation

If you use this repository, cite the associated research paper:

```text
Giri, A., Sapkota, R., Shrestha, R., Shrestha, P., Paudel, D., & Pokharel, A.
Precision Farming in Nepal: A Machine Learning Perspective.
International Journal of Environmental & Agriculture Research, 10(12), 2024.
```
