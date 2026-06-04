# Crop and Fertilizer Recommendation

This document explains the GitHub-ready implementation for the tabular
prediction components of **Precision Farming in Nepal: A Machine Learning
Perspective**.

## 1. Crop Recommendation

### Dataset

File:

```text
Crop_recommendation.csv
```

Rows: `2,200`

Input features:

| Feature | Meaning |
|---|---|
| `N` | Nitrogen content in soil |
| `P` | Phosphorus content in soil |
| `K` | Potassium content in soil |
| `temperature` | Environmental temperature |
| `humidity` | Environmental humidity |
| `ph` | Soil pH value |
| `rainfall` | Rainfall amount |

Target:

```text
label
```

Classes: `22`

```text
apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute,
kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange,
papaya, pigeonpeas, pomegranate, rice, watermelon
```

### Why These Features Matter

Crop suitability depends strongly on soil nutrient availability and climate.
Nitrogen, phosphorus, and potassium represent major nutrient requirements.
Temperature, humidity, rainfall, and pH represent growing conditions that affect
crop survival and yield.

## 2. Nepal-Filtered Crop Recommendation

File:

```text
filtered_data.csv
```

Rows: `867`

Target:

```text
label
```

Classes: `17`

This dataset narrows the crop recommendation problem to crops more relevant to
the Nepal-focused research setting.

## 3. Fertilizer Recommendation

### Dataset

File:

```text
Fertilizer Dataset.csv
```

Rows: `99`

Input features:

| Feature | Meaning |
|---|---|
| `Temparature` | Temperature value as recorded in the dataset |
| `Humidity` | Humidity value |
| `Moisture` | Soil moisture |
| `Soil Type` | Soil category |
| `Crop Type` | Crop category |
| `Nitrogen` | Nitrogen level |
| `Potassium` | Potassium level |
| `Phosphorous` | Phosphorous level |

Target:

```text
Fertilizer Name
```

Classes: `7`

```text
10-26-26, 14-35-14, 17-17-17, 20-20, 28-28, DAP, Urea
```

### Why These Features Matter

Fertilizer choice depends on nutrient deficiency and crop context. Soil type and
crop type are categorical because they describe conditions rather than numeric
measurements. The training pipeline one-hot encodes them before neural-network
training.

## Neural-Network Baseline

The paper selected Decision Trees for crop and fertilizer recommendation. This
repository also includes a neural-network baseline in:

```text
neural_network_tabular.py
```

The script uses:

- `StandardScaler` for numeric columns
- `OneHotEncoder` for categorical columns
- `MLPClassifier` for classification
- `train_test_split(..., stratify=y)` to preserve class balance
- `Pipeline` so preprocessing and model inference stay reproducible

## Commands

Train full crop recommendation MLP:

```bash
python neural_network_tabular.py --dataset crop
```

Train Nepal-filtered crop recommendation MLP:

```bash
python neural_network_tabular.py --dataset crop_nepal_filtered
```

Train fertilizer recommendation MLP:

```bash
python neural_network_tabular.py --dataset fertilizer
```

## Outputs

Models are saved to:

```text
models/
```

Reports are saved to:

```text
reports/
```

These folders are ignored by Git because they are generated artifacts. Recreate
them by running the training commands above.
