# Hidden Camera Detection using IoT Traffic Analysis

This project aims to detect hidden cameras in network environments by analyzing network traffic flow patterns. The approach leverages machine learning and deep learning models to learn distinct traffic behaviors indicative of camera operations, such as streaming and uploading large bursts of data.

## Datasets

- **Primary dataset:** [UNSW-IoTraffic](https://iotanalytics.unsw.edu.au/unsw-iotraffic.html). A multi-resolution consumer-IoT dataset with 27 devices. (Download `flows.zip`)
- **Secondary dataset (verification):** [UNSW daily traces](https://iotanalytics.unsw.edu.au/iottraces.html). Contains 20 daily traces in raw PCAP and processed CSV form.
- **Supplementary benchmark (optional):** [N-BaIoT](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot).

## Requirements

### Software Requirements
- **Python 3.8+** used python 3.11
- **Libraries:** Listed in `requirements.txt`. Key dependencies include:
  - `pandas`, `numpy` (Data manipulation)
  - `scikit-learn` (Classical ML models)
  - `tensorflow` (Deep Learning models)
  - `matplotlib`, `seaborn` (Visualizations)

### Hardware Requirements
- **RAM:**  Minimum 16GB (32GB+ recommended) due to the large dataset sizes.
- **Storage:** ~15GB of free disk space for raw and processed datasets.
- **GPU (Optional):** A CUDA-compatible GPU is recommended to accelerate training for Deep Learning models (CNN, LSTM).

## Reproduction Steps

Follow these instructions to reproduce the project results exactly:

1. **Environment Setup:**
   Create a Python virtual environment and install the required dependencies:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate   # Windows
   # source .venv/bin/activate # macOS/Linux
   pip install -r requirements.txt
   ```

2. **Dataset Acquisition:**
   Download the required datasets and place them in the corresponding directories:
   - **Primary Dataset:** Download the [UNSW-IoTraffic](https://iotanalytics.unsw.edu.au/unsw-iotraffic.html) `flows.zip` file. Extract the contents directly into `data/raw/unsw_iotraffic/flows/`.
   - **Secondary Dataset:** Download the [UNSW daily traces](https://iotanalytics.unsw.edu.au/iottraces.html). Place the processed CSV files into `data/raw/unsw_daily_traces/`.

3. **Data Preprocessing:**
   *(Optional)* If dataset file names differ from expectations, adjust the `CAMERA_KEYWORDS` and `NON_CAMERA_KEYWORDS` inside `src/config.py`.

4. **Run the Analysis Pipeline:**
   Execute the following scripts sequentially from the project root directory to reproduce all results:
   
   ```bash
   # Step 1: Parse and combine the primary IoT dataset
   python src/prepare_unsw_iotraffic.py

   # Step 2: Parse and combine the secondary daily traces (Optional, for cross-dataset verification)
   python src/prepare_unsw_daily.py

   # Step 3: Train and evaluate Classical Machine Learning models (RF, SVM, MLP)
   python src/train_ml.py

   # Step 4: Train and evaluate Deep Learning models (CNN, LSTM)
   python src/train_dl.py

   # Step 5: Generate performance metric summaries, plots, and tables
   python src/report_tables.py
   ```
   
   Upon completion, all trained models, performance metric CSVs, and generated figures will be saved in the `results/` directory.

## Directory Structure

```
hidden-camera-project/
├── data/
│   ├── raw/
│   │   ├── unsw_iotraffic/
│   │   ├── unsw_daily_traces/
│   │   └── nbaiot/
│   └── processed/
├── results/
│   ├── models/
│   ├── metrics/
│   └── figures/
├── src/
│   ├── config.py
│   ├── utils.py
│   ├── prepare_unsw_iotraffic.py
│   ├── prepare_unsw_daily.py
│   ├── train_ml.py
│   ├── train_dl.py
│   └── report_tables.py
├── notebooks/
│   └── explore.ipynb
├── requirements.txt
└── README.md
```
