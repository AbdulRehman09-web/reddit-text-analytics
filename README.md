# Reddit Text Analytics – MLOps Enabled Multiclass NLP Classification

Multiclass classification of Reddit comments into 3 categories using **TF-IDF + ensemble models**, wrapped in a complete **MLOps workflow** (DVC, MLflow local, ClearML, Docker) and deployed as a Flask web application on **Render**.

## 🎯 Project Goals

- Build a reproducible, production-like NLP classification pipeline
- Compare single model (LightGBM) vs stacking ensemble
- Implement modern MLOps practices locally + cloud deployment
- Create a simple web interface for real-time comment classification

## 📊 Dataset & Task

- **Input:** Cleaned Reddit comment text (`clean_comment`)
- **Target:** 3 classes (category labels)
- **Problem:** Multiclass text classification
- **Metric focus:** Macro F1-score (imbalanced classes expected)

## 🛠 Tech Stack

| Category              | Tools / Libraries                              |
|-----------------------|------------------------------------------------|
| Language              | Python 3.10                                    |
| Data                  | pandas                                         |
| NLP                   | scikit-learn → TF-IDF (1–3 grams)              |
| ML                    | scikit-learn, LightGBM, StackingClassifier     |
| Experiment tracking   | **MLflow** (local), **ClearML** (remote opt.)  |
| Data & model versioning | **DVC**                                      |
| Pipeline orchestration| **DVC pipelines**                              |
| Web app               | Flask + Gunicorn                               |
| Containerization      | Docker                                         |
| Deployment            | Render (Docker-based web service)              |

## 📂 Updated Project Structure

```
reddit-text-analytics/
│
├── data/
│   ├── raw/                # Original + split CSVs
│   ├── interim/            # Processed / vectorized ready data
│
├── src/
│   ├── data/
│   │   ├── data_ingestion.py
│   │   └── data_preprocessing.py
│   │
│   ├── model/
│   │   ├── model_building.py
│   │   ├── model_evaluation.py
│   │   └── register_model.py
│
├── flask_app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── style.css
│       └── script.js
│
├── models/                 # Git-ignored – managed by DVC
│   ├── lgbm_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── mlruns/                 # MLflow local tracking (git-ignored)
│
├── .dvc/
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
├── Dockerfile
├── .gitignore 
└── README.md
```

## 🔁 Full MLOps Training Pipeline (DVC)

The complete reproducible pipeline is defined in `dvc.yaml`:

```yaml
stages:
  data_ingestion:
    cmd: python src/data/data_ingestion.py
    deps:
      - src/data/data_ingestion.py
    params:
      - data_ingestion.test_size
    outs:
      - data/raw

  data_preprocessing:
    cmd: python src/data/data_preprocessing.py
    deps:
      - data/raw/train.csv
      - data/raw/test.csv
      - src/data/data_preprocessing.py
    outs:
      - data/interim

  model_building:
    cmd: python src/model/model_building.py
    deps:
      - data/interim/train_processed.csv
      - src/model/model_building.py
    params:
      - model_building.max_features
      - model_building.ngram_range
      - model_building.learning_rate
      - model_building.max_depth
      - model_building.n_estimators
    outs:
      - lgbm_model.pkl
      - tfidf_vectorizer.pkl

  model_evaluation:
    cmd: python src/model/model_evaluation.py
    deps:
      - lgbm_model.pkl
      - tfidf_vectorizer.pkl
      - data/interim/train_processed.csv
      - data/interim/test_processed.csv
      - src/model/model_evaluation.py
    outs:
      - experiment_info.json

  model_registration:
    cmd: python src/model/register_model.py
    deps:
      - experiment_info.json
      - src/model/register_model.py
```

### Pipeline Flow Explained

1. **data_ingestion**  
   → Loads original CSV  
   → Handles basic cleaning (nulls, duplicates)  
   → Splits → `train.csv` & `test.csv`  
   → Controlled by `test_size` in `params.yaml`

2. **data_preprocessing**  
   → Text cleaning (lowercase, remove URLs, emojis, punctuation, etc.)  
   → Saves processed train & test CSVs in `data/interim/`

3. **model_building**  
   → Fits **TF-IDF vectorizer** (1–3 grams, max_features)  
   → Trains **LightGBM** classifier  
   → Saves: `tfidf_vectorizer.pkl` + `lgbm_model.pkl`

4. **model_evaluation**  
   → Loads model + vectorizer  
   → Predicts on test set  
   → Computes classification report, confusion matrix  
   → Saves metrics → `experiment_info.json`

5. **model_registration**  
   → Reads metrics from `experiment_info.json`  
   → Logs model & metrics to **MLflow** (local) and/or **ClearML**  
   → Can register "production" model (simple logic or threshold-based)

Run the full pipeline:

```bash
dvc repro
```

Visualize DAG:

```bash
dvc dag
```

## 🚀 How to Run Locally (Development)

1. Clone repository

```bash
git clone https://github.com/your-username/reddit-text-analytics.git
cd reddit-text-analytics
```

2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate    # Linux/macOS
# or
venv\Scripts\activate       # Windows
```

3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. Run full pipeline

```bash
dvc repro
```

5. (Optional) Start MLflow UI

```bash
mlflow ui
# → open http://127.0.0.1:5000
```

6. Run Flask web application locally

```bash
cd flask_app
python app.py
# → open http://127.0.0.1:5000
```

## 🐳 Docker + Render Deployment

### Build & test locally

```bash
docker build -t reddit-text-analytics .
docker run -p 10000:10000 -e PORT=10000 reddit-text-analytics
```

### Deploy on Render

1. Push code to GitHub
2. Create new **Web Service** on Render
3. Choose **Docker** environment
4. Set **PORT** environment variable:

```
PORT=10000
```

5. Deploy

The Flask app will be available at your Render URL.

## 🔮 Future Work / Roadmap

- Replace TF-IDF + LightGBM with fine-tuned **DistilBERT** / **DeBERTa**
- Add **model monitoring** (evidently, alibi-detect)
- Implement **CI/CD** (GitHub Actions → Render auto-deploy)
- Add **A/B testing** endpoint in Flask
- Move MLflow → MLflow on AWS / GCP / Databricks
- Kubernetes instead of Render

## ❤️ Acknowledgments

Inspired by modern MLOps practices and love for Reddit data ❤️

## 👤 Author

**Abdul Rehman**  
BS Artificial Intelligence – SZABIST  
Aspiring MLOps / Data Science Engineer

⭐ Feel free to star the repository if you find it useful!