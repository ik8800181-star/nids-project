# Network Intrusion Detection System

A Python project comparing machine learning methods for classifying network connections as normal or attack traffic.

[Final notebook](NIDS_Project_Final.ipynb) · [Project report](NIDS_Project_Report.pdf) · [Download project ZIP](https://github.com/ik8800181-star/nids-project/raw/main/nids_project.zip)

## Explore the project

- [Streamlit app](app.py) — classify one connection or upload a batch of records.
- [Model code](nids_model.py) — inspect the algorithms and preprocessing.
- [Dataset](dataset/network_traffic.csv) — 15 input features and a binary label.
- [Plots](plots/) — compare the models and explore the training data.

![Model comparison](plots/model_comparison.png)

## Run locally

From the project directory, run these commands in a Python virtual environment.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The exported model is included. To regenerate it, run `python export_model.py`. For exploratory analysis, run `python data_checks_and_eda.py`.

The [original project notebook](NIDS_Project.ipynb) is included alongside the separately submitted [final notebook](NIDS_Project_Final.ipynb).
