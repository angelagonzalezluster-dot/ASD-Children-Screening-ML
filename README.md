# Child Autism Screening Questionnaire Reduction: Machine-Learning Project

## Project overview

This project investigates the following research question:

**How accurately can machine-learning models reproduce the existing child autism screening label when they use only 3, 5, or 7 of the 10 questionnaire responses?**

The project uses the public **Autism Spectrum Disorder Screening Data for Children** dataset from the UCI Machine Learning Repository (Dataset 419). It compares reduced-question models with a 10-question reference condition.

**Important:** This is a machine-learning study of how well models reproduce an existing screening label. It is **not** a study that diagnoses autism, validates a clinical screening instrument, or replaces assessment by qualified professionals.

## What is included in this repository?

- `ASD_Machine_Learning_Seven_Stages.ipynb` — the full experimental notebook, including the workflow, model evaluation, tuning, prediction example, and limitations.
- `ASD_Original_Presentation_Clean.ipynb` — a presentation-oriented copy of the notebook. It retains the main workflow and metric calculations but removes some verbose reporting and plotting.
- `requirements.txt` — Python package requirements used by the project.
- `data/Autism-Child-Data.arff` — the dataset file used by the notebook.
- `data/` — supporting data images.
- `results/tables/` — CSV files containing run-level results, summaries, selected questions, reference results, confusion counts, and environment information.
- `results/figures/` — generated charts and confusion-matrix figures.
- `results/tuned/` — hyperparameter-tuning results and a before/after comparison figure.

## Research design

The full notebook follows seven stages of a machine-learning workflow:

1. **Data collection:** Load the child screening dataset from the `data` folder.
2. **Data preparation:** Inspect the target and data, remove exact duplicate records, and use the ten binary questionnaire responses (`A1_Score` through `A10_Score`) as candidate inputs.
3. **Model selection:** Compare eight traditional machine-learning classifiers. A majority-class baseline is also calculated for reference; it is not counted as a machine-learning model.
4. **Model training:** Train and evaluate models using stratified train/test partitions.
5. **Model evaluation:** Summarize results and generate tables and figures.
6. **Model improvement:** Tune one hyperparameter per model for the seven-question, 80/20 reference experiment using stratified five-fold cross-validation on training data only.
7. **Prediction:** Demonstrate a prediction using a held-out record from the evaluation dataset.

The experiment tests four questionnaire lengths: **3, 5, 7, and 10 questions**. It uses seven training proportions (60%, 65%, 70%, 75%, 80%, 85%, and 90%) and ten random seeds (42–51). Models use matching partitions for fairer comparisons. The 80/20 split is the main reference comparison; the other ratios are used for sensitivity analysis.

Question selection is performed on training data only. The total questionnaire score is not used as a model input because it contains information from all ten answers and would cause data leakage in a reduced-question experiment.

The final design contains 2,240 machine-learning runs (eight models across the seven split ratios, four question counts, and ten seeds), plus 280 majority-baseline evaluations.

## Main findings

The final experiments show a tradeoff between the number of questionnaire items and the ability to reproduce the existing screening label.

- In the seven-question, 80/20 reference experiment, Logistic Regression achieved **88.97% mean accuracy**, **91.43% mean sensitivity**, **86.67% mean specificity**, **88.89% mean F1-score**, and **0.9632 mean ROC-AUC** across ten repetitions.
- In the reported Logistic Regression comparison, the ten-question condition achieved **99.83% mean accuracy**, compared with **88.97%** for seven questions. Reducing the number of questions therefore reduced the mean accuracy in this experiment.
- In the hyperparameter-tuning experiment, tuned Logistic Regression achieved **89.83% mean accuracy**, **92.86% sensitivity**, and **89.79% F1-score**.
- The leakage check showed why the total questionnaire score must be excluded: adding it to the seven-question Logistic Regression model increased accuracy from **88.97% to 95.69%**. This 6.72-percentage-point increase is misleading because the total score contains information from the questions withheld from the model.

These results are estimates from a relatively small dataset and repeated, overlapping holdout partitions. They should not be interpreted as clinical validation or evidence of diagnostic ability.

## Software requirements

The project was tested with Python 3.13. Python 3.12 may also work. The package versions are listed in `requirements.txt`.

Required software:
- Python
- JupyterLab
- The Python packages listed in `requirements.txt`

## How to run the full notebook

### 1. Download the project

Download this repository to your computer and extract the ZIP file. Keep the folder structure intact. In particular, the `data` folder must remain next to the notebooks.

### 2. Open a terminal in the project folder

Open the extracted project folder. Open PowerShell or Command Prompt in that folder (the folder containing `requirements.txt` and the notebooks).

### 3. Create and activate a virtual environment

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation, use Command Prompt:
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install the required packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Start JupyterLab

```bash
python -m jupyter lab
```

JupyterLab should open in your browser. If it does not, copy the local URL printed in the terminal and paste it into your browser.

### 6. Run the notebook

Open **`ASD_Machine_Learning_Seven_Stages.ipynb`**. Select the Python kernel associated with the environment you created. Run the cells from the beginning in order.

Do not skip the setup, data-loading, partition, or model-training cells. The full experiment can take time to run; Random Forest is among the slower models. To check reproducibility, restart the kernel and run all cells from the beginning.

The notebook loads the dataset using the relative path `data/Autism-Child-Data.arff`. For this reason, start JupyterLab from the project folder and do not move the notebook away from the `data` folder.

### Optional: run in Visual Studio Code

1. Open the extracted project folder in VS Code.
2. Install the **Python** and **Jupyter** extensions if they are not already installed.
3. Open `ASD_Machine_Learning_Seven_Stages.ipynb`.
4. Select the Python interpreter from the `.venv` environment as the notebook kernel.
5. Run the cells from top to bottom.

## Understanding the results

- `results/tables/all_runs.csv` — individual model-run results.
- `results/tables/summary_by_split.csv` — mean and sample standard deviation summarized by model, training ratio, and question count.
- `results/tables/reference_80_20.csv` — results for the 80/20 reference comparison.
- `results/tables/selected_questions.csv` — selected question items and sample sizes.
- `results/tables/reference_confusion_counts.csv` — example confusion counts for seed 42, seven questions, and the 80/20 split.
- `results/tables/environment.csv` — recorded package/environment versions.
- `results/tuned/tuning_runs.csv` and `results/tuned/tuning_summary.csv` — hyperparameter-tuning run details and summaries.
- `results/figures/` — charts and confusion matrices generated by the full notebook.
- `results/tuned/before_after.png` — fixed-versus-tuned comparison.

Values in the CSV result files are stored as fractions; multiply by 100 to express them as percentages. Error bars in the presentation figures represent standard deviations, not confidence intervals.

## Limitations and responsible interpretation

- The dataset is small (292 original records; 290 records in the cleaned experimental data).
- The target is the existing screening label and is derived from the ten questionnaire responses.
- Repeated train/test partitions overlap, so the random-seed results are not independent cohorts.
- Smaller test partitions can produce more variable estimates.
- The selected questions may differ across training partitions; a fixed short questionnaire has not been independently validated.
- The prediction example uses a held-out record from the same dataset, not an independent external dataset.
- The results measure reproduction of the dataset label, not clinical diagnosis.

Future work could test the approach on an independent dataset, investigate the stability of selected questions, and report additional uncertainty and statistical comparisons. Any clinical use would require appropriate independent validation and qualified clinical oversight.

## Data source and references

1. F. Thabtah, “Autistic Spectrum Disorder Screening Data for Children,” UCI Machine Learning Repository, 2017. https://doi.org/10.24432/C5659W
2. F. Thabtah, “Autism Spectrum Disorder Screening: Machine Learning Adaptation and DSM-5 Fulfillment,” in *Proceedings of the 1st International Conference on Medical and Health Informatics (ICMHI)*, 2017. https://doi.org/10.1145/3107514.3107515

## Project contributors

Austin Spoor and Angela Gonzales

Course: CSC 667

Instructor / professor mentor: [Add professor mentor's name]
