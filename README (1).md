# Personality Trait Prediction from Essays

This project is my submission for the AI/ML Engineer take-home assignment. The idea is to see how well we can predict the five Big Five personality traits from a person's written essay. I wanted to check whether a fine-tuned transformer or a larger language model actually gives better results than a simple machine learning baseline.

## Dataset

I used `essays.csv` from the [SenticNet personality detection repository](https://github.com/SenticNet/personality-detection). It contains 2,467 student essays with five binary labels:

- EXT: Extraversion
- NEU: Neuroticism
- AGR: Agreeableness
- CON: Conscientiousness
- OPN: Openness

The essay text is the only model input. I used the author ID only for splitting the data. The CSV is read using `cp1252` encoding, and the labels are converted from `y/n` to `1/0`.

## How to run the notebook

I recommend Google Colab because both transformer experiments need a CUDA GPU. The saved notebook results were produced using a Tesla T4. No paid API or API key is needed.

1. Open [Google Colab](https://colab.research.google.com/) and upload `personality_traits_single (1)(1).ipynb` using **File > Upload notebook**.
2. Go to **Runtime > Change runtime type**, select a T4 GPU if available, and save the settings.
3. Select **Runtime > Run all**, or execute the cells from top to bottom. The notebook installs the required dependencies, downloads the dataset and model weights, trains the models, evaluates them and exports the results.
4. Check the model comparison table in section 9 of the notebook.
5. In section 10, uncomment the two download lines to download `evaluation_results.zip`. Alternatively, download it from the Colab Files panel.

The main libraries are NumPy, pandas, scikit-learn, joblib, PyTorch, Transformers (4.51.3), Accelerate, bitsandbytes and safetensors. The notebook contains the installation commands and uses the PyTorch version available in the Colab runtime.

If running only the baseline locally, open the notebook in Jupyter or VS Code with a Python kernel and run sections 1–5. A GPU is not required for those sections.

### If something fails

- If the dataset download fails, download `essays.csv` manually from the repository above and place it inside `data/` in the notebook's working directory. In Colab, that is normally `/content/data/essays.csv`.
- If CUDA is unavailable, check the Colab runtime settings before running sections 6–8. The LLM also needs enough GPU memory and disk space for the model weights.
- If a dependency installation requires a runtime restart, restart and run the cells again in order.
- The LLM saves predictions after each essay, so an interrupted run can resume using the existing output files in the same session. For a completely fresh experiment, back up the results and use a clean `notebook_outputs/` folder. Colab's temporary files may be lost when the runtime is reset.

## Data split and evaluation

I kept a fixed random seed of 42 and split the data by author to avoid leakage between training and evaluation. I also included checks for duplicate essays, invalid labels and overlapping authors.

| Split | Essays |
| --- | ---: |
| Training | 1,973 |
| Validation | 247 |
| Test | 247 |

I selected 100 essays from the held-out test set using the same seed. Both trained models are evaluated on all 247 test essays and on this shared subset of 100. The LLM is evaluated twice on the same 100 essays. This gives a like-for-like comparison without needing to run the LLM on the entire test set.

The notebook saves the split indices, dataset SHA-256 hash and random seed in `split.json`. Python, NumPy and PyTorch seeds are set where applicable. The two LLM passes use different but fixed seed schedules based on 42 and 43 to measure repeatability under sampling. Results may still vary slightly with hardware or library versions.

## Approaches

### 1. TF-IDF and Logistic Regression

I started with this model because it is quick to train and provides a useful reference point. I used word unigrams and bigrams, a vocabulary limit of 30,000 features and five independent logistic regression classifiers through `MultiOutputClassifier`. The vectorizer and classifiers are fitted only on the training data.

### 2. Fine-tuned DistilBERT

I used `distilbert/distilbert-base-uncased` with a five-label classification head and fine-tuned the model for three epochs with a batch size of 8 and an AdamW learning rate of `2e-5`. I used mixed precision to keep the experiment suitable for a free GPU. The best checkpoint is selected using validation macro-F1, not the test set.

DistilBERT has a 512-token input limit. For longer essays, I kept the beginning and end of the text within the available token budget. This is a simple way to retain information from both ends without increasing training cost, although it can miss useful information in the middle.

### 3. Zero-shot Qwen2.5-7B-Instruct

For the large LLM comparison, I used `Qwen/Qwen2.5-7B-Instruct` with 4-bit NF4 quantization and no additional training. The prompt describes each personality trait and asks the model to return only a JSON object containing five `y/n` labels. I used a temperature of 0.2 and top-p of 0.95.

The prompt treats the essay as data rather than instructions. Invalid JSON responses or labels are counted as errors. The LLM retains up to 7,800 essay tokens, keeping both ends if truncation is required, with an overall prompt limit of 8,192 tokens.

## Results

These are the recorded results from the submitted notebook, rounded for readability. The trait order in each list is **EXT / NEU / AGR / CON / OPN**. F1 is calculated for the positive (`y`) class of each trait; macro-F1 is the mean of those five scores.

### Comparison on the same 100 test essays

| Approach | Essays | Accuracy per trait | F1 per trait | Macro-F1 | Estimated USD / 1,000 essays |
| --- | ---: | --- | --- | ---: | ---: |
| TF-IDF + Logistic Regression | 100 | .57 / .64 / .50 / .49 / .66 | .6195 / .6727 / .5902 / .4848 / .7069 | .6148 | $0.000016 |
| DistilBERT | 100 | .54 / .59 / .59 / .44 / .57 | .6102 / .6870 / .6667 / .5333 / .4819 | .5958 | $0.00243 |
| Qwen2.5-7B (first pass) | 100 | .57 / .58 / .53 / .52 / .57 | .3385 / .6818 / .6466 / .0000 / .6667 | .4667 | $0.38095 |

### Full test set

| Approach | Essays | Accuracy per trait | F1 per trait | Macro-F1 |
| --- | ---: | --- | --- | ---: |
| TF-IDF + Logistic Regression | 247 | .5830 / .5870 / .5506 / .5304 / .6356 | .6508 / .5920 / .6498 / .5360 / .6786 | .6215 |
| DistilBERT | 247 | .5304 / .5506 / .5587 / .4737 / .5951 | .6081 / .6408 / .6495 / .5578 / .5050 | .5922 |

The LLM returned valid JSON labels for all 200 predictions across the two passes. All five predictions matched between passes for 94 out of 100 essays, and individual trait labels matched 98.4% of the time. However, consistency does not necessarily mean the predictions are correct. For example, the LLM had zero F1 for conscientiousness in both passes.

The cost figures are estimates based on measured inference time and assumed compute rates of $0.05/hour for CPU and $0.50/hour for GPU. The trained-model estimates use full-test inference timing; the LLM estimate uses the average time per call across both passes. These are not actual charges or provider list-price quotes, and they exclude training, model loading and infrastructure overhead. Running two LLM calls per essay would approximately double its estimated single-pass cost.

## What I take away from the results

The simple baseline performed better overall than both transformer approaches in this experiment. It is also much cheaper to run. I would keep it as a reference model for further development, rather than deploy any of these models directly for real decisions about people. The exact-match rate on the shared 100 essays was only 4% for the baseline and DistilBERT and 5% for the LLM.

The dataset is small and limited to student essays. Text alone is not sufficient to establish someone's personality reliably. With more time, I would explore chunk-based document encoding, validation-based threshold tuning, stronger baselines, repeated splits, error analysis by trait and testing on more representative data. I would also check calibration, privacy and fairness before considering any production use.

## Output files

Running the notebook creates the following files inside `notebook_outputs/`:

| File | Purpose |
| --- | --- |
| `split.json` | Dataset hash, split indices and seed |
| `baseline.joblib` | Trained baseline model |
| `distilbert/` | Best fine-tuned checkpoint and tokenizer |
| `baseline_metrics.json`, `finetuned_metrics.json`, `llm_metrics.json` | Evaluation results and timing |
| `baseline_predictions.csv`, `finetuned_predictions.csv` | Full-test predictions |
| `llm_config.json`, `llm_pass1.jsonl`, `llm_pass2.jsonl` | LLM settings and resumable prediction records |
| `llm_pass1_predictions.csv`, `llm_pass2_predictions.csv` | Predictions for the two LLM passes |
| `comparison.csv` | Combined evaluation table |

The final `evaluation_results.zip` contains the JSON, JSONL and CSV outputs, but not the trained model weights or original essays. The exported prediction records use row IDs rather than raw essay text.

## AI tool usage

ChatGPT was used to review the notebook against the assignment instructions and help draft this README. The reported metrics are taken from the notebook's saved execution outputs.
