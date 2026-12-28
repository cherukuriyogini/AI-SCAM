# AI-SCAM | SMS Spam Classification Experiment

This extension is an **SMS spam classifier**, not a universal scam detector. The existing heuristic, URL and optional LLM analysis remains unchanged. Predictions are an advisory signal in a separate result card; they never lower or replace existing risk scores. Existing history entries do not persist the new advisory field; new predictions appear on fresh analyses. No user message is sent to the ML training process.

## Dataset and attribution

Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. UCI lists 5,574 records and CC BY 4.0. The pipeline measures actual record counts and records the dataset SHA-256; report the actual clean count, not the catalog count. The original English SMS labels are ham/spam, not scam categories. Do not publish individual message text in reports.

## Run training and notebook

From the root of the AI-SCAM repository, using Python 3.11 or newer:

```bash
cd backend
python -m pip install -r requirements.txt -r ml/requirements-training.txt
python -m ml.train
python -m unittest discover -s tests -v
```

The trainer downloads the official UCI ZIP on first run. If the download is blocked, download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection, extract `SMSSpamCollection`, then run:

```bash
python -m ml.train --data /path/to/SMSSpamCollection
```

The `backend/ml/artifacts` folder will contain the trained pipeline, dataset audit and SHA-256, model-selection results, holdout metrics, EDA tables and PNG charts. Keep the model and raw data out of Git. To publish evidence, copy only the generated `metrics.json`, `cv_results.csv`, `eda_summary.csv` and charts into a separate `reports/` folder. Review word frequency exports before publishing; do not publish raw messages or identifiers.

To run the notebook, from repository root use `jupyter notebook notebooks/sms_spam_analysis.ipynb` and Run All. Save the executed notebook. This produces a clear finding comparing training-set message lengths, plus model comparison and test performance. The notebook and training script use the same reproducible pipeline.

## Experiment design

1. Parse labels and message text; remove empty records, contradictory duplicate labels and duplicate messages after whitespace/case normalization. Keep an audit of all removals.
2. Make an 80/20 stratified split with seed 42. Compute EDA on training data only.
3. Compare a majority-class baseline, TF-IDF + multinomial Naive Bayes, logistic regression and calibrated linear SVM. Fit the vectorizer inside each CV fold to avoid leakage. Select the non-baseline model with highest mean spam F1 over five folds, not the test set.
4. Evaluate the selected model on the held-out test set. Report accuracy, precision, recall, F1, average precision and a confusion matrix. Compare with the majority baseline on the same holdout. No fabricated results.
5. Limitations: an old, English-language SMS dataset; near-duplicates may still occur; probabilities are model estimates, not verified fraud probabilities; messages from other countries or platforms may behave differently. Never label a non-spam result as guaranteed safe.

## Run application

After training, from backend: `uvicorn main:app --host 0.0.0.0 --port 8000`. From frontend: `npm install` then `npm run dev`. Submit a text message to `/api/analyze`; the response includes `sms_prediction` if the trained artifact is available. A missing or incompatible model returns null and the original analyzer still works. The frontend displays the signal separately. This version does not persist predictions to history. Restart the backend after retraining.

Only load the locally generated joblib model; never load untrusted serialized files. Train and serve with the same scikit-learn version. For Render, after reviewing the branch and confirming network availability, configure the build command with rootDir `backend`:

```
pip install -r requirements.txt -r ml/requirements-training.txt && python -m ml.train
```

This requires build-time internet access and adequate resources. If training fails, retain the previous working deployment. The default deployment configuration is not modified by the patch. Test with synthetic messages first; do not submit private real SMS to public demo servers.

## Verification and resume evidence

`python -m unittest discover -s tests -v` verifies the full training and inference path on **synthetic** test fixtures. This is a software smoke test, not a model evaluation on UCI. The supplied package was smoke-tested locally; UCI download and original app integration could not be executed in the preparation environment. Run the real experiment and commit its notebook output before stating any score or findings on a resume. Review and understand all generated code; only claim work you actually carried out and can explain in Project Defense.

## Optional GitHub Actions experiment

After committing the workflow and having it available on the default branch, open GitHub Actions → SMS ML experiment → Run workflow. It executes the notebook on the official UCI dataset and uploads the executed notebook, charts and evaluation JSON/CSV. Download the artifact, review the findings, and commit the executed notebook and reviewed reports to the repository. No model artifact or raw text is uploaded. This workflow is provided but has not been run.
