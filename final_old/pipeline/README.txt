Predictions on the TRAINING data: the models were trained on these same segments. They illustrate the pipeline and are NOT an evaluation (see steps 11-23).

Load a model:
  import joblib, step10_baseline_setup
  m = joblib.load('model_fused.joblib')
  iri = m['pipeline'].predict(df[m['columns']].to_numpy(float))
(step10_baseline_setup.py must be importable, because the pipeline uses its BlockWeight / ElbowPCA.)
