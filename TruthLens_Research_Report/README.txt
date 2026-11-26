TRUTHLENS AI — RESEARCH REPORT EVIDENCE PACKAGE

Included:
1. project_evidence.json — checkpoint manifests, supporting metric reports,
   database schema and project evidence.
2. database_statistics.json — 16 model evaluation records, model metadata,
   dataset distributions, dataset registry and error summaries.
3. consistency_training_metrics.json — multimodal consistency metrics.
4. hard_negative_metrics.json — hard-negative evaluation metrics.

IMPORTANT RESEARCH CAVEATS:
- Text models with completed evaluations: BERT, RoBERTa, DistilBERT,
  TF-IDF + Logistic Regression.
- DeBERTa-v3 status is Failed; no evaluation metrics are available.
- CNN models with completed evaluations: DenseNet-121, EfficientNet-B0,
  ResNet-50 and Xception.
- Four fusion architectures are marked Not Trained.
- Text dataset leakage audit reports zero source-group overlap.
- Image dataset leakage audit reports six source-group overlaps;
  its leak_free flag is false. Interpret image test metrics cautiously.
- Do not claim multimodal fusion is trained or validated.
- Do not invent missing experiments, metrics, or SOTA comparisons.
- Published SOTA results must be cited separately and compared cautiously.
- No model checkpoints, source datasets, SQLite databases or project code
  are included in this package.
