# MLOps Lifecycle and Production Pipelines

## Core Stages of MLOps
MLOps adapts DevOps principles to machine learning and AI systems so teams can ship reliable models continuously. A mature lifecycle covers six connected stages:

1. **Problem Framing and Data Collection:** Define measurable business metrics, curate labeled datasets, and track data lineage with versioning tools such as DVC or lakeFS.
2. **Feature Engineering and Experimentation:** Standardize transformations, avoid train-test leakage, and log hyperparameters, metrics, and artifacts in experiment trackers like MLflow or Weights & Biases.
3. **Model Packaging and CI/CD:** Containerize inference services, pin dependencies, and automate unit, data-schema, and model-quality regression tests before promotion.
4. **Deployment Strategies:** Roll out updates safely using canary releases, blue-green deployments, or shadow traffic to compare new versions against production baselines without risking users.
5. **Monitoring and Drift Detection:** Track latency, throughput, error rates, input data drift (for example, Population Stability Index or KS tests), and prediction quality degradation after launch.
6. **Feedback Loops and Retraining:** Capture human feedback and edge cases to trigger automated or scheduled retraining pipelines when performance drops below agreed thresholds.

## Governance and Reproducibility
Reproducibility requires versioning four assets together: source code, dataset snapshots, model weights/prompts, and runtime environment definitions. Without joint versioning, teams cannot reliably roll back broken releases or audit why an AI system produced a specific output.

## Key Risks in Production ML
- **Silent failures:** Unlike traditional software crashes, degraded models continue returning HTTP 200 responses with inaccurate outputs.
- **Training-serving skew:** Feature logic implemented differently in notebooks and production APIs causes sudden accuracy drops.
- **Cost runaway:** Unbounded retries, oversized prompts, or over-provisioned GPUs inflate operational costs quickly.
