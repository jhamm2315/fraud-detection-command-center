# OmniEdge Fraud Detection Command Center

AI-powered fraud intelligence platform designed to detect suspicious transactions, rank financial exposure, prioritize investigator workflows, and generate executive-ready fraud strategy outputs.

This project demonstrates an end-to-end machine learning workflow that transforms raw transaction data into production-style fraud scores, anomaly signals, investigator action plans, and leadership-facing risk summaries.

---

## Executive Overview

Fraud detection is one of the most operationally sensitive and financially material problems in modern payments, banking, e-commerce, and fintech environments.

Most organizations struggle with three recurring issues:

- identifying fraud quickly enough to prevent losses
- prioritizing investigator time efficiently
- translating model outputs into operational actions

The OmniEdge Fraud Detection Command Center was built to demonstrate how a modern fraud analytics system can move beyond model experimentation and deliver real decision support for fraud operations and executive leadership.

This platform enables stakeholders to answer high-value questions such as:

- Which transactions are most likely to be fraudulent?
- How much financial exposure exists in the current queue?
- Which model performs best for production use?
- Which suspicious transactions should investigators review first?
- Which fraud-control strategies have the greatest potential impact?

---

## Business Problem

Fraud operations teams often face:

1. **high transaction volumes with low fraud incidence**
2. **severe class imbalance that makes fraud hard to detect**
3. **limited prioritization across suspicious cases**
4. **weak linkage between model outputs and investigator workflows**
5. **insufficient executive visibility into fraud exposure**

This project addresses those challenges by combining machine learning, anomaly detection, transaction risk scoring, case-routing logic, and executive strategy outputs into a single fraud decision platform.

---

## Solution Summary

The platform combines:

- raw transaction ingestion
- schema validation and profiling
- fraud-specific feature engineering
- supervised fraud classification
- anomaly detection
- transaction-level risk scoring
- investigator case queue generation
- fraud playbook creation
- executive fraud summary generation

The result is a consulting-grade fraud intelligence system that translates predictive analytics into practical fraud-control operations.

---

## Core Capabilities

### 1. Fraud Prediction
Predicts fraud probability for each transaction using multiple machine learning models.

### 2. Model Benchmarking
Compares Logistic Regression, Random Forest, and XGBoost to identify the strongest production fraud classifier.

### 3. Anomaly Detection
Uses Isolation Forest as a secondary anomaly signal to supplement supervised fraud detection.

### 4. Risk Segmentation
Classifies transactions into:

- Critical
- High
- Medium
- Low
- Minimal

### 5. Investigator Queue Prioritization
Ranks suspicious transactions by probability, estimated loss, and alert priority for fraud operations teams.

### 6. Financial Exposure Analysis
Quantifies the potential financial exposure associated with suspicious and high-risk transactions.

### 7. Executive Decision Outputs
Produces strategy summaries, fraud playbooks, and leadership-ready analytical artifacts.

---

## Business Questions This Platform Answers

This system is designed to support fraud operations, analytics leaders, and executive stakeholders around questions like:

- Which suspicious transactions should be reviewed first?
- Which fraud-risk segments carry the greatest financial exposure?
- Which model should be deployed in production?
- How effective is anomaly detection compared to supervised models?
- Which case actions and review channels should be prioritized?
- Where should fraud-control resources be concentrated first?

---

## End-to-End Architecture

Raw Transaction Data  
↓  
Schema Validation and Profiling  
↓  
Fraud Feature Engineering  
↓  
Supervised Fraud Model Training  
↓  
Anomaly Detection Layer  
↓  
Transaction Risk Scoring  
↓  
Fraud Case Queue and Investigator Routing  
↓  
Executive Fraud Summary Outputs  
↓  
Fraud Detection Analysis Notebook

---

## Repository Structure

```text
fraud-detection-command-center/
│
├── config/
│   └── settings.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── executive_insights.csv
│   └── fraud_analytic_summary.xlsx
│
├── logs/
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   └── isolation_forest_model.pkl
│
├── notebooks/
│
├── scripts/
│   ├── 01_ingest_transaction_data.py
│   ├── 02_validate_and_profile_data.py
│   ├── 03_feature_engineering.py
│   ├── 04_train_models.py
│   ├── 05_evaluate_models.py
│   ├── 06_score_transactions.py
│   ├── 07_generate_case_actions.py
│   └── 08_generate_executive_summary.py
│
├── fraud_detection_analysis.ipynb
├── requirements.txt
└── README.md
