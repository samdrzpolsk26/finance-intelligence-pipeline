┌─────────────────────────────────────────────────────────────────────┐
│                    FINANCE INTELLIGENCE PIPELINE                    │
│                                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────────────────┐   │
│  │ PDF Bank │───▶│  Ingestion   │───▶│  MySQL Staging Layer    │   │
│  │  Export  │    │ (pdfplumber) │    │  (raw_transactions)     │   │
│  └──────────┘    └──────────────┘    └────────────┬────────────┘   │
│                                                    │                 │
│                                         ┌──────────▼────────────┐   │
│                                         │   Transform Layer     │   │
│                                         │  - Smart Categorizer  │   │
│                                         │  - Feature Engineering│   │
│                                         │  - Deduplication      │   │
│                                         └──────────┬────────────┘   │
│                                                    │                 │
│                                         ┌──────────▼────────────┐   │
│                                         │   MySQL Data Mart     │   │
│                                         │  - fact_transactions  │   │
│                                         │  - dim_categories     │   │
│                                         │  - agg_monthly_spending│   │
│                                         └────┬───────────┬──────┘   │
│                                              │           │          │
│                                   ┌──────────▼──┐  ┌─────▼──────────┐│
│                                   │  EDA Engine │  │  ML Predictor  ││
│                                   │  + Reports  │  │  XGBoost +     ││
│                                   │  + Power BI │  │  Prophet SHAP  ││
│                                   └─────────────┘  └────────────────┘│
│                                                                     │
│              ┌─────────────────────────────────────────────┐        │
│              │   APScheduler — Fully Automated             │        │
│              └─────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────┘
```[reference:4]

---

## ✨ Features

### 📄 Intelligent PDF Parsing
- Regex-powered parser tuned to Erste Bank Poland statement format[reference:5]
- Handles multi-line merchant names and Polish characters (UTF-8)[reference:6]
- Differentiates: BLIK payments, VISA card transactions, transfers, salary, refunds[reference:7]
- Idempotent ingestion — no duplicates on re-run[reference:8]

### 🗄️ Two-Layer MySQL Data Warehouse
- **Staging layer**: Raw, untransformed data for auditability and re-processing[reference:9]
- **Data Mart layer**: Clean, categorized, feature-rich tables ready for BI tools[reference:10]
- Stored procedures for incremental loads[reference:11]
- Full referential integrity with foreign keys[reference:12]

### 🏷️ Smart Transaction Categorizer
- 14 spending categories mapped from 80+ known Polish merchants[reference:13]
- Regex-based fallback for unknown merchants[reference:14]
- Extensible merchant dictionary (`config/merchants.py`)[reference:15][reference:16]

### 📊 EDA Engine
- 12 automated visualizations saved to `reports/figures/`[reference:17]
- Monthly spending trends, category breakdowns, daily heatmaps[reference:18]
- Spending velocity analysis, income vs expense curves[reference:19]
- Power BI `.pbix` connection guide included[reference:20]

### 🤖 ML Spending Predictor
- **Prophet**: Time series decomposition — trend, weekly, monthly seasonality[reference:21]
- **XGBoost**: Category-level regression with lag features[reference:22]
- **SHAP**: Feature explainability for every prediction[reference:23]
- Model serialization to `models/` with versioning[reference:24]

### ⚙️ Full Automation
- APScheduler-based scheduler (configurable: daily / weekly)[reference:25]
- Watches a target folder for new PDFs and auto-processes[reference:26]
- Sends optional email summary (SMTP configurable)[reference:27]
- Logs everything to `outputs/pipeline.log`[reference:28]

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|-------|------------|-----|
| PDF Parsing | `pdfplumber` | Superior text extraction with coordinate awareness[reference:29] |
| Data Storage | `MySQL 8.0` | Production-grade relational DB, Power BI native connector[reference:30] |
| ORM / Queries | `SQLAlchemy` + raw SQL | Best of both worlds — ORM for CRUD, raw SQL for analytics[reference:31] |
| Data Processing | `pandas`, `numpy` | Industry standard for tabular data[reference:32] |
| ML - Time Series | `Prophet` | Handles seasonality, holidays naturally[reference:33] |
| ML - Regression | `XGBoost` | Best-in-class for tabular features[reference:34] |
| Explainability | `SHAP` | Model transparency, not black boxes[reference:35] |
| Visualization | `matplotlib`, `seaborn` | Publication-quality static charts[reference:36] |
| Scheduling | `APScheduler` | Lightweight, Pythonic cron-like scheduler[reference:37] |
| Config | `python-dotenv` | 12-factor app compliance[reference:38] |

For a complete list of dependencies, see [`requirements.txt`](requirements.txt)[reference:39].

---

## 📁 Project Structure
