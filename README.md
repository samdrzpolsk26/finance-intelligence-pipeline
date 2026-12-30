# Finance Intelligence Pipeline — PDF to Warehouse to Forecast

> **Problem:** financial data arrives as PDFs, exports and spreadsheets; reporting from them by hand is slow, error-prone and never up to date.
>
> **For whom:** finance, operations and BI teams that need a repeatable pipeline from messy source documents to clean tables, dashboards and forecasts.
>
> **What this demonstrates:** end-to-end data engineering — PDF parsing (pdfplumber), idempotent ingestion, a MySQL staging + data-mart model, rule-based categorisation, feature engineering, XGBoost classification and Prophet forecasting, scheduled with APScheduler.
>
> **Privacy note:** run this only on **your own data or sample data**. Never commit real bank statements, credentials or personal financial records to a repository; use `.env` locally (see `.env.example`). This portfolio repo does not publish anyone's real banking data.
>
> **Hire me on Fiverr** — data / Power BI packages from **150 USD**: https://www.fiverr.com/samrdzv1/design-clean-and-interactive-power-bi-dashboards-for-your-business

---

## Architecture

```
PDF export ──▶ Ingestion (pdfplumber) ──▶ MySQL staging (raw_transactions)
                                              │
                                   Transform: categoriser, features, dedup
                                              │
                                   MySQL data mart (fact + dimensions + monthly aggregates)
                                              │
                          EDA / reports / Power BI        XGBoost + Prophet forecasting
```

## Features

- Regex-based PDF statement parser with UTF-8 / Polish character handling and multi-line merchant names
- Idempotent ingestion — re-running does not create duplicates
- Star-style MySQL model (`fact_transactions`, `dim_categories`, monthly spending aggregates) ready for Power BI
- XGBoost transaction classification and Prophet cash-flow forecasting
- Tests, SQL scripts, notebooks and docs included; scheduled runs via APScheduler

## Project structure

```
config/  docs/  notebooks/  sql/  src/  tests/
.env.example  pipeline.py  requirements.txt
```

## Quick start

```bash
git clone https://github.com/samdrzpolsk26/finance-intelligence-pipeline.git
cd finance-intelligence-pipeline
cp .env.example .env   # your local MySQL credentials — never commit .env
pip install -r requirements.txt
python pipeline.py
```

## Stack

Python · pdfplumber · MySQL · SQL · XGBoost · Prophet · pandas · Power BI-ready modelling

## Hire me

Need a pipeline like this for your invoices, statements, exports or operational files — ending in a clean dashboard? **Packages from 150 USD on Fiverr:** https://www.fiverr.com/samrdzv1/design-clean-and-interactive-power-bi-dashboards-for-your-business
