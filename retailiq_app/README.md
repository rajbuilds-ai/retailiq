# RetailIQ: Retail BI & Customer Analytics (working model)

Upload a retail transactions file. The app cleans it, calculates KPIs, scores customers with RFM, clusters them with K-Means, analyses returns, and lets you download customer lists (for example the At-Risk list).

## Run it (Windows)
1. Install Python 3.10+ and open a terminal in this folder.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`
4. Upload your file in the sidebar, or tick "Use demo dataset" after placing `Online Retail.xlsx` in `data/raw/`.

## Your file needs
Invoice number, invoice date, quantity, unit price, customer ID. Optional: stock code, description, country. You match the columns in the app.

## Files
- `pipeline.py`: cleaning, KPIs, RFM, K-Means, returns (same rules as the notebooks)
- `app.py`: the Streamlit interface
- `requirements.txt`

## Checked on the UCI Online Retail dataset
Clean rows 531,232, revenue about £10.0M, 19,771 orders, 4,333 customers, return rate 2.30%, 870 Champions, K-Means clusters 685 / 1,637 / 834 / 1,177.

## Limits
- Built for retail-style transaction files. Cancellations are detected by an invoice prefix (default "C") or negative quantity.
- Orders with no customer ID are kept in revenue figures but cannot be scored by RFM.
- Tested on one dataset so far. Testing on a second dataset is the next step.
- Descriptive analysis only: it shows what happened, it does not predict.
