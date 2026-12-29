"""RetailIQ pipeline: clean -> KPIs -> RFM -> K-Means -> returns.
Same rules as the notebooks, wrapped as functions that work on any retail transaction file."""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REQUIRED = ['InvoiceNo', 'InvoiceDate', 'Quantity', 'UnitPrice', 'CustomerID']
OPTIONAL = ['StockCode', 'Description', 'Country']
JUNK = ['POST', 'D', 'M', 'DOT', 'CRUK', 'BANK CHARGES', 'AMAZONFEE', 'S', 'B', 'PADS', 'C2']
JUNK_LABELS = {'POST': 'Postage charge', 'D': 'Discount entry', 'M': 'Manual entry', 'DOT': 'Dotcom postage', 'CRUK': 'Charity commission', 'BANK CHARGES': 'Bank charges', 'AMAZONFEE': 'Amazon fee', 'S': 'Samples', 'B': 'Bad-debt adjustment', 'PADS': 'Pads (not a real product line)', 'C2': 'Carriage charge'}
SEGMENTS = ['Champions', 'Loyal', 'Potential', 'Need Attention', 'At Risk', 'Lost']

def load_file(f, name=None):
    name = (name or getattr(f, 'name', str(f))).lower()
    return pd.read_excel(f) if name.endswith(('.xlsx', '.xls')) else pd.read_csv(f)

def guess_mapping(cols):
    """Guess which uploaded column is which field, from common names."""
    hints = {'InvoiceNo': ['invoice', 'order'], 'InvoiceDate': ['date', 'time'], 'Quantity': ['quantity', 'qty'],
             'UnitPrice': ['price'], 'CustomerID': ['customer', 'cust'], 'StockCode': ['stock', 'sku', 'product_id'],
             'Description': ['descr', 'product', 'item'], 'Country': ['country']}
    out = {}
    for field, keys in hints.items():
        out[field] = next((c for c in cols if any(k in c.lower() for k in keys)), None)
    return out

def standardize(raw, mapping):
    df = pd.DataFrame({k: raw[v] for k, v in mapping.items() if v})
    for c in OPTIONAL:
        if c not in df: df[c] = 'Unknown'
    df['InvoiceNo'] = df['InvoiceNo'].astype(str)
    df['StockCode'] = df['StockCode'].astype(str)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    for c in ['Quantity', 'UnitPrice', 'CustomerID']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def quality_report(df):
    return {'Rows': len(df), 'Missing customer ID': int(df.CustomerID.isna().sum()),
            'Missing customer ID %': round(df.CustomerID.isna().mean() * 100, 1),
            'Duplicate rows': int(df.duplicated().sum()), 'Price <= 0': int((df.UnitPrice <= 0).sum()),
            'Negative quantity': int((df.Quantity < 0).sum()), 'Bad dates': int(df.InvoiceDate.isna().sum()),
            'Date range': f"{df.InvoiceDate.min():%Y-%m-%d} to {df.InvoiceDate.max():%Y-%m-%d}"}

def find_bulk_cancelled(df, threshold=5000, cancel_prefix='C'):
    """Huge orders cancelled in full by the same customer: they would inflate revenue. Returns invoice numbers + a table."""
    canc = df[(df.InvoiceNo.str.startswith(cancel_prefix)) & (df.Quantity.abs() >= threshold)]
    pairs = []
    for _, c in canc.iterrows():
        m = df[(df.CustomerID == c.CustomerID) & (df.StockCode == c.StockCode) & (df.Quantity == -c.Quantity) & (~df.InvoiceNo.str.startswith(cancel_prefix))]
        for _, o in m.iterrows():
            pairs.append({'Order': o.InvoiceNo, 'Cancellation': c.InvoiceNo, 'Customer': c.CustomerID,
                          'Product': str(o.Description)[:40], 'Units': int(o.Quantity), 'Value (£)': round(o.Quantity * o.UnitPrice, 2)})
    return pd.DataFrame(pairs)

def clean(df, cancel_prefix='C', junk=None, remove_invoices=()):
    junk = [j.upper() for j in (JUNK if junk is None else junk)]
    n0 = len(df); steps = [('Raw rows', n0, 0)]
    d = df.dropna(subset=['InvoiceDate', 'Quantity', 'UnitPrice']); steps.append(('Invalid dates / numbers', len(d), n0 - len(d)))
    a = len(d); d = d.drop_duplicates(); steps.append(('Duplicate rows', len(d), a - len(d)))
    a = len(d); d = d[d.UnitPrice > 0]; steps.append(('Price zero or less', len(d), a - len(d)))
    a = len(d); d = d[~d.StockCode.str.upper().isin(junk)]; steps.append(('Non-product codes', len(d), a - len(d)))
    a = len(d); d = d[~d.InvoiceNo.isin(list(remove_invoices))]; steps.append(('Bulk orders cancelled at once', len(d), a - len(d)))
    d = d.copy()
    d['Description'] = d.Description.astype(str).str.strip().str.upper()
    d['Revenue'] = d.Quantity * d.UnitPrice
    d['Month'] = d.InvoiceDate.dt.to_period('M').astype(str)
    d['Hour'] = d.InvoiceDate.dt.hour
    d['Weekday'] = d.InvoiceDate.dt.day_name()
    d['IsCancelled'] = d.InvoiceNo.str.startswith(cancel_prefix) | (d.Quantity < 0)
    sales, returns = d[~d.IsCancelled].copy(), d[d.IsCancelled].copy()
    returns['Loss'] = returns.Revenue.abs()
    return d, sales, returns, pd.DataFrame(steps, columns=['Step', 'Rows left', 'Removed'])

def kpis(sales, returns):
    rev, orders = sales.Revenue.sum(), sales.InvoiceNo.nunique()
    return {'Total revenue': rev, 'Orders': orders, 'Avg order value': rev / orders,
            'Customers': sales.CustomerID.nunique(), 'Returns value': returns.Loss.sum(),
            'Return rate %': returns.Loss.sum() / rev * 100}

def monthly(sales, returns):
    m = pd.DataFrame({'Sales': sales.groupby('Month').Revenue.sum(), 'Returns': returns.groupby('Month').Loss.sum()}).fillna(0)
    m['Return %'] = (m.Returns / m.Sales * 100).round(2)
    return m

def rfm(sales):
    known = sales[sales.CustomerID.notna()]
    snap = known.InvoiceDate.max() + pd.Timedelta(days=1)
    r = known.groupby('CustomerID').agg(Recency=('InvoiceDate', lambda x: (snap - x.max()).days),
                                        Frequency=('InvoiceNo', 'nunique'), Monetary=('Revenue', 'sum')).reset_index()
    r['R'] = pd.qcut(r.Recency, 4, labels=[4, 3, 2, 1]).astype(int)
    r['F'] = pd.qcut(r.Frequency.rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int)
    r['M'] = pd.qcut(r.Monetary, 4, labels=[1, 2, 3, 4]).astype(int)
    r['Score'] = r.R + r.F + r.M
    def seg(x):
        if x.Score >= 11: return 'Champions'
        if x.Score >= 9: return 'Loyal'
        if x.Score >= 6 and x.R >= 3: return 'Potential'
        if x.R <= 2 and x.F >= 3: return 'At Risk'
        if x.Score >= 6: return 'Need Attention'
        return 'Lost'
    r['Segment'] = r.apply(seg, axis=1)
    return r

def _features(r):
    return StandardScaler().fit_transform(np.log1p(r[['Recency', 'Frequency', 'Monetary']]))

def elbow(r, ks=range(2, 9)):
    X = _features(r); out = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=42).fit(X)
        out.append({'k': k, 'Inertia': km.inertia_, 'Silhouette': silhouette_score(X, km.labels_)})
    return pd.DataFrame(out)

def name_clusters(prof):
    """Auto-name 4 clusters from their average behaviour (same names as the notebook)."""
    names, left = {}, list(prof.index)
    top = prof.loc[left].Monetary.idxmax(); names[top] = 'Top customers'; left.remove(top)
    dorm = prof.loc[left].Recency.idxmax(); names[dorm] = 'Dormant'; left.remove(dorm)
    recent = prof.loc[left].Recency.idxmin(); names[recent] = 'Recent low-spend'; left.remove(recent)
    names[left[0]] = 'Regular mid-value'
    return names

def kmeans(r, k=4):
    r = r.copy(); X = _features(r)
    km = KMeans(k, n_init=10, random_state=42).fit(X)
    r['Cluster'] = km.labels_
    prof = r.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    names = name_clusters(prof) if k == 4 else {c: f'Cluster {i + 1}' for i, c in enumerate(prof.Monetary.sort_values(ascending=False).index)}
    r['Cluster_Name'] = r.Cluster.map(names)
    prof['Customers'] = r.groupby('Cluster').size()
    prof.index = [names[i] for i in prof.index]
    return r, prof.round(0)[['Customers', 'Recency', 'Frequency', 'Monetary']], silhouette_score(X, km.labels_)

def run_all(raw, mapping, cancel_prefix='C', junk=None, remove_bulk=True, bulk_threshold=5000):
    df = standardize(raw, mapping)
    flagged = find_bulk_cancelled(df, bulk_threshold, cancel_prefix)
    remove = list(flagged.Order) + list(flagged.Cancellation) if (remove_bulk and len(flagged)) else []
    d, sales, returns, steps = clean(df, cancel_prefix, junk, remove)
    res = {'quality': quality_report(df), 'flagged': flagged, 'steps': steps, 'sales': sales, 'returns': returns,
           'kpis': kpis(sales, returns), 'monthly': monthly(sales, returns)}
    if sales.CustomerID.notna().sum() >= 40:
        r = rfm(sales); res['rfm'] = r
        if len(r) >= 20: res['clusters'], res['profile'], res['silhouette'] = kmeans(r)
    return res
