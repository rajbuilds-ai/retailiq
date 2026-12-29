import os, io
import pandas as pd, matplotlib.pyplot as plt, streamlit as st
import pipeline as p
from streamlit.runtime import exists as _running
if not _running():
    print("Start this app with:  python -m streamlit run app.py")
    raise SystemExit

st.set_page_config(page_title='RetailIQ', page_icon='📊', layout='wide')
st.title('RetailIQ: Retail Business Intelligence & Customer Analytics')
st.caption('Upload a retail transactions file. The app cleans it, calculates KPIs, segments customers with RFM and K-Means, and analyses returns.')
DEMO = os.path.join('data', 'raw', 'Online Retail.xlsx')

@st.cache_data(show_spinner='Reading file...')
def read(data, name): return p.load_file(io.BytesIO(data), name)

@st.cache_data(show_spinner='Running analysis...')
def analyse(raw, mapping, prefix, junk, remove_bulk, thr): return p.run_all(raw, mapping, prefix, junk, remove_bulk, thr)

with st.sidebar:
    st.header('1. Data')
    up = st.file_uploader('Sales file (CSV or Excel)', type=['csv', 'xlsx', 'xls'])
    demo = st.checkbox('Use demo dataset (UCI Online Retail)', value=False, key='demo', disabled=not os.path.exists(DEMO))
    with st.expander('Advanced cleaning settings (optional)'):
        st.caption('Defaults suit retail files like the demo. Change only if your file records things differently.')
        prefix = st.text_input('Cancelled invoices start with', 'C', help='In many retail files, a cancelled or returned invoice number starts with this letter.')
        chosen = st.multiselect('Remove these non-product entries', list(p.JUNK_LABELS), default=list(p.JUNK_LABELS), format_func=lambda c: f'{c}: {p.JUNK_LABELS[c]}',
                                help='These rows are charges or adjustments, not products. Left in, they would appear as top-selling products.')
        extra = st.text_input('Other codes to remove (comma separated)', '')
        junk = chosen + [j.strip() for j in extra.split(',') if j.strip()]
        remove_bulk = st.checkbox('Remove huge orders that were cancelled in full', True, help='Such orders inflate revenue and best-seller lists.')
        thr = st.number_input('"Huge" means at least this many units', 100, 1000000, 5000, 500)

raw = None
if up is not None: raw = read(up.getvalue(), up.name)
elif demo: raw = read(open(DEMO, 'rb').read(), DEMO)
if raw is None:
    st.info('Upload a file in the sidebar to begin. It needs columns for invoice number, date, quantity, unit price and customer ID.')
    st.stop()

st.subheader('Step 1: match your columns')
guess = p.guess_mapping(list(raw.columns)); cols = list(raw.columns); mp = {}
c = st.columns(4)
for i, f in enumerate(p.REQUIRED + p.OPTIONAL):
    opts = cols if f in p.REQUIRED else [None] + cols
    g = guess.get(f); idx = opts.index(g) if g in opts else 0
    mp[f] = c[i % 4].selectbox(f + (' *' if f in p.REQUIRED else ''), opts, index=idx, key='map_' + f)
missing = [f for f in p.REQUIRED if not mp[f]]
if missing or len({v for v in mp.values() if v}) < len([v for v in mp.values() if v]):
    st.error('Please map every required column (*) to a different column of your file.'); st.stop()
st.dataframe(raw.head(5).astype(str))
if not st.button('Analyse', type='primary'): st.stop()

try: R = analyse(raw, mp, prefix, tuple(junk), remove_bulk, thr)
except Exception as e:
    st.error(f'Could not analyse this file. Check the column mapping and formats. Details: {e}'); st.stop()

K, sales, returns = R['kpis'], R['sales'], R['returns']
tabs = st.tabs(['Overview', 'Data quality', 'Customers (RFM)', 'K-Means clusters', 'Returns', 'Downloads'])

with tabs[0]:
    a = st.columns(6)
    a[0].metric('Revenue', f"£{K['Total revenue']:,.0f}"); a[1].metric('Orders', f"{K['Orders']:,}")
    a[2].metric('Avg order value', f"£{K['Avg order value']:,.0f}"); a[3].metric('Customers', f"{K['Customers']:,}")
    a[4].metric('Returns value', f"£{K['Returns value']:,.0f}"); a[5].metric('Return rate', f"{K['Return rate %']:.2f}%")
    l, r_ = st.columns(2)
    l.markdown('**Monthly revenue (£)**'); l.line_chart(R['monthly']['Sales'])
    r_.markdown('**Top 10 products by revenue (£)**'); r_.bar_chart(sales.groupby('Description').Revenue.sum().nlargest(10).sort_values())
    l, r_ = st.columns(2)
    share = sales.groupby('Country').Revenue.sum().nlargest(5)
    l.markdown('**Top 5 countries by revenue (£)**'); l.bar_chart(share)
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    r_.markdown('**Revenue by weekday (£)**'); r_.bar_chart(sales.groupby('Weekday').Revenue.sum().reindex(days).fillna(0))
    st.markdown('**Revenue by hour (£)**'); st.bar_chart(sales.groupby('Hour').Revenue.sum())

with tabs[1]:
    st.markdown('**Checks on the raw file**'); st.json(R['quality'])
    st.markdown('**Cleaning steps**'); st.dataframe(R['steps'])
    if len(R['flagged']):
        st.warning('These huge orders were cancelled in full by the same customer. They would inflate revenue, so they are ' + ('removed.' if remove_bulk else 'kept (you turned removal off).'))
        st.dataframe(R['flagged'])
    else: st.success('No huge fully-cancelled orders found.')
    st.caption('Cancelled orders are not deleted. They are kept in a separate returns table for the Returns tab.')

with tabs[2]:
    if 'rfm' not in R: st.warning('Not enough customers with an ID for RFM.')
    else:
        f = R['rfm']; order = [s for s in p.SEGMENTS if s in set(f.Segment)]
        t = f.groupby('Segment').agg(Customers=('CustomerID', 'count'), Revenue=('Monetary', 'sum'), Avg_days_since_order=('Recency', 'mean'), Avg_orders=('Frequency', 'mean')).reindex(order).round(1)
        t['Revenue %'] = (t.Revenue / t.Revenue.sum() * 100).round(1)
        l, r_ = st.columns(2); l.markdown('**Customers per segment**'); l.bar_chart(t.Customers); r_.markdown('**Revenue per segment (£)**'); r_.bar_chart(t.Revenue)
        st.dataframe(t)
        st.caption(f"RFM covers customers with an ID: {len(f):,} customers, £{f.Monetary.sum():,.0f} of revenue. Orders without a customer ID cannot be scored.")
        act = {'Champions': 'Reward and protect', 'Loyal': 'Upsell, ask for reviews', 'Potential': 'Follow-up offers', 'Need Attention': 'Reminders, limited offers', 'At Risk': 'Win-back offer', 'Lost': 'Cheap email only'}
        st.markdown('**Suggested actions**'); st.table(pd.DataFrame({'Segment': order, 'Action': [act[s] for s in order]}))

with tabs[3]:
    if 'clusters' not in R: st.warning('Not enough customers for clustering.')
    else:
        st.markdown('**Cluster profile (k = 4, log-transform + StandardScaler)**'); st.dataframe(R['profile'])
        st.caption(f"Silhouette score: {R['silhouette']:.3f} (moderate overlap is normal for RFM data).")
        cl = R['clusters']; st.bar_chart(cl.Cluster_Name.value_counts())
        st.markdown('**K-Means vs RFM segments**'); st.dataframe(pd.crosstab(cl.Cluster_Name, cl.Segment))
        if st.checkbox('Show elbow and silhouette plot (takes a few seconds)'):
            e = p.elbow(cl); fig, ax = plt.subplots(1, 2, figsize=(9, 3))
            ax[0].plot(e.k, e.Inertia, marker='o'); ax[0].set_title('Elbow (inertia)'); ax[1].plot(e.k, e.Silhouette, marker='o', color='green'); ax[1].set_title('Silhouette'); st.pyplot(fig)

with tabs[4]:
    a = st.columns(2); a[0].metric('Returns value', f"£{K['Returns value']:,.0f}"); a[1].metric('Return rate', f"{K['Return rate %']:.2f}%")
    st.markdown('**Return rate by month (%)**'); st.bar_chart(R['monthly']['Return %'])
    l, r_ = st.columns(2)
    l.markdown('**Top 10 returned products (£)**'); l.bar_chart(returns.groupby('Description').Loss.sum().nlargest(10).sort_values())
    r_.markdown('**Top 5 countries by returns (£)**'); r_.bar_chart(returns.groupby('Country').Loss.sum().nlargest(5))

with tabs[5]:
    csv = lambda d: d.to_csv(index=False).encode('utf-8')
    if 'clusters' in R:
        seg = st.selectbox('Download customers in segment', [s for s in p.SEGMENTS if s in set(R['clusters'].Segment)], index=4 if 'At Risk' in set(R['clusters'].Segment) else 0)
        st.download_button(f'Download {seg} customer list', csv(R['clusters'][R['clusters'].Segment == seg].sort_values('Monetary', ascending=False)), f'{seg.lower().replace(" ", "_")}_customers.csv')
        st.download_button('Download all customers (RFM + cluster)', csv(R['clusters']), 'rfm_clusters.csv')
    st.download_button('Download cleaned sales table', csv(sales), 'sales.csv'); st.download_button('Download returns table', csv(returns), 'returns.csv')
