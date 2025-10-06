# import pandas as pd
# from transformers import pipeline
# import streamlit as st
# from datetime import datetime

# st.set_page_config(page_title="NHAI Highway Summarizer", layout="wide")
# st.title("🚦 NHAI Highway/Transportation Report Summarizer")
# st.markdown("Upload your highway reports CSV and generate concise, actionable summaries.")

# # Upload CSV
# uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# if uploaded_file:
#     df = pd.read_csv(uploaded_file)
#     df['Date'] = pd.to_datetime(df['Date'])
    
#     # Sidebar filters
#     st.sidebar.header("Filters")
#     highways = st.sidebar.multiselect("Select Highway(s)", options=df['Highway'].unique(), default=df['Highway'].unique())
#     regions = st.sidebar.multiselect("Select Region(s)", options=df['Region'].unique(), default=df['Region'].unique())
#     types = st.sidebar.multiselect("Select Report Type(s)", options=df['Type'].unique(), default=df['Type'].unique())
#     start_date = st.sidebar.date_input("Start Date", min(df['Date']))
#     end_date = st.sidebar.date_input("End Date", max(df['Date']))

#     # Apply filters
#     filtered_df = df[
#         (df['Highway'].isin(highways)) &
#         (df['Region'].isin(regions)) &
#         (df['Type'].isin(types)) &
#         (df['Date'] >= pd.to_datetime(start_date)) &
#         (df['Date'] <= pd.to_datetime(end_date))
#     ]

#     st.subheader("Filtered Reports")
#     st.dataframe(filtered_df)

#     # Summarization
#     st.subheader("Generating Summaries...")
#     summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
#     summaries = []

#     for desc in filtered_df['Description']:
#         summary = summarizer(desc, max_length=50, min_length=20, do_sample=False)
#         summaries.append(summary[0]['summary_text'])

#     filtered_df['Summary'] = summaries
#     st.subheader("Summarized Reports")
#     st.dataframe(filtered_df[['Date','Highway','Region','Type','Summary']])

#     # Download summarized CSV
#     csv = filtered_df.to_csv(index=False).encode('utf-8')
#     st.download_button(
#         label="Download Summarized CSV",
#         data=csv,
#         file_name=f'summarized_highway_data_{datetime.today().strftime("%Y%m%d")}.csv',
#         mime='text/csv'
#     )
# else:
#     st.info("Please upload a CSV file with your highway/transportation reports.")



import pandas as pd
from transformers import pipeline
import streamlit as st
from datetime import datetime
import torch

st.set_page_config(page_title="NHAI Highway Summarizer", layout="wide")
st.title("🚦 NHAI Highway/Transportation Report Summarizer")
st.markdown("Upload your highway reports CSV and generate concise, actionable summaries.")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    # Ensure Date column exists and is datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    else:
        st.error("CSV must contain a 'Date' column.")
        st.stop()
    
    # Ensure Description column exists
    if 'Description' not in df.columns:
        st.error("CSV must contain a 'Description' column.")
        st.stop()

    # Sidebar filters
    st.sidebar.header("Filters")
    highways = st.sidebar.multiselect("Select Highway(s)", options=df['Highway'].unique(), default=df['Highway'].unique())
    regions = st.sidebar.multiselect("Select Region(s)", options=df['Region'].unique(), default=df['Region'].unique())
    types = st.sidebar.multiselect("Select Report Type(s)", options=df['Type'].unique(), default=df['Type'].unique())
    start_date = st.sidebar.date_input("Start Date", min(df['Date']))
    end_date = st.sidebar.date_input("End Date", max(df['Date']))

    # Apply filters
    filtered_df = df[
        (df['Highway'].isin(highways)) &
        (df['Region'].isin(regions)) &
        (df['Type'].isin(types)) &
        (df['Date'] >= pd.to_datetime(start_date)) &
        (df['Date'] <= pd.to_datetime(end_date))
    ]

    st.subheader("Filtered Reports")
    st.dataframe(filtered_df)

    # GPU option
    use_gpu = st.sidebar.checkbox("Use GPU (if available)", value=torch.cuda.is_available())
    device = 0 if use_gpu else -1

    # Summarization
    st.subheader("Generating Summaries...")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=device)
    summaries = []

    # Progress bar
    progress_bar = st.progress(0)
    for i, desc in enumerate(filtered_df['Description']):
        summary = summarizer(desc, max_length=50, min_length=20, do_sample=False)
        summaries.append(summary[0]['summary_text'])
        progress_bar.progress((i+1)/len(filtered_df))

    filtered_df['Summary'] = summaries

    # Display summaries in a readable card style
    st.subheader("Summarized Reports")
    for idx, row in filtered_df.iterrows():
        st.markdown(f"**Date:** {row['Date'].date()}  ")
        st.markdown(f"**Highway:** {row['Highway']}  | **Region:** {row['Region']}  | **Type:** {row['Type']}  ")
        st.markdown(f"**Summary:** {row['Summary']}  ")
        st.markdown("---")

    # Download summarized CSV
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Summarized CSV",
        data=csv,
        file_name=f'summarized_highway_data_{datetime.today().strftime("%Y%m%d")}.csv',
        mime='text/csv'
    )
else:
    st.info("Please upload a CSV file with your highway/transportation reports.")
