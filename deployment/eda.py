import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt
from PIL import Image
from scipy import stats
import os

def run ():
    
    # Title
    st.title('Banking Loan Approval Prediction')

    # Sub Header
    st.subheader('Exploratory Data Analysis of the Bank Loan Granting dataset')
    st.write('Created by: Bagus Dwira Palguna') 
    st.write('On this page, we will discuss the results of the Exploratory Data Analysis.')

    # Get the directory path of the script
    base_dir = os.path.dirname(os.path.abspath(__file__))

    #  Add Image
    image_path = os.path.join(base_dir, 'cover.jpg')
    
    # Load the image using the corrected path
    image = Image.open(image_path)
    st.image(image)

    # Add Text
    st.write('### Bank Loan Data')
    st.markdown('''Here we can take a look at what the bank’s data looks like.''')
    
    # Display DataFrame
    csv_path = os.path.join(base_dir, 'Bank_Loan_Granting.csv')
    df = pd.read_csv(csv_path)
    st.dataframe(df)
    
    # ==========================================================
    # Bar and Pie Plot
    st.write('### What does the distribution of Personal Loan approvals look like?')
    col1, col2 = st.columns(2)  # split into 2 columns
    
    # Left column: Bar Chart
    with col1:
        fig_bar = plt.figure(figsize=(6, 5))
        ax = sns.countplot(data=df, x='Personal Loan', palette='pastel', hue='Personal Loan')
        plt.xlabel('Personal Loan', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Bar Chart', fontsize=16)
        
        for container in ax.containers:
            ax.bar_label(container, fmt='%d', label_type='edge', fontsize=13)
        
        st.pyplot(fig_bar)

    # Right column: Pie Chart
    with col2:
        counts = df['Personal Loan'].value_counts()
        labels = counts.index.map({0: "Not Granted", 1: "Granted"})
        fig_pie, ax = plt.subplots(figsize=(6, 5))
        ax.pie(
            counts,
            labels=labels,
            autopct='%1.1f%%',
            startangle=180,
            colors=['#FFB6B9', '#8FC1A9'],
            textprops={'fontsize': 14}
        )
        ax.set_title("Pie Chart", fontsize=16)
        st.pyplot(fig_pie)
    
    st.markdown('''
    **Result:**
    **Insight**
    - Personal Loan not granted = 4519 (90.4%).
    - Granted by the Bank = 480 (9.60%).
    - Large proportion of rejections.
    - The bank is very selective in granting personal loans. 
    - Credit approval ratio = 1 out of 10 customers.
    - The low approval rate may indicate that the bank focuses on maintaining credit risk.
    - There is potential for the marketing unit to target customers with profiles similar to loan recipients to increase approval percentage without adding significant risk.       
    ''')
    
    # ==========================================================
    # Plot 2 
    st.write('### How about the acquisition of other products at the Bank?')

    features = ['Securities Account', 'CD Account', 'Online', 'CreditCard']

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()

    for i, col in enumerate(features):
        ax = axes[i]
        chart = sns.countplot(data=df, x=col, palette='Paired', hue='Personal Loan', ax=ax)

        ax.set_title(f"{col}", fontsize=14, fontweight='bold')  # Title
        ax.set_xlabel(f"{col} (0 = No, 1 = Yes)", fontsize=15)  # x label
        ax.set_ylabel("Count", fontsize=15)  # y label
        ax.tick_params(axis='x', rotation=8) # x tick font 
        print()

        # Add value labels above each bar
        for container in chart.containers:
            chart.bar_label(container, fmt='%d', label_type='edge', fontsize=14)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    **Result:**
    **Insight**
    - The most widely acquired facilities by customers are online services and credit cards. 
    - It can be concluded that customers mostly need flexibility in financial management. 
    - Credit cards and online facilities generally provide flexibility and quick access to liquidity, which is not found in Securities Accounts and CD Accounts.
    """)

    # ==========================================================
    # Plot 3
    df['CCAvg']=df['CCAvg'].str.replace('/','.').astype(np.float64)

    st.write('### How is the correlation between CC Monthly Avg. Spending, Mortgage, CD Account and Income?')
    # Create figure for 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(17, 8))  # 1 row × 3 cols

    for i, col in enumerate(['CCAvg', 'Mortgage', 'CD Account']):
        sns.scatterplot(
            data=df,
            x='Income',
            y=col,
            hue='Personal Loan',
            palette='Set2',
            ax=axes[i]
        )
        axes[i].set_title(f"{col} vs Income")

        axes[i].set_title(f"{col} vs Income", fontsize=20, fontweight='bold')  # title
        axes[i].set_xlabel('Income', fontsize=18)       # x label
        axes[i].set_ylabel(col, fontsize=18)            # y label
        axes[i].tick_params(axis='x', labelsize=18)     # x tick font
        axes[i].tick_params(axis='y', labelsize=18)     # y tick font

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    **Result:**
    - An increase in Income is followed by an increase in monthly credit card usage (CCAvg). 
    - It is observed that Personal Loan = 1 tends to be concentrated in the High Income area.
    - An increase in Income is also followed by an increase in the value of the pledged mortgage. This is logical, as higher income usually comes with access to higher-value assets that can be used as collateral.
    - Customers who have a Certificate of Deposit have a higher proportion of personal loan ownership.
    - Those who obtained a Personal Loan are typically: regular credit card users, have higher income (> USD 100,000), higher mortgage value, and a CD Account which can be an additional advantage.
    """)

    # ==========================================================
    # Plot 4
    st.write('### How many personal loans are distributed based on education level and family size?')

    fig, axes = plt.subplots(ncols=2, figsize=(12, 5))

    # List of columns to plot
    cols = ['Education', 'Family']
    titles = ['Personal Loan by Education', 'Personal Loan by Family']

    for i, col in enumerate(cols):
        ax = axes[i]
        sns.countplot(data=df, x=col, hue='Personal Loan', palette='pastel', ax=ax)
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title(titles[i], fontsize=15, fontweight='bold')

        # Add labels above bars
        for container in ax.containers:
            ax.bar_label(container, fmt='%d', label_type='edge', fontsize=10)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    **Result:**
    - Customers with higher education are more likely to obtain a Personal Loan.
    - A larger family size also increases the likelihood of getting a Personal Loan. 
    - The probability exists but is relatively small.
    """)

if __name__ == '__main__':
    run()