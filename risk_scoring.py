
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. INVOICE-LEVEL RISK SCORING
# --------------------------------------------------

def assign_invoice_risk(df):

    df = df.copy()

    df['risk_score'] = np.where(
        df['payment_status'] == 'Overdue',
        100,
        25
    )

    df['risk_category'] = np.where(
        df['risk_score'] >= 70,
        'HIGH',
        'LOW'
    )

    return df


# --------------------------------------------------
# 2. CUSTOMER-LEVEL RISK SUMMARY
# --------------------------------------------------

def build_customer_risk_table(unpaid_df, paid_df):

    unpaid = unpaid_df.copy()
    paid = paid_df.copy()

    # Automatically assign invoice risk scores
    unpaid = assign_invoice_risk(unpaid)

    # Group invoices by customer and currency
    customer_risk = unpaid.groupby(
        ['customer_id', 'customer_name', 'currency']
    ).agg(
        unpaid_invoices=('invoice_id', 'count'),
        outstanding=('total_amount', 'sum'),
        risk_score=('risk_score', 'mean')
    ).reset_index()

    # Calculate average payment duration
    paid['days_to_pay'] = (
        pd.to_datetime(paid['payment_date']) -
        pd.to_datetime(paid['invoice_date'])
    ).dt.days

    avg_delay = paid.groupby(
        'customer_id'
    )['days_to_pay'].mean()

    customer_risk['average_days_to_pay'] = (
        customer_risk['customer_id'].map(avg_delay)
    )

    # Calculate historical late-payment percentage
    paid['paid_late'] = (
        pd.to_datetime(paid['payment_date']) >
        pd.to_datetime(paid['due_date'])
    )

    late_pct = (
        paid.groupby('customer_id')['paid_late'].mean() * 100
    )

    customer_risk['late_payment_percentage'] = (
        customer_risk['customer_id'].map(late_pct)
    )

    # Assign customer risk categories
    customer_risk['risk_category'] = np.where(
        customer_risk['risk_score'] >= 70,
        'HIGH',
        np.where(
            customer_risk['risk_score'] >= 40,
            'MEDIUM',
            'LOW'
        )
    )

    return customer_risk


# --------------------------------------------------
# 3. SAVE CUSTOMER RISK TABLE
# --------------------------------------------------

def save_customer_risk_table(customer_risk, filename):

    customer_risk.to_csv(filename, index=False)

    return f"Customer risk table saved: {filename}"
