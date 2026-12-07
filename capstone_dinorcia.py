from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1 Load 
data_file = Path(__file__).resolve().parent / "data" / "capstone_finance.csv"
df = pd.read_csv(data_file)

print("Rows and columns:", df.shape)
print(df.head())
df.info()
print("\nMissing values by column:")
print(df.isna().sum())
print("\nNumeric summary:")
print(df.describe())
print("\nExact duplicate rows:", df.duplicated().sum())

# 2 Clean
# We use consistent column names to make it easier to reference. 
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# We remove exact copies so we don't count the same loan twice.
df = df.drop_duplicates().copy()
print("\nRows after removing duplicates:", len(df))

# Next we convert dollar amount to numbers to calculate the totals. 
# Negative profits show us loans that we lost money on. 
for column in ["loan_amount", "profit"]:
    amounts = df[column].astype("string")
    amounts = amounts.str.replace("$", "", regex=False)
    amounts = amounts.str.replace(",", "", regex=False).str.strip()
    df[column] = pd.to_numeric(amounts, errors="coerce")

# While doing this we standardize spaces and capitalization so we can find our remaing typos easier. 
df["industry"] = df["industry"].str.strip().str.title()
print("\nIndustry values:")
print(df["industry"].value_counts(dropna=False))

print("\nMissing values by column:")
print(df.isna().sum())

# Label the missing loans so that we can still count those loans in the portfolio totals. 
df["region"] = df["region"].fillna("Unknown")

# We treat the 9999 as a placeholder as it gives us an employee count and keeps the loans record. 
df["employees"] =df["employees"].mask(df["employees"] == 9999)

# Keeping the missing credit scores blank allows us to avoid giving the borrowers a score that they don't have. 
# We use only the loans with known scores for any credit score comparison. 

# Parse both data formats so only valid applicants and kept.
application_dates = df["application_date"].astype("string").str.strip()
iso_dates = pd.to_datetime(application_dates, format="%Y-%m-%d", errors="coerce")
us_dates = pd.to_datetime(application_dates, format="%m/%d/%y", errors="coerce")

# Keep the invalid or blank data missinf for this analysis. 
df["application_date"] = iso_dates.fillna(us_dates)
print(f"\nMissing or invalid application dates: {df['application_date'].isna().sum()}")

# Correct industry typos so that they will all count under the right industry. 
df["industry"] =df["industry"].replace({
    "Resturants": "Restaurants", 
    "Constrction": "Construction",
})

print(f"\nFinal cleaning check:")
print(f"Loan rows: {len(df)}")
print(f"Distinct industries: {df['industry'].nunique()}")
print(df["industry"].value_counts().to_string())

#3. Derived Columns
# Group the applications by the calendar month when doing time based comparisons. 
df["application_month"] = df["application_date"].dt.to_period("M")

# Flag the defaulted loans so we can then calculate the observed default rates. 
df["is_default"] = df["loan_status"].str.strip().str.lower().eq("default")

print()
print("Derived columns preview:")
print(df[["application_month", "loan_status", "is_default"]].head().to_string(index=False))

#4. Descriptive Summary 
print()
print("Cleaned portfolio summary")
print(f"Total loans: {len(df):,}")
print(f"Total amount lent: ${df['loan_amount'].sum():,.2f}")
print(f"Total profit to date: ${df['profit'].sum():,.2f}")
print(f"Share of loans currently marked Default: {df['is_default'].mean():.1%}")

print()
print("Loan counts by status:")
print(df["loan_status"].value_counts().to_string())

print()
print("Numeric summary:")
print(df[["loan_amount", "interest_rate", "credit_score", "profit"]].describe().round(2))

# 5. Business Question 1
#  Which industries made the bank money, and which lost money ?
profit_by_industry= df.groupby("industry")["profit"].sum().sort_values()

print()
print("Question 1: Net profit to date by industry")
print(profit_by_industry.to_string(float_format=lambda amount: f"${amount:,.2f}"))

charts_folder = data_file.parent.parent / "charts"
charts_folder.mkdir(exist_ok=True)

profit_in_millions = profit_by_industry / 1_000_000
bar_colors = ["#B44545" if profit < 0 else "#236B8E" for profit in profit_by_industry]

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(profit_in_millions.index, profit_in_millions, color=bar_colors)
ax.axvline(0, color="#333333", linewidth=1)
ax.set_title("Net profit to date by industry")
ax.set_xlabel("Net profit to date (millions of dollars)")
ax.set_ylabel("Industry")
fig.tight_layout()
fig.savefig(charts_folder / "01_profit_by_industry.png", dpi=200)
plt.close(fig)

# The restaurant loans lost $4.61 million wiping the $3.47 million in the combined net profit
# from the other seven indstries. 
# This left the portfolio with a $1.14 millon net loss to date. 

# 6. Business Question 2
# How does the share of loans marked Default, vary from the credit score? 
loans_with_scores = df.dropna(subset=["credit_score"]).copy()
loans_with_scores["score_band"] =pd.cut(
    loans_with_scores["credit_score"],
    bins=[0, 620, 680, 740, 851],
    labels=["Below 620", "620-679", "680-739", "740 and above"],
    right=False,
)

default_by_score = loans_with_scores.groupby("score_band", observed=True).agg(
    loans=("is_default", "size"), 
    defaults=("is_default", "sum")
)
default_by_score["default_pct"]= (
    100 * default_by_score["defaults"] / default_by_score["loans"]
)
print()
print("Question 2: Loans marked Default by credit score band")
print(default_by_score.round(2).to_string())

fig, ax =plt.subplots(figsize=(8,5))
bars = ax.bar(default_by_score.index, default_by_score["default_pct"], color="#236B8E")
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.margins(y=0.15)
ax.set_title("Share of Loans Marked Default by Credit Score")
ax.set_xlabel("Borrower credit-score group")
ax.set_ylabel("Loans marked Default (%)")
fig.tight_layout()
fig.savefig(charts_folder / "02_default_by_credit_score.png", dpi=200)
plt.close(fig)

# When we loan to credit scores below 620 they are marked Default almost 8 times as much as 
# loans to borrower with scores of 740 or above. In percentages (26.6% vs. 3.4%)

# 7. Business question 3 
# Is there a seasonal pattern in sales ? Which months and by how much above the annual average?
# For the loan portfolio, measure the total amount of loan dollars by the application month. 

# Exclude the loans with missing application dates from the monthly comparison. 
monthly_loans =(
    df.dropna(subset=["application_month"])
    .groupby("application_month")["loan_amount"]
    .sum()
    .sort_index()
)
monthly_average = monthly_loans.groupby(monthly_loans.index.year).transform("mean")

monthly_summary = pd.DataFrame({
    "total_loan_dollars": monthly_loans,
    "monthly_average_for_year": monthly_average,
    "dollars_above_average": monthly_loans - monthly_average,
})
print()
print("Question 3: Three months with the highest total loan dollars")
print(monthly_summary.nlargest(3, "total_loan_dollars").round(2).to_string())

fig, ax = plt.subplots(figsize=(10, 5))
month_labels = monthly_loans.index.astype(str)

ax.plot(
    month_labels, monthly_loans / 1_000_000,
    marker="o", color="#236B8E", label="Monthly loan dollars"
)

ax.plot(
    month_labels, monthly_average / 1_000_000,
    linestyle="--", color="#6B7280", label="Monthly average for that year",
)
ax.set_title("Total Loan Dollars by Application Month")
ax.set_xlabel("Application month")
ax.set_ylabel("Total loan amount (millions of dollars)")
ax.tick_params(axis="x", labelrotation=45)
ax.legend()
fig.tight_layout()
fig.savefig(charts_folder / "03_monthly_loan_volume.png", dpi=200)
plt.close(fig)

# March 2025 led with a $59.09 millionin loan volume, this is 17.99 million above the 2025 monthly average,
# the april comes in second, and september in third. 

# 8. Save Clean Data
clean_data_file = data_file.with_name("clean_data.csv")
df.to_csv(clean_data_file, index=False)
print(f"Saved {len(df):,} cleaned loans to {clean_data_file.name}")
