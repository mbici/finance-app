from datetime import datetime
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Set application layout
st.set_page_config(page_title="Personal Finance & Payroll Simulator", layout="wide")

# =====================================================================
# PERSISTENCE ENGINE (Saves user edits to user_settings.json)
# =====================================================================
STATE_FILE = Path("user_settings.json")


def get_default_state():
    return {
        "saved_at": None,
        "payroll": {
            "basic_salary": 235000.0,
            "transport_allowance": 25000.0,
            "bonus_amount": 0.0,
            "meals_deduction": 3183.75,
            "pension_arrears": 0.0,
            "personal_relief": 2400.0,
            "shif_rate": 2.75,
            "housing_levy_rate": 1.50,
            "nssf_tier1": 540.0,
            "nssf_tier2": 5940.0,
            "pension_pct": 10.0,
            "brackets": [
                {"Band": "Band 1", "Lower Limit": 0.0, "Upper Limit": 24000.0, "Rate (%)": 10.0},
                {"Band": "Band 2", "Lower Limit": 24000.0, "Upper Limit": 32333.0, "Rate (%)": 25.0},
                {"Band": "Band 3", "Lower Limit": 32333.0, "Upper Limit": 500000.0, "Rate (%)": 30.0},
                {"Band": "Band 4", "Lower Limit": 500000.0, "Upper Limit": 800000.0, "Rate (%)": 32.5},
                {"Band": "Band 5", "Lower Limit": 800000.0, "Upper Limit": None, "Rate (%)": 35.0},
            ],
        },
        "pension": {
            "current_age_2026": 26,
            "retire_age": 60,
            "annual_interest": 11.0,
            "recovery_months": 4,
            "recovery_amount": 11875.0,
            "employer_matches_arrears": False,
            "starting_basic": 235000.0,
            "pension_target_pct": 10.0,
            "nssf_tier2": 5940.0,
            "employer_match_rate": 100.0,
            "base_annual_growth": 5.0,
            "milestones": [
                {"Trigger Age": 30, "Adjustment Type": "Percentage", "Value": 15.0},
                {"Trigger Age": 35, "Adjustment Type": "Fixed Amount (KES)", "Value": 80000.0},
            ],
        },
        "mmf": {
            "initial_balance": 644000.0,
            "annual_rate": 8.0,
            "tax_rate": 15.0,
            "proj_years": 5,
            "base_contribution": 15000.0,
            "adjustments": [
                {"Effective Year": 2027, "Effective Month": 1, "New Contribution (KES)": 15000.0},
            ],
        },
        "stocks": {
            "monthly_investment": 30000.0,
            "proj_years_stocks": 5,
            "reinvest_divs": True,
            "portfolio": [
                {"Ticker": "SCOM", "Shares": 1815.0, "Current Price (KES)": 37.00, "Target Allocation (%)": 40.0, "Est. Annual Appr. (%)": 5.0, "Est. Div Yield (%)": 6.0},
                {"Ticker": "KEGN", "Shares": 2430.0, "Current Price (KES)": 11.00, "Target Allocation (%)": 20.0, "Est. Annual Appr. (%)": 3.0, "Est. Div Yield (%)": 8.0},
                {"Ticker": "EQTY", "Shares": 485.0, "Current Price (KES)": 103.00, "Target Allocation (%)": 20.0, "Est. Annual Appr. (%)": 8.0, "Est. Div Yield (%)": 5.0},
                {"Ticker": "KCB",  "Shares": 593.0, "Current Price (KES)": 96.50, "Target Allocation (%)": 20.0, "Est. Annual Appr. (%)": 7.0, "Est. Div Yield (%)": 6.5},
            ],
        },
    }


def _df_to_json_records(df):
    """Converts a DataFrame into JSON-safe records (turning inf/NaN into None)."""
    clean_df = df.copy().replace([np.inf, -np.inf], np.nan)
    return clean_df.where(pd.notnull(clean_df), None).to_dict(orient="records")


def load_app_state():
    defaults = get_default_state()
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for section in ["payroll", "pension", "mmf", "stocks"]:
                if section in saved and isinstance(saved[section], dict):
                    defaults[section].update(saved[section])
            defaults["saved_at"] = saved.get("saved_at")
        except Exception:
            pass
    return defaults


def save_app_state(state):
    state["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        return True
    except Exception as exc:
        st.sidebar.error(f"Could not save settings: {exc}")
        return False


if "app_state" not in st.session_state:
    st.session_state["app_state"] = load_app_state()

app_state = st.session_state["app_state"]


# =====================================================================
# LIVE NSE PRICE FETCHER (RapidAPI Only, Cached for 15 minutes)
# =====================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_nse_prices(tickers, rapidapi_key="", rapidapi_host=""):
    """
    Fetches live NSE prices exclusively via RapidAPI for the given list of tickers.
    Tries /stocks first (standard endpoint for Nairobi-Stock-Exchange-(NSE) on RapidAPI).
    Returns: (prices_dict, source_label, timestamp_str, error_msg)
    """
    target_tickers = {str(t).strip().upper() for t in tickers if str(t).strip()}
    prices = {}
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not rapidapi_key or not rapidapi_host:
        return (
            prices,
            "Manual / Cached Defaults",
            timestamp,
            "RapidAPI key or host not set. Add them in the sidebar or .streamlit/secrets.toml.",
        )

    clean_host = rapidapi_host.strip().replace("https://", "").replace("http://", "").strip("/")
    api_headers = {
        "x-rapidapi-key": rapidapi_key.strip(),
        "x-rapidapi-host": clean_host,
    }

    last_error = None
    for path in ["/stocks", "/"]:
        url = f"https://{clean_host}{path}"
        try:
            resp = requests.get(url, headers=api_headers, timeout=15)
            if resp.status_code == 404:
                last_error = f"404 Not Found for {url}"
                continue
            resp.raise_for_status()
            payload = resp.json()

            rows = (
                payload
                if isinstance(payload, list)
                else payload.get("data", payload.get("stocks", []))
            )
            for item in rows:
                if not isinstance(item, dict):
                    continue
                symbol = str(
                    item.get("ticker")
                    or item.get("symbol")
                    or item.get("code")
                    or ""
                ).strip().upper()
                raw_price = (
                    item.get("price")
                    or item.get("last_price")
                    or item.get("close")
                    or item.get("value")
                )
                if symbol in target_tickers and raw_price is not None:
                    prices[symbol] = float(str(raw_price).replace(",", "").strip())

            if prices:
                return prices, f"RapidAPI ({clean_host}{path})", timestamp, None

            return (
                prices,
                f"RapidAPI ({clean_host}{path})",
                timestamp,
                f"Connected to {path}, but no matching ticker prices were found in the response.",
            )
        except Exception as exc:
            last_error = f"RapidAPI request failed ({url}): {exc}"

    return prices, f"RapidAPI ({clean_host})", timestamp, last_error


# =====================================================================
# SIDEBAR GLOBAL NAVIGATION & SAVE CONTROLS
# =====================================================================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Module:", [
    "Payroll & Bonus Calculator",
    "Private Pension Projection",
    "MMF Growth Projection",
    "Active Stock Portfolio Tracker"
])

st.sidebar.divider()
col_save1, col_save2 = st.sidebar.columns(2)
with col_save1:
    if st.button("💾 Save All", use_container_width=True):
        if save_app_state(app_state):
            st.toast("Settings saved to user_settings.json!", icon="✅")
with col_save2:
    if st.button("🔄 Reset", use_container_width=True):
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        st.session_state["app_state"] = get_default_state()
        if "portfolio_df" in st.session_state:
            del st.session_state["portfolio_df"]
        if "nse_status" in st.session_state:
            del st.session_state["nse_status"]
        st.toast("Reset to default values.", icon="↩️")
        st.rerun()

if app_state.get("saved_at"):
    st.sidebar.caption(f"Last saved: {app_state['saved_at']}")
st.sidebar.divider()

# =====================================================================
# 1. PAYROLL & BONUS CALCULATOR
# =====================================================================
if page == "Payroll & Bonus Calculator":
    st.title("Dynamic Payroll & Bonus Calculator")
    p = app_state["payroll"]

    st.sidebar.header("Statutory & Tax Configuration")

    with st.sidebar.expander("PAYE Tax Brackets", expanded=False):
        st.caption("Adjust thresholds or rates to reflect changes in tax law.")
        default_brackets = pd.DataFrame(p["brackets"])
        default_brackets["Upper Limit"] = default_brackets["Upper Limit"].apply(
            lambda x: np.inf if x is None else float(x)
        )

        edited_brackets_df = st.data_editor(
            default_brackets,
            num_rows="dynamic",
            column_config={
                "Lower Limit": st.column_config.NumberColumn(format="KES %.2f"),
                "Upper Limit": st.column_config.NumberColumn(format="KES %.2f"),
                "Rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
            use_container_width=True
        )
        p["brackets"] = _df_to_json_records(edited_brackets_df)

    with st.sidebar.expander("Relief & Statutory Rates", expanded=True):
        personal_relief = st.number_input("Monthly Personal Relief (KES)", value=float(p["personal_relief"]), step=100.0)
        shif_rate_pct = st.number_input("SHIF Rate (%)", value=float(p["shif_rate"]), step=0.25)
        housing_levy_pct = st.number_input("Housing Levy Rate (%)", value=float(p["housing_levy_rate"]), step=0.25)
        nssf_tier1_input = st.number_input("NSSF Tier 1 (KES)", value=float(p["nssf_tier1"]), step=60.0)
        nssf_tier2_input = st.number_input("NSSF Tier 2 (KES)", value=float(p["nssf_tier2"]), step=60.0)
        pension_pct_val = st.number_input("Total Pension Target (% of Basic)", value=float(p["pension_pct"]), step=0.5)

        p["personal_relief"] = personal_relief
        p["shif_rate"] = shif_rate_pct
        p["housing_levy_rate"] = housing_levy_pct
        p["nssf_tier1"] = nssf_tier1_input
        p["nssf_tier2"] = nssf_tier2_input
        p["pension_pct"] = pension_pct_val

        shif_rate = shif_rate_pct / 100.0
        housing_levy_rate = housing_levy_pct / 100.0
        pension_pct = pension_pct_val / 100.0

    def calculate_dynamic_paye(taxable_income, brackets_df):
        if taxable_income <= 0:
            return 0.0
        tax = 0.0
        for _, row in brackets_df.iterrows():
            lower = float(row["Lower Limit"])
            upper = float(row["Upper Limit"]) if pd.notnull(row["Upper Limit"]) else np.inf
            rate = float(row["Rate (%)"]) / 100.0

            if taxable_income > lower:
                taxable_in_bracket = min(taxable_income, upper) - lower
                tax += taxable_in_bracket * rate
            else:
                break
        return tax

    # Payroll Input Fields
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        basic_salary = st.number_input("Basic Salary (KES)", value=float(p["basic_salary"]), step=5000.0)
    with col_in2:
        transport_allowance = st.number_input("Transport Allowance (KES)", value=float(p["transport_allowance"]), step=1000.0)
    with col_in3:
        bonus_amount = st.number_input("Bonus Amount (KES)", value=float(p["bonus_amount"]), step=5000.0)

    col_ded1, col_ded2 = st.columns(2)
    with col_ded1:
        meals_deduction = st.number_input("Meals / Other Deductions (KES)", value=float(p["meals_deduction"]), step=100.0)
    with col_ded2:
        pension_arrears = st.number_input("Pension Arrears Recovery (KES)", value=float(p["pension_arrears"]), step=1000.0)

    p["basic_salary"] = basic_salary
    p["transport_allowance"] = transport_allowance
    p["bonus_amount"] = bonus_amount
    p["meals_deduction"] = meals_deduction
    p["pension_arrears"] = pension_arrears

    standard_gross = basic_salary + transport_allowance
    total_gross = standard_gross + bonus_amount

    total_nssf = nssf_tier1_input + nssf_tier2_input
    target_pension = basic_salary * pension_pct
    private_pension = max(0.0, target_pension - nssf_tier2_input)
    total_pension_deductions = total_nssf + private_pension + pension_arrears

    def render_payroll_tab(shif_base, housing_base):
        calc_shif = shif_base * shif_rate
        calc_housing = housing_base * housing_levy_rate

        taxable_pay = total_gross - calc_shif - calc_housing - total_pension_deductions
        tax_charged = calculate_dynamic_paye(taxable_pay, edited_brackets_df)
        paye = max(0.0, tax_charged - personal_relief)

        total_deductions = (
            total_nssf
            + private_pension
            + pension_arrears
            + calc_shif
            + calc_housing
            + paye
            + meals_deduction
        )
        net_pay = total_gross - total_deductions

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Gross Pay", f"KES {total_gross:,.2f}")
        m2.metric("Taxable Pay", f"KES {taxable_pay:,.2f}")
        m3.metric("Total Deductions", f"KES {total_deductions:,.2f}")
        m4.metric("Net Take-Home Pay", f"KES {net_pay:,.2f}")

        st.markdown("---")
        breakdown_data = [
            {"Category": "Earnings", "Item": "Basic Salary", "Amount (KES)": basic_salary},
            {"Category": "Earnings", "Item": "Transport Allowance", "Amount (KES)": transport_allowance},
            {"Category": "Earnings", "Item": "Bonus", "Amount (KES)": bonus_amount},
            {"Category": "Earnings", "Item": "TOTAL GROSS PAY", "Amount (KES)": total_gross},
            {"Category": "Statutory", "Item": f"NSSF Tier 1 & 2 ({total_nssf:,.2f})", "Amount (KES)": total_nssf},
            {"Category": "Statutory", "Item": f"S.H.I.F ({shif_rate*100:.2f}% on {shif_base:,.2f})", "Amount (KES)": calc_shif},
            {"Category": "Statutory", "Item": f"Housing Levy ({housing_levy_rate*100:.2f}% on {housing_base:,.2f})", "Amount (KES)": calc_housing},
            {"Category": "Tax Calculation", "Item": "Taxable Pay", "Amount (KES)": taxable_pay},
            {"Category": "Tax Calculation", "Item": "Tax Charged (Pre-Relief)", "Amount (KES)": tax_charged},
            {"Category": "Tax Calculation", "Item": "Personal Relief", "Amount (KES)": -personal_relief},
            {"Category": "Tax Calculation", "Item": "P.A.Y.E Payable", "Amount (KES)": paye},
            {"Category": "Other Deductions", "Item": "Private Pension Contribution", "Amount (KES)": private_pension},
            {"Category": "Other Deductions", "Item": "Pension Arrears Recovery", "Amount (KES)": pension_arrears},
            {"Category": "Other Deductions", "Item": "Meals & Miscellaneous", "Amount (KES)": meals_deduction},
            {"Category": "Summary", "Item": "TOTAL DEDUCTIONS", "Amount (KES)": total_deductions},
            {"Category": "Summary", "Item": "NET PAY", "Amount (KES)": net_pay},
        ]

        df_display = pd.DataFrame(breakdown_data)
        df_display["Amount (KES)"] = df_display["Amount (KES)"].apply(lambda x: f"{x:,.2f}")
        st.dataframe(df_display, use_container_width=True, hide_index=True)

    tab_paye_only, tab_paye_and_statutory = st.tabs([
        "Tab 1: Bonus in PAYE Only",
        "Tab 2: Bonus in PAYE & Statutory Deductions"
    ])

    with tab_paye_only:
        st.subheader("Scenario A: Bonus Subject to PAYE Only")
        render_payroll_tab(shif_base=standard_gross, housing_base=standard_gross)

    with tab_paye_and_statutory:
        st.subheader("Scenario B: Bonus Subject to PAYE & All Statutory Levies")
        render_payroll_tab(shif_base=total_gross, housing_base=total_gross)


# =====================================================================
# 2. LONG-TERM PRIVATE PENSION PROJECTION
# =====================================================================
elif page == "Private Pension Projection":
    st.title("Private Pension Accumulation & Growth Projection")
    pen = app_state["pension"]

    st.sidebar.header("Simulation Parameters")
    current_age_2026 = st.sidebar.number_input("Age in 2026", value=int(pen["current_age_2026"]), min_value=18, max_value=70)
    retire_age = st.sidebar.number_input("Retirement Age", value=int(pen["retire_age"]), min_value=current_age_2026, max_value=75)
    annual_interest_pct = st.sidebar.slider("Declared Annual Interest Rate (%)", min_value=4.0, max_value=18.0, value=float(pen["annual_interest"]), step=0.5)

    st.sidebar.divider()
    st.sidebar.subheader("Backlog Recovery Settings")
    recovery_months = st.sidebar.number_input("Recovery Duration (Months)", value=int(pen["recovery_months"]), min_value=0, max_value=24)
    recovery_amount = st.sidebar.number_input("Monthly Arrears Deduction (KES)", value=float(pen["recovery_amount"]), step=100.0)
    employer_matches_arrears = st.sidebar.checkbox("Employer Matches Arrears", value=bool(pen["employer_matches_arrears"]))

    st.sidebar.divider()
    view_type = st.sidebar.radio("Table Display Mode:", ["Annual View", "Monthly View (Detailed)"])

    col_core1, col_core2, col_core3 = st.columns(3)
    starting_basic = col_core1.number_input("Starting Basic Salary (KES)", value=float(pen["starting_basic"]), step=5000.0)
    pension_target_pct_val = col_core2.number_input("Target Pension % (Inclusive of Tier 2)", value=float(pen["pension_target_pct"]), step=1.0)
    tax_exempt_limit = 30000.0
    nssf_tier2 = col_core3.number_input("Static NSSF Tier 2 Deduction (KES)", value=float(pen["nssf_tier2"]), step=100.0)
    employer_match_pct = col_core3.number_input("Employer Match Rate (%)", value=float(pen["employer_match_rate"]), step=10.0)

    st.markdown("### Salary Escalation Engine")
    st.caption("Salary increases and promotional milestones automatically trigger every **February**, aligning with your birthday and anniversary month.")

    esc_col1, esc_col2 = st.columns([1, 2])
    with esc_col1:
        base_annual_growth_pct = st.number_input("Baseline Annual Salary Increase (%)", value=float(pen["base_annual_growth"]), step=1.0)
    with esc_col2:
        default_adjustments = pd.DataFrame(pen["milestones"])
        milestone_df = st.data_editor(
            default_adjustments,
            num_rows="dynamic",
            column_config={"Adjustment Type": st.column_config.SelectboxColumn(options=["Percentage", "Fixed Amount (KES)"])},
            use_container_width=True
        )

    pen.update({
        "current_age_2026": current_age_2026,
        "retire_age": retire_age,
        "annual_interest": annual_interest_pct,
        "recovery_months": recovery_months,
        "recovery_amount": recovery_amount,
        "employer_matches_arrears": employer_matches_arrears,
        "starting_basic": starting_basic,
        "pension_target_pct": pension_target_pct_val,
        "nssf_tier2": nssf_tier2,
        "employer_match_rate": employer_match_pct,
        "base_annual_growth": base_annual_growth_pct,
        "milestones": _df_to_json_records(milestone_df),
    })

    annual_interest = annual_interest_pct / 100.0
    pension_target_pct = pension_target_pct_val / 100.0
    employer_match_rate = employer_match_pct / 100.0
    base_annual_growth = base_annual_growth_pct / 100.0

    months_total = (retire_age - current_age_2026) * 12
    monthly_interest_rate = (1 + annual_interest)**(1/12) - 1
    current_basic = starting_basic
    balance = 0.0
    records = []

    start_date = pd.to_datetime('2026-08-01')
    birth_year = 2026 - current_age_2026
    join_year = 2026
    join_month = 2

    for m in range(months_total):
        current_date = start_date + pd.DateOffset(months=m)
        sim_age = current_date.year - birth_year if current_date.month >= 2 else current_date.year - birth_year - 1
        yos = current_date.year - join_year if current_date.month >= join_month else current_date.year - join_year - 1

        if m > 0 and current_date.month == 2:
            current_basic *= (1 + base_annual_growth)
            milestones_for_age = milestone_df[milestone_df["Trigger Age"] == sim_age]
            for _, row in milestones_for_age.iterrows():
                val = float(row["Value"]) if pd.notnull(row["Value"]) else 0.0
                if val > 0:
                    if row["Adjustment Type"] == "Percentage":
                        current_basic *= (1 + (val / 100.0))
                    elif row["Adjustment Type"] == "Fixed Amount (KES)":
                        current_basic += val

        target_amount = current_basic * pension_target_pct
        ee_private = max(0.0, target_amount - nssf_tier2)
        er_private = ee_private * employer_match_rate

        arrears_ee = recovery_amount if m < recovery_months else 0.0
        arrears_er = recovery_amount * employer_match_rate if (m < recovery_months and employer_matches_arrears) else 0.0

        total_ee = ee_private + arrears_ee
        total_er = er_private + arrears_er
        monthly_inflow = total_ee + total_er

        interest_earned = balance * monthly_interest_rate
        balance += interest_earned + monthly_inflow

        records.append({
            "Date": current_date.strftime('%Y-%b'), "Year": current_date.year, "Age": sim_age, "Years of Service": yos,
            "Potential Basic Salary": current_basic, "Employee Contribution": total_ee, "Employer Match": total_er,
            "Interest Earned": interest_earned, "Closing Balance": balance, "Tax Limit Exceeded": total_ee > tax_exempt_limit
        })

    results_df = pd.DataFrame(records)
    if not results_df.empty:
        st.divider()
        st.markdown(f"### Projection Summary at Age {retire_age}")

        if results_df["Tax Limit Exceeded"].any():
            st.warning("**Tax Note:** Employee contribution exceeds the KES 30,000 monthly tax-deductible limit at certain points in this model. The excess portion will be subject to P.A.Y.E.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Pension Balance", f"KES {results_df['Closing Balance'].iloc[-1]:,.0f}")
        m2.metric("Total Employee Contrib.", f"KES {results_df['Employee Contribution'].sum():,.0f}")
        m3.metric("Total Employer Match", f"KES {results_df['Employer Match'].sum():,.0f}")
        m4.metric("Total Interest Earned", f"KES {results_df['Interest Earned'].sum():,.0f}")

        annual_chart_data = results_df.groupby("Year").last().reset_index()
        annual_chart_data["Cumulative Contributions"] = (
            results_df.groupby("Year")["Employee Contribution"].sum().cumsum() +
            results_df.groupby("Year")["Employer Match"].sum().cumsum()
        )
        annual_chart_data = annual_chart_data.set_index("Year")

        st.markdown("#### Growth Trajectory")
        st.line_chart(annual_chart_data, y=["Closing Balance", "Cumulative Contributions"], use_container_width=True)

        st.markdown(f"#### Detailed Actuarial Table ({view_type})")
        if view_type == "Annual View":
            display_df = results_df.groupby("Year").agg({
                "Age": "last", "Years of Service": "last", "Potential Basic Salary": "last",
                "Employee Contribution": "sum", "Employer Match": "sum", "Interest Earned": "sum", "Closing Balance": "last"
            }).reset_index()
        else:
            display_df = results_df.copy()

        for col in display_df.columns:
            if col not in ["Date", "Year", "Age", "Years of Service", "Tax Limit Exceeded"]:
                display_df[col] = display_df[col].apply(lambda x: f"KES {x:,.0f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)


# =====================================================================
# 3. MMF GROWTH PROJECTION
# =====================================================================
elif page == "MMF Growth Projection":
    st.title("Money Market Fund (MMF) Growth Simulator")
    mmf = app_state["mmf"]

    st.sidebar.header("MMF Parameters")
    initial_balance = st.sidebar.number_input("Starting Balance (KES)", value=float(mmf["initial_balance"]), step=10000.0)
    annual_rate_pct = st.sidebar.slider("Annual Interest Rate (%)", min_value=1.0, max_value=20.0, value=float(mmf["annual_rate"]), step=0.25)
    tax_rate_pct = st.sidebar.number_input("Withholding Tax on Interest (%)", value=float(mmf["tax_rate"]), step=1.0)
    proj_years = st.sidebar.number_input("Projection Duration (Years)", value=int(mmf["proj_years"]), min_value=1, max_value=30)

    st.sidebar.divider()
    view_type = st.sidebar.radio("Table Display Mode:", ["Annual View", "Monthly View (Detailed)"])

    st.markdown("### Contribution Schedule")
    st.caption("Set your baseline monthly contribution. You can schedule adjustments over time using the table below.")

    col_mmf1, col_mmf2 = st.columns([1, 2])
    with col_mmf1:
        base_contribution = st.number_input("Monthly Contribution (KES)", value=float(mmf["base_contribution"]), step=1000.0)

    with col_mmf2:
        st.markdown("**Future Contribution Adjustments**")
        default_mmf_adjustments = pd.DataFrame(mmf["adjustments"])
        mmf_adj_df = st.data_editor(
            default_mmf_adjustments,
            num_rows="dynamic",
            use_container_width=True
        )

    mmf.update({
        "initial_balance": initial_balance,
        "annual_rate": annual_rate_pct,
        "tax_rate": tax_rate_pct,
        "proj_years": proj_years,
        "base_contribution": base_contribution,
        "adjustments": _df_to_json_records(mmf_adj_df),
    })

    annual_rate = annual_rate_pct / 100.0
    tax_rate = tax_rate_pct / 100.0

    start_date = pd.to_datetime('2026-09-30')
    months_total = proj_years * 12

    balance = initial_balance
    records = []
    current_contribution = base_contribution

    adj_dict = {}
    for _, row in mmf_adj_df.iterrows():
        try:
            y = int(row["Effective Year"])
            m = int(row["Effective Month"])
            val = float(row["New Contribution (KES)"])
            adj_dict[(y, m)] = val
        except (ValueError, TypeError):
            continue

    for i in range(months_total):
        current_date = start_date + pd.DateOffset(months=i)
        current_date = current_date + pd.offsets.MonthEnd(0)

        y = current_date.year
        m = current_date.month

        if (y, m) in adj_dict:
            current_contribution = adj_dict[(y, m)]

        days_in_month = current_date.days_in_month

        gross_interest = balance * (((1 + annual_rate / 365.0)**days_in_month) - 1)
        tax_deduction = gross_interest * tax_rate
        net_interest = gross_interest - tax_deduction

        balance += net_interest + current_contribution

        records.append({
            "Date": current_date.strftime('%Y-%b'), "Year": y,
            "Monthly Contribution": current_contribution, "Gross Interest": gross_interest,
            "Withholding Tax (15%)": tax_deduction, "Net Interest Earned": net_interest, "Closing Balance": balance
        })

    results_df = pd.DataFrame(records)
    if not results_df.empty:
        st.divider()
        st.markdown(f"### MMF Projection Summary ({proj_years} Years)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Net Balance", f"KES {results_df['Closing Balance'].iloc[-1]:,.0f}")
        m2.metric("Total Principal Contributed", f"KES {results_df['Monthly Contribution'].sum():,.0f}")
        m3.metric("Total Net Interest", f"KES {results_df['Net Interest Earned'].sum():,.0f}")
        m4.metric("Total Tax Withheld", f"KES {results_df['Withholding Tax (15%)'].sum():,.0f}")

        annual_chart_data = results_df.groupby("Year").last().reset_index()
        annual_chart_data["Cumulative Principal"] = initial_balance + results_df.groupby("Year")["Monthly Contribution"].sum().cumsum()
        annual_chart_data = annual_chart_data.set_index("Year")

        st.markdown("#### Growth vs. Principal Trajectory")
        st.line_chart(annual_chart_data, y=["Closing Balance", "Cumulative Principal"], use_container_width=True)

        st.markdown(f"#### Detailed Ledger ({view_type})")
        if view_type == "Annual View":
            display_df = results_df.groupby("Year").agg({
                "Monthly Contribution": "sum", "Gross Interest": "sum", "Withholding Tax (15%)": "sum",
                "Net Interest Earned": "sum", "Closing Balance": "last"
            }).reset_index()
            display_df.rename(columns={"Monthly Contribution": "Annual Contributions"}, inplace=True)
        else:
            display_df = results_df.drop(columns=["Year"])

        for col in display_df.columns:
            if col not in ["Date", "Year"]:
                display_df[col] = display_df[col].apply(lambda x: f"KES {x:,.2f}")

        st.dataframe(display_df, use_container_width=True, hide_index=True)


# =====================================================================
# 4. ACTIVE STOCK PORTFOLIO TRACKER (WITH RAPIDAPI + PERSISTENCE)
# =====================================================================
elif page == "Active Stock Portfolio Tracker":
    st.title("Dynamic Stock Portfolio & Dividend Forecaster")
    stk = app_state["stocks"]

    # Sidebar Live Data Settings
    st.sidebar.header("Live NSE Market Data (RapidAPI)")
    auto_fetch = st.sidebar.checkbox("Auto-fetch live prices on load", value=True)
    with st.sidebar.expander("RapidAPI Credentials", expanded=False):
        st.caption(
            "Automatically reads `RAPIDAPI_KEY` and `RAPIDAPI_HOST` from "
            "Streamlit Secrets if configured."
        )
        default_key = st.secrets.get("RAPIDAPI_KEY", "") if hasattr(st, "secrets") else ""
        default_host = st.secrets.get("RAPIDAPI_HOST", "") if hasattr(st, "secrets") else ""
        rapidapi_key = st.text_input("RAPIDAPI_KEY", value=default_key, type="password")
        rapidapi_host = st.text_input(
            "RAPIDAPI_HOST",
            value=default_host,
            placeholder="e.g. nairobi-stock-exchange-nse.p.rapidapi.com",
        )

    # Initialize persistent portfolio state from saved settings
    if "portfolio_df" not in st.session_state:
        st.session_state["portfolio_df"] = pd.DataFrame(stk["portfolio"])

    def apply_live_prices(clear_cache=False):
        if clear_cache:
            fetch_nse_prices.clear()
        df = st.session_state["portfolio_df"].copy()
        tickers = df["Ticker"].dropna().astype(str).tolist()
        live_prices, source, ts, err = fetch_nse_prices(tickers, rapidapi_key, rapidapi_host)

        updated_count = 0
        for idx, row in df.iterrows():
            sym = str(row["Ticker"]).strip().upper()
            if sym in live_prices:
                df.at[idx, "Current Price (KES)"] = live_prices[sym]
                updated_count += 1

        st.session_state["portfolio_df"] = df
        stk["portfolio"] = _df_to_json_records(df)
        save_app_state(app_state)
        st.session_state["nse_status"] = {
            "source": source,
            "timestamp": ts,
            "updated": updated_count,
            "total": len([t for t in tickers if t.strip()]),
            "error": err,
        }

    # Auto-fetch once on initial visit
    if auto_fetch and "nse_status" not in st.session_state:
        with st.spinner("Fetching live NSE prices from RapidAPI..."):
            apply_live_prices(clear_cache=False)

    # Top Action Bar
    col_hdr, col_btn = st.columns([4, 1])
    with col_hdr:
        st.markdown("### Portfolio Builder & Investment Strategy")
        st.caption("Add new stocks, update your holdings, and set your target allocations. **Ensure allocations sum exactly to 100%.**")
    with col_btn:
        if st.button("🔄 Refresh Live Prices", use_container_width=True):
            with st.spinner("Refreshing live NSE prices..."):
                apply_live_prices(clear_cache=True)

    # Live Fetch Status Banner
    if "nse_status" in st.session_state:
        status = st.session_state["nse_status"]
        if status["updated"] > 0:
            st.success(
                f"Live prices updated for **{status['updated']}/{status['total']}** tickers "
                f"via **{status['source']}** at {status['timestamp']}."
            )
        if status["error"]:
            st.warning(f"Live price note: {status['error']} (Keeping previous/saved prices.)")

    # Dynamic Editable Dataframe
    edited_port = st.data_editor(
        st.session_state["portfolio_df"],
        num_rows="dynamic",
        use_container_width=True,
        key="portfolio_editor",
        column_config={
            "Current Price (KES)": st.column_config.NumberColumn(format="KES %.2f"),
            "Target Allocation (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Est. Annual Appr. (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Est. Div Yield (%)": st.column_config.NumberColumn(format="%.1f%%"),
        }
    )
    st.session_state["portfolio_df"] = edited_port
    stk["portfolio"] = _df_to_json_records(edited_port)

    total_alloc = edited_port["Target Allocation (%)"].sum()
    current_total_value = (edited_port["Shares"] * edited_port["Current Price (KES)"]).sum()

    st.metric("Current Portfolio Value (Live Baseline)", f"KES {current_total_value:,.2f}")

    if not np.isclose(total_alloc, 100.0):
        st.error(f"**Allocation Error:** Your Target Allocations sum to {total_alloc}%. They must equal 100% to run the projection.")

    st.divider()

    st.markdown("### Simulation Parameters")
    col_strat1, col_strat2, col_strat3, col_strat4 = st.columns(4)
    monthly_investment = col_strat1.number_input("Monthly Investment (KES)", value=float(stk["monthly_investment"]), step=5000.0)
    proj_years_stocks = col_strat2.number_input("Projection Timeline (Years)", value=int(stk["proj_years_stocks"]), min_value=1, max_value=30)
    reinvest_divs = col_strat3.checkbox("Reinvest Dividends (DRIP)", value=bool(stk["reinvest_divs"]))
    view_type = col_strat4.radio("Table Display Mode:", ["Annual View", "Monthly View (Detailed)"])

    stk.update({
        "monthly_investment": monthly_investment,
        "proj_years_stocks": proj_years_stocks,
        "reinvest_divs": reinvest_divs,
    })

    if np.isclose(total_alloc, 100.0):
        months_total = proj_years_stocks * 12

        port_dict = {}
        for _, row in edited_port.iterrows():
            ticker = str(row["Ticker"]).strip()
            if ticker == "" or ticker == "nan":
                continue

            port_dict[ticker] = {
                "value": float(row["Shares"]) * float(row["Current Price (KES)"]),
                "alloc": float(row["Target Allocation (%)"]) / 100.0,
                "monthly_appr": (1 + float(row["Est. Annual Appr. (%)"]) / 100.0)**(1/12) - 1,
                "monthly_yield": (float(row["Est. Div Yield (%)"]) / 100.0) / 12.0
            }

        records = []
        cum_divs = 0.0
        start_date = pd.to_datetime('2026-09-01')

        for m in range(months_total):
            current_date = start_date + pd.DateOffset(months=m)
            month_divs = 0.0
            total_val = 0.0

            record = {
                "Date": current_date.strftime('%Y-%b'),
                "Year": current_date.year
            }

            for ticker, data in port_dict.items():
                data["value"] += monthly_investment * data["alloc"]
                data["value"] *= (1 + data["monthly_appr"])
                div = data["value"] * data["monthly_yield"]
                month_divs += div

                if reinvest_divs:
                    data["value"] += div

                total_val += data["value"]
                record[f"{ticker} Value"] = data["value"]

            cum_divs += month_divs

            record["Total Portfolio Value"] = total_val
            record["Dividends Earned"] = month_divs
            record["Cumulative Dividends"] = cum_divs

            records.append(record)

        res_df = pd.DataFrame(records)

        st.divider()
        st.markdown(f"### Projection Results ({proj_years_stocks} Years)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Future Portfolio Value", f"KES {res_df['Total Portfolio Value'].iloc[-1]:,.0f}")
        m2.metric("Total Fresh Capital Invested", f"KES {monthly_investment * months_total:,.0f}")
        m3.metric("Total Dividends Generated", f"KES {res_df['Cumulative Dividends'].iloc[-1]:,.0f}")

        chart_data = res_df.groupby("Year").last().reset_index()
        chart_data = chart_data.set_index("Year")
        st.line_chart(chart_data[["Total Portfolio Value", "Cumulative Dividends"]], use_container_width=True)

        st.markdown(f"#### Portfolio Ledger ({view_type})")
        if view_type == "Annual View":
            agg_dict = {
                "Total Portfolio Value": "last",
                "Dividends Earned": "sum",
                "Cumulative Dividends": "last"
            }
            for ticker in port_dict.keys():
                agg_dict[f"{ticker} Value"] = "last"

            display_df = res_df.groupby("Year").agg(agg_dict).reset_index()
            display_df.rename(columns={"Dividends Earned": "Annual Dividends Earned"}, inplace=True)
        else:
            display_df = res_df.drop(columns=["Year"])

        for col in display_df.columns:
            if col not in ["Date", "Year"]:
                display_df[col] = display_df[col].apply(lambda x: f"KES {x:,.0f}")

        st.dataframe(display_df, use_container_width=True, hide_index=True)
