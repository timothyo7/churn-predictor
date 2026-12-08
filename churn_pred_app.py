import streamlit as st
import pickle
import pandas as pd

# ---------------------------------------------------------------
# EDIT THIS LINE: your full name, shown in the page header
STUDENT_NAME = "YOUR NAME"
# ---------------------------------------------------------------

# UI improvement 1: browser tab title and icon (must be the first Streamlit call)
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")


# Load the saved model (churn_predictor.pkl must be in the same folder as this file)
# st.cache_resource loads the file once instead of on every click
@st.cache_resource
def load_model():
    with open("churn_predictor.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()

# The 7 features, in the SAME order and with the SAME encoding used to train the model
FEATURES = ["SeniorCitizen", "Partner", "tenure", "Contract",
            "InternetService", "PaperlessBilling", "MonthlyCharges"]


# Function to make predictions
def predict_churn(model, features):
    customer = pd.DataFrame([features], columns=FEATURES)
    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]
    return prediction, probability


# UI improvement: a retention suggestion based on the prediction and the customer's details
def retention_suggestions(probability, tenure, contract, internet, monthly):
    tips = []
    if probability >= 0.5:
        if contract == "Month-to-month":
            tips.append("Offer a discounted **one-year contract**. Month-to-month customers churn the most, "
                        "and contract type is the model's most important feature.")
        if tenure < 12:
            tips.append("This is a **new customer** (under 12 months). Schedule an onboarding check-in call.")
        if internet == "Fiber optic":
            tips.append("Fiber-optic customers churn more often. Check the **service quality** and offer a "
                        "loyalty bundle.")
        if monthly > 80:
            tips.append(f"The bill is high (${monthly:,.2f}). Review the plan and offer a **lower-cost tier** "
                        "or a promotional credit.")
        if not tips:
            tips.append("Have the retention team contact this customer with a personalized offer.")
    elif probability >= 0.3:
        tips.append("Moderate risk. Add this customer to a **watch list** and send a satisfaction survey.")
    else:
        tips.append("Low risk. No action needed beyond the normal customer experience. "
                    "Consider them for **referral or upsell** programs.")
    return tips


# Streamlit app
def main():
    # UI improvement 2: sidebar "About this app" box
    with st.sidebar:
        st.header("ℹ️ About this app")
        st.markdown(
            """
            **Purpose:** flag telecom customers at risk of cancelling so a retention team can act early.

            **Data source:** IBM Telco Customer Churn sample dataset
            (7,043 customers, 26.5% churned).

            **Model:** Decision Tree classifier (max depth 5), trained on 7 features.

            **Test accuracy:** 79.3%
            **Test AUC:** 0.834
            """
        )
        st.caption("Most important features: Contract, tenure, InternetService.")

    # Required: full name in the page header
    st.title("📉 Customer Churn Predictor")
    st.markdown(f"#### Built by {STUDENT_NAME}")
    st.write("Enter the customer's details below and click **Predict** to see whether the customer is "
             "likely to leave (churn).")

    # UI improvement 3: inputs grouped in a form with two columns (and help= tooltips)
    with st.form("customer_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("👤 Customer profile")
            senior = st.radio("Senior citizen (65 or older)?", ("No", "Yes"), horizontal=True,
                              help="Is the customer 65 years old or older?")
            partner = st.radio("Has a partner?", ("No", "Yes"), horizontal=True,
                               help="Does the customer have a spouse or partner?")
            tenure = st.number_input("Tenure (months with the company)", min_value=0, max_value=72, step=1,
                                     value=12,
                                     help="How many months the customer has been with the company (0 to 72).")
            paperless = st.radio("Paperless billing?", ("No", "Yes"), horizontal=True,
                                 help="Does the customer get bills by email instead of on paper?")

        with col2:
            st.subheader("📄 Account & service")
            contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"],
                                    help="Month-to-month can cancel any time; one- and two-year contracts "
                                         "lock the customer in.")
            internet = st.selectbox("Internet service", ["No", "DSL", "Fiber optic"],
                                    help="The type of home internet the customer pays for, if any.")
            monthly = st.number_input("Monthly charges (USD)", min_value=0.0, max_value=200.0, step=0.01,
                                      value=70.0, format="%.2f",
                                      help="The customer's current monthly bill in US dollars "
                                           "(most are between $18 and $119).")

        submitted = st.form_submit_button("🔮 Predict", type="primary")

    # Convert the inputs to the numeric codes the model was trained with
    yes_no = {"No": 0, "Yes": 1}
    contract_code = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    internet_code = {"No": 0, "DSL": 1, "Fiber optic": 2}

    # Prepare features for prediction (same order as FEATURES)
    features = [yes_no[senior], yes_no[partner], tenure, contract_code[contract],
                internet_code[internet], yes_no[paperless], monthly]

    # Prediction
    if submitted:
        prediction, probability = predict_churn(model, features)

        st.divider()
        st.subheader("Prediction result")

        # UI improvement 4: result in color
        if prediction == 1:
            st.error("⚠️ **Likely to CHURN.** This customer is at risk of leaving.")
        else:
            st.success("✅ **Likely to STAY.** This customer is not expected to leave.")

        # UI improvement 5: churn probability shown with st.metric and st.progress
        m1, m2 = st.columns(2)
        m1.metric("Churn probability", f"{probability:.0%}")
        m2.metric("Retention probability", f"{1 - probability:.0%}")
        st.progress(float(probability), text=f"Churn risk: {probability:.0%}")

        # UI improvement 6: retention suggestion
        st.subheader("💡 Suggested retention action")
        for tip in retention_suggestions(probability, tenure, contract, internet, monthly):
            st.info(tip)

        # Extra: show exactly what was sent to the model (useful for checking the encoding)
        with st.expander("See the encoded values sent to the model"):
            st.dataframe(pd.DataFrame([features], columns=FEATURES), hide_index=True)

    # UI improvement 7: footer with the course name and semester
    st.divider()
    st.caption(f"BSAN 6500: Digital Transformation with Emerging Technologies · Fall 2026 · Built by {STUDENT_NAME}")


if __name__ == "__main__":
    main()
