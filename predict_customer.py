# ============================================================
# CUSTOMER CHURN PREDICTION SYSTEM
# New Customer Prediction
# ============================================================

import joblib
import pandas as pd


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = "models/customer_churn_model.pkl"

model = joblib.load(MODEL_PATH)


# ============================================================
# GET CUSTOMER INFORMATION
# ============================================================

print("\n")
print("=" * 60)
print("CUSTOMER CHURN PREDICTION SYSTEM")
print("=" * 60)

print("\nEnter customer information:\n")


age = int(
    input("Age: ")
)

gender = input(
    "Gender (Male/Female): "
).strip()

tenure = int(
    input("Tenure: ")
)

usage_frequency = int(
    input("Usage Frequency: ")
)

support_calls = int(
    input("Support Calls: ")
)

payment_delay = int(
    input("Payment Delay: ")
)

subscription_type = input(
    "Subscription Type (Basic/Standard/Premium): "
).strip()

contract_length = input(
    "Contract Length (Monthly/Quarterly/Annual): "
).strip()

total_spend = float(
    input("Total Spend: ")
)

last_interaction = int(
    input("Last Interaction: ")
)


# ============================================================
# CREATE CUSTOMER DATAFRAME
# ============================================================

customer = pd.DataFrame(
    {
        "Age": [age],
        "Gender": [gender],
        "Tenure": [tenure],
        "Usage Frequency": [usage_frequency],
        "Support Calls": [support_calls],
        "Payment Delay": [payment_delay],
        "Subscription Type": [subscription_type],
        "Contract Length": [contract_length],
        "Total Spend": [total_spend],
        "Last Interaction": [last_interaction]
    }
)


# ============================================================
# PREDICTION
# ============================================================

prediction = model.predict(
    customer
)[0]

probability = model.predict_proba(
    customer
)[0][1]


# ============================================================
# RISK CLASSIFICATION
# ============================================================

if probability >= 0.70:

    risk = "HIGH RISK"

elif probability >= 0.40:

    risk = "MEDIUM RISK"

else:

    risk = "LOW RISK"


# ============================================================
# RISK FACTOR ANALYSIS
# ============================================================

risk_factors = []

if support_calls >= 5:
    risk_factors.append(
        "High number of support calls"
    )

if payment_delay >= 15:
    risk_factors.append(
        "Long payment delay"
    )

if usage_frequency <= 10:
    risk_factors.append(
        "Low usage frequency"
    )

if tenure <= 12:
    risk_factors.append(
        "Short customer tenure"
    )

if last_interaction >= 20:
    risk_factors.append(
        "Long time since last interaction"
    )

if contract_length.lower() == "monthly":
    risk_factors.append(
        "Monthly contract"
    )


# ============================================================
# RETENTION RECOMMENDATIONS
# ============================================================

recommendations = []

if risk == "HIGH RISK":

    recommendations.extend(
        [
            "Contact the customer proactively.",
            "Review and improve customer support.",
            "Investigate payment-related issues.",
            "Encourage greater product usage.",
            "Consider a suitable retention offer.",
            "Consider a better subscription option."
        ]
    )

elif risk == "MEDIUM RISK":

    recommendations.extend(
        [
            "Monitor customer usage.",
            "Monitor support interactions.",
            "Encourage regular product usage.",
            "Check for payment problems.",
            "Engage the customer before risk increases."
        ]
    )

else:

    recommendations.extend(
        [
            "Maintain the existing customer experience.",
            "Continue normal customer engagement.",
            "Encourage continued product usage."
        ]
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

if prediction == 1:

    print("Predicted Churn: YES")

else:

    print("Predicted Churn: NO")


print(
    f"Churn Probability: {probability * 100:.2f}%"
)

print(
    f"Customer Risk: {risk}"
)


# ============================================================
# DISPLAY RISK FACTORS
# ============================================================

print("\nRisk Factors:")

if len(risk_factors) == 0:

    print(
        "No major predefined risk factors detected."
    )

else:

    for factor in risk_factors:

        print(
            f"- {factor}"
        )


# ============================================================
# DISPLAY RECOMMENDATIONS
# ============================================================

print("\nRetention Recommendations:")

for recommendation in recommendations:

    print(
        f"- {recommendation}"
    )


print("\n" + "=" * 60)
print(
    "Note: This is a decision-support prediction, "
    "not a guaranteed outcome."
)
print("=" * 60)