import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Define pipeline classes for clean unpickling across all modules
class TelcoColumnTransformer:
    def __init__(self, num_cols, cat_cols):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.means = {}
        self.stds = {}
        self.categories = {}
        self.feature_names_ = []

    def fit(self, X):
        for col in self.num_cols:
            self.means[col] = float(X[col].mean())
            std = float(X[col].std(ddof=0))
            self.stds[col] = std if std != 0 else 1.0
        
        for col in self.cat_cols:
            self.categories[col] = sorted(list(X[col].astype(str).unique()))
        
        num_names = [f'num__{col}' for col in self.num_cols]
        cat_names = []
        for col in self.cat_cols:
            for cat in self.categories[col]:
                cat_names.append(f'cat__{col}_{cat}')
        self.feature_names_ = num_names + cat_names
        return self

    def transform(self, X):
        X_num = pd.DataFrame(index=X.index)
        for col in self.num_cols:
            X_num[f'num__{col}'] = (X[col] - self.means[col]) / self.stds[col]
        
        cat_dfs = []
        for col in self.cat_cols:
            cats = self.categories[col]
            s = X[col].astype(str)
            for cat in cats:
                cat_dfs.append((s == cat).astype(float).rename(f'cat__{col}_{cat}'))
        
        X_cat = pd.concat(cat_dfs, axis=1)
        res = pd.concat([X_num, X_cat], axis=1)
        return res.values

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def get_feature_names_out(self):
        return np.array(self.feature_names_)

class TelcoXGBoostClassifier:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, scale_pos_weight=2.768, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state
        self.trees = []
        self.f0 = 0.0

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -15, 15)))

    def fit(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        p_mean = np.mean(y_arr)
        self.f0 = np.log(p_mean / (1.0 - p_mean))
        
        raw_preds = np.full(len(y_arr), self.f0, dtype=float)
        rng = np.random.RandomState(self.random_state)
        self.trees = []
        
        for i in range(self.n_estimators):
            p = self._sigmoid(raw_preds)
            weights = np.where(y_arr == 1, self.scale_pos_weight, 1.0)
            residuals = weights * (y_arr - p)
            
            tree_seed = rng.randint(0, 1000000)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=tree_seed)
            tree.fit(X_arr, residuals)
            
            raw_preds += self.learning_rate * tree.predict(X_arr)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        X_arr = np.asarray(X)
        raw_preds = np.full(len(X_arr), self.f0, dtype=float)
        for tree in self.trees:
            raw_preds += self.learning_rate * tree.predict(X_arr)
        p1 = self._sigmoid(raw_preds)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

class TelcoXGBoostPipeline:
    def __init__(self, preprocessor, n_estimators=100, learning_rate=0.05, max_depth=3, scale_pos_weight=2.768, random_state=42):
        self.preprocessor = preprocessor
        self.model = TelcoXGBoostClassifier(
            n_estimators=n_estimators, 
            learning_rate=learning_rate, 
            max_depth=max_depth, 
            scale_pos_weight=scale_pos_weight, 
            random_state=random_state
        )
        
    def fit(self, X, y):
        X_trans = self.preprocessor.transform(X)
        self.model.fit(X_trans, y)
        return self
        
    def predict(self, X):
        X_trans = self.preprocessor.transform(X)
        return self.model.predict(X_trans)
        
    def predict_proba(self, X):
        X_trans = self.preprocessor.transform(X)
        return self.model.predict_proba(X_trans)

# Bind classes into __main__ to ensure pickle unpickling anywhere
main_module = sys.modules['__main__']
main_module.TelcoColumnTransformer = TelcoColumnTransformer
main_module.TelcoXGBoostClassifier = TelcoXGBoostClassifier
main_module.TelcoXGBoostPipeline = TelcoXGBoostPipeline

# Load Saved Champion Model
def load_champion_pipeline():
    return joblib.load('best_model_pipeline.joblib')

# Feature name mapping for clean, human-readable display
FEATURE_NAME_MAP = {
    'cat__Contract_Month-to-month': 'Month-to-month contract',
    'cat__Contract_One year': 'One-year contract',
    'cat__Contract_Two year': 'Two-year contract',
    'num__tenure': 'Customer tenure duration',
    'num__MonthlyCharges': 'Monthly charges amount',
    'num__TotalCharges': 'Total cumulative charges',
    'num__TotalChargesPerTenure': 'Avg monthly billing velocity',
    'num__ServiceCount': 'Subscribed services count',
    'num__HasSecurityOrTechSupport': 'Security / TechSupport protection',
    'num__IsHighRiskPlan': 'High-risk plan (Month-to-month + E-Check)',
    'cat__InternetService_Fiber optic': 'Fiber optic internet service',
    'cat__InternetService_DSL': 'DSL internet service',
    'cat__InternetService_No': 'No internet service',
    'cat__PaymentMethod_Electronic check': 'Electronic check payment method',
    'cat__PaymentMethod_Bank transfer (automatic)': 'Bank transfer (auto-pay)',
    'cat__PaymentMethod_Credit card (automatic)': 'Credit card (auto-pay)',
    'cat__PaymentMethod_Mailed check': 'Mailed check payment',
    'cat__OnlineSecurity_No': 'No Online Security add-on',
    'cat__OnlineSecurity_Yes': 'Active Online Security',
    'cat__TechSupport_No': 'No Tech Support add-on',
    'cat__TechSupport_Yes': 'Active Tech Support',
    'cat__OnlineBackup_No': 'No Online Backup add-on',
    'cat__OnlineBackup_Yes': 'Active Online Backup',
    'cat__DeviceProtection_No': 'No Device Protection add-on',
    'cat__DeviceProtection_Yes': 'Active Device Protection',
    'cat__PaperlessBilling_Yes': 'Paperless billing enabled',
    'cat__PaperlessBilling_No': 'Paperless billing disabled',
    'cat__Partner_No': 'Single (No partner)',
    'cat__Partner_Yes': 'Has partner',
    'cat__Dependents_No': 'No dependents',
    'cat__Dependents_Yes': 'Has dependents',
    'num__SeniorCitizen': 'Senior citizen status',
    'cat__MultipleLines_No': 'Single phone line',
    'cat__MultipleLines_Yes': 'Multiple phone lines',
    'cat__StreamingTV_Yes': 'Streaming TV active',
    'cat__StreamingTV_No': 'No Streaming TV',
    'cat__StreamingMovies_Yes': 'Streaming Movies active',
    'cat__StreamingMovies_No': 'No Streaming Movies',
    'cat__gender_Female': 'Gender: Female',
    'cat__gender_Male': 'Gender: Male',
    'cat__PhoneService_Yes': 'Phone service active',
    'cat__PhoneService_No': 'No phone service'
}

def compute_instance_shap(model, x_trans_1d):
    """Compute exact SHAP feature contribution values for a single transformed customer."""
    n_feats = len(x_trans_1d)
    shap_vals = np.zeros(n_feats)
    
    for tree in model.trees:
        f = tree.tree_.feature
        t = tree.tree_.threshold
        v = tree.tree_.value
        left = tree.tree_.children_left
        right = tree.tree_.children_right
        
        node = 0
        while f[node] != -2:  # Not leaf
            feat = f[node]
            thresh = t[node]
            val_curr = v[node][0][0]
            if x_trans_1d[feat] <= thresh:
                next_n = left[node]
            else:
                next_n = right[node]
            val_next = v[next_n][0][0]
            shap_vals[feat] += model.learning_rate * (val_next - val_curr)
            node = next_n
            
    return shap_vals

def main():
    st.set_page_config(
        page_title="ConnectTel Customer Churn Predictor",
        page_icon="🔮",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    pipeline = load_champion_pipeline()

    # Title and Subtitle
    st.title("ConnectTel Customer Churn Prediction")
    st.caption("AI-powered customer retention assistant (Tuned XGBoost Champion Model with SHAP Explainability)")
    st.markdown("---")

    # Layout: 3 Column Input Form
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("1. Customer Information")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen_input = st.selectbox("Senior Citizen", ["No", "Yes"])
        senior_citizen = 1 if senior_citizen_input == "Yes" else 0
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    with col2:
        st.subheader("2. Subscribed Services")
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12, step=1)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        
        if phone_service == "Yes":
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])
        else:
            multiple_lines = "No phone service"
            
        internet_service = st.selectbox("Internet Service Provider", ["Fiber optic", "DSL", "No"])
        
        if internet_service != "No":
            online_security = st.selectbox("Online Security", ["No", "Yes"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])
        else:
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

    with col3:
        st.subheader("3. Account Information")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method", 
            [
                "Electronic check", 
                "Mailed check", 
                "Bank transfer (automatic)", 
                "Credit card (automatic)"
            ]
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
        
        default_total = float(np.round(tenure * monthly_charges, 2))
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=default_total, step=10.0)

    st.markdown("---")

    # Predict Button
    predict_btn = st.button("Predict Churn Risk", type="primary", use_container_width=True)

    if predict_btn:
        # STEP 3 — Automated Feature Engineering Logic
        total_charges_per_tenure = 0.0 if tenure == 0 else total_charges / tenure
        
        service_cols = [
            phone_service, multiple_lines, online_security, 
            online_backup, device_protection, tech_support, 
            streaming_tv, streaming_movies
        ]
        service_count = sum(1 for s in service_cols if s == 'Yes')
        
        has_sec_or_support = 1 if (online_security == 'Yes' or tech_support == 'Yes') else 0
        is_high_risk_plan = 1 if (contract == 'Month-to-month' and payment_method == 'Electronic check') else 0

        # STEP 4 — Construct Single-Row DataFrame
        input_data = pd.DataFrame([{
            'gender': gender,
            'SeniorCitizen': senior_citizen,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
            'TotalChargesPerTenure': total_charges_per_tenure,
            'ServiceCount': service_count,
            'HasSecurityOrTechSupport': has_sec_or_support,
            'IsHighRiskPlan': is_high_risk_plan
        }])

        # Pass to Model Pipeline
        prob_churn = pipeline.predict_proba(input_data)[0, 1]
        pred_churn = int(prob_churn >= 0.5)

        # 4. Prediction Results
        st.subheader("4. Prediction Results")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric("Churn Probability", f"{prob_churn * 100:.2f}%")

        with res_col2:
            if pred_churn == 1:
                st.error("🚨 HIGH CHURN RISK")
                st.markdown(f"**Customer Churn Risk Level:** High ({prob_churn * 100:.1f}% defection probability)")
            else:
                st.success("✅ LOW CHURN RISK")
                st.markdown(f"**Customer Churn Risk Level:** Low ({prob_churn * 100:.1f}% defection probability)")

        # Calculate SHAP values for current customer
        x_trans = pipeline.preprocessor.transform(input_data)[0]
        feature_names = pipeline.preprocessor.get_feature_names_out()
        shap_values = compute_instance_shap(pipeline.model, x_trans)

        # Top 5 most influential features by absolute SHAP contribution
        abs_shap = np.abs(shap_values)
        top5_indices = np.argsort(abs_shap)[::-1][:5]

        # 5. Retention Recommendations
        st.subheader("5. Retention Recommendations")
        
        if pred_churn == 1:
            st.warning("Action Required: High risk of customer defection detected.")
            st.markdown("### Recommended Intervention Playbook:")
            
            recs = []
            if contract == "Month-to-month":
                recs.append("📌 **Contract Conversion Offer:** Month-to-month contracts are a major churn driver. Proactively offer a promotional discount or service credit to migrate this customer to a 1-Year annual contract.")
                
            if payment_method == "Electronic check":
                recs.append("📌 **Auto-Pay Migration Incentive:** Electronic check billing increases friction. Offer a billing credit for enrolling in Automatic Credit Card or Bank Transfer auto-pay.")
                
            if internet_service == "Fiber optic" and (online_security != "Yes" and tech_support != "Yes"):
                recs.append("📌 **Security & TechSupport Bundle:** Customer has high-speed fiber without protection. Bundle complimentary TechSupport or OnlineSecurity to increase account depth and protection.")
                
            if tenure <= 12:
                recs.append("📌 **Proactive Onboarding Engagement:** Customer is in their vulnerable first year of tenure. Assign a dedicated customer success check-in to ensure satisfaction.")
                
            if not recs:
                recs.append("📌 **Custom Loyalty Discount:** Offer a temporary monthly charge discount or complimentary speed upgrade to retain this account.")
                
            for rec in recs:
                st.write(rec)
        else:
            st.info("Customer appears stable with low risk of churn. Maintain standard service engagement and regular loyalty check-ins.")

        # 6. Why This Prediction? (SHAP Explainability)
        st.subheader("6. Why This Prediction?")
        st.markdown("Dynamic feature attribution breakdown for this individual customer:")

        # Build SHAP summary table for top 5 features
        shap_table_data = []
        for idx in top5_indices:
            raw_feat_name = feature_names[idx]
            display_name = FEATURE_NAME_MAP.get(raw_feat_name, raw_feat_name.replace('num__', '').replace('cat__', ''))
            shap_val = shap_values[idx]
            effect = "Increases churn risk" if shap_val > 0 else "Reduces churn risk"
            sign_str = f"+{shap_val:.3f}" if shap_val > 0 else f"{shap_val:.3f}"
            shap_table_data.append({
                "Feature": display_name,
                "Effect": effect,
                "SHAP Contribution": sign_str
            })

        shap_df = pd.DataFrame(shap_table_data)
        st.table(shap_df)

        # SHAP Horizontal Bar Visualization
        plot_names = [FEATURE_NAME_MAP.get(feature_names[i], feature_names[i].replace('num__', '').replace('cat__', '')) for i in top5_indices][::-1]
        plot_values = [shap_values[i] for i in top5_indices][::-1]
        plot_colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in plot_values]

        fig, ax = plt.subplots(figsize=(10, 3.5))
        bars = ax.barh(plot_names, plot_values, color=plot_colors, edgecolor='black', alpha=0.85, height=0.55)
        ax.axvline(0, color='gray', linestyle='--', lw=1.2)
        ax.set_xlabel("SHAP Value (Impact on Log-Odds of Churn)", fontsize=10, fontweight='bold')
        ax.set_title("Top 5 Driving Factors for This Prediction", fontsize=11, fontweight='bold')
        
        # Add value annotations on bars
        for bar, val in zip(bars, plot_values):
            x_pos = val + (0.01 if val >= 0 else -0.01)
            ha = 'left' if val >= 0 else 'right'
            ax.text(x_pos, bar.get_y() + bar.get_height()/2, f"{val:+.3f}", va='center', ha=ha, fontsize=9, fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig)

        st.caption("ℹ️ **How to read this chart:** **Positive SHAP values** (red bars) push the prediction toward churn. **Negative SHAP values** (green bars) push the prediction toward staying.")

    st.markdown("---")
    st.caption("Powered by ConnectTel AI Retention Engine | Pipeline Model: Tuned XGBoost (Scale Pos Weight: 2.768)")

if __name__ == "__main__":
    main()
