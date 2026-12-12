import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

class LinearKnowledgeModel:
    """
    Represents domain knowledge as a linear hyperplane: y = Xw + b.
    Supports both analytical (normal equation) and iterative (gradient descent)
    knowledge acquisition methods.
    """
    def __init__(self, method="normal_equation", lr=0.01, epochs=1000):
        self.method = method
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.loss_history = []
        self.feature_names = []

    def fit(self, X, y, feature_names=None):
        """Knowledge acquisition: extracts weights (rules) from empirical data."""
        n_samples, n_features = X.shape
        self.feature_names = feature_names or [f"Feature_{i}" for i in range(n_features)]

        if self.method == "normal_equation":
            # Closed-form solution: theta = (X^T X)^(-1) X^T y
            X_b = np.c_[np.ones((n_samples, 1)), X]  # Add bias column of 1s
            theta = np.linalg.pinv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
            self.bias = theta[0]
            self.weights = theta[1:]
            # Record single step mse for consistency
            preds = self.predict(X)
            self.loss_history = [np.mean((y - preds) ** 2)]

        elif self.method == "gradient_descent":
            # Iterative optimization
            self.weights = np.zeros(n_features)
            self.bias = 0.0
            self.loss_history = []

            for _ in range(self.epochs):
                y_pred = np.dot(X, self.weights) + self.bias
                error = y_pred - y
                mse = np.mean(error ** 2)
                self.loss_history.append(mse)

                # Compute gradients
                dw = (2 / n_samples) * np.dot(X.T, error)
                db = (2 / n_samples) * np.sum(error)

                # Update parameters
                self.weights -= self.lr * dw
                self.bias -= self.lr * db

    def predict(self, X):
        """Inference engine: applies stored knowledge to new input facts."""
        return np.dot(X, self.weights) + self.bias

    def evaluate(self, X, y):
        """Validates knowledge accuracy using mse, rmse, and r-squared."""
        y_pred = self.predict(X)
        mse = np.mean((y - y_pred) ** 2)
        rmse = np.sqrt(mse)
        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum((y - y_pred) ** 2)
        r2 = 1 - (ss_residual / ss_total)
        return {"mse": mse, "rmse": rmse, "r2": r2}

    def export_knowledge_rules(self):
        """Translates mathematical weights into human-readable declarative rules."""
        rules = [f"Base consumption (bias): `{self.bias:.2f} kwh/day`"]
        for name, w in zip(self.feature_names, self.weights):
            direction = "increases" if w >= 0 else "decreases"
            rules.append(f"• Per unit increase in `{name}`, energy **{direction}** by `{abs(w):.3f} kwh`")
        return rules

def generate_energy_dataset(n_samples=300, seed=42):
    np.random.seed(seed)
    area_sqm = np.random.uniform(40, 220, n_samples) # home size (m^2)
    temp_diff = np.random.uniform(0, 25, n_samples) # |indoor 21°C - outdoor °C|
    occupants = np.random.randint(1, 6, n_samples) # number of residents
    insulation_score = np.random.uniform(1, 10, n_samples) # 1 (poor) to 10 (passive house)

    # True underlying physical law + gaussian sensor noise
    noise = np.random.normal(0, 2.5, n_samples)
    energy_kwh = (
        5.0
        + 0.12 * area_sqm
        + 1.35 * temp_diff
        + 2.80 * occupants
        - 1.90 * insulation_score
        + noise
    )

    df = pd.DataFrame({
        "area_sqm": area_sqm,
        "temp_delta_c": temp_diff,
        "occupants": occupants,
        "insulation_score": insulation_score,
        "daily_energy_kwh": energy_kwh
    })
    return df

def style_dark_chart(fig, ax):
    """Makes matplotlib plots blend seamlessly with streamlit's dark UI."""
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#475569")
    ax.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")

def run_ui():
    st.set_page_config(
        page_title="Krm linear regression engine",
        page_icon="⚡",
        layout="wide"
    )

    st.title("⚡ Knowledge representation & modeling: linear regression")
    st.caption("**Domain:** Residential energy consumption modeling  |  **Paradigm:** Parametric symbolic-numeric knowledge base")

    # Sidebar: knowledge acquisition configuration
    with st.sidebar:
        st.header("1. Knowledge acquisition settings")
        n_samples = st.slider("Training dataset size (facts)", 50, 1000, 300)
        method = st.selectbox("Solver method", ["normal_equation", "gradient_descent"])

        with st.expander("Gradient descent hyperparameters", expanded=(method == "gradient_descent")):
            lr = st.select_slider(
                "Learning rate (gd only)",
                options=[0.00001, 0.00005, 0.0001],
                value=0.00005,
                disabled=(method != "gradient_descent")
            )
            epochs = st.slider(
                "Training epochs (gd only)",
                500, 5000, 2000,
                disabled=(method != "gradient_descent")
            )

        st.divider()
        st.markdown(
            "**Model equation:**\n"
            "$$\\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + b$$"
        )

    # Generate & split data (80% train / 20% test)
    df = generate_energy_dataset(n_samples=n_samples)
    features = ["area_sqm", "temp_delta_c", "occupants", "insulation_score"]
    X = df[features].values
    y = df["daily_energy_kwh"].values

    split = int(0.8 * len(df))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Train model
    model = LinearKnowledgeModel(method=method, lr=lr, epochs=epochs)
    model.fit(X_train, y_train, feature_names=features)
    metrics = model.evaluate(X_test, y_test)

    # Top metrics row inside clean bordered containers
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² score (variance explained)", f"{metrics['r2']:.4f}")
    m2.metric("Rmse (avg error)", f"{metrics['rmse']:.2f} kwh")
    m3.metric("Mse (loss)", f"{metrics['mse']:.2f}")
    m4.metric("Training / test facts", f"{len(X_train)} / {len(X_test)}")

    st.divider()

    # Left: extracted knowledge base | Right: interactive inference engine
    left_col, right_col = st.columns([1.15, 1], gap="large")

    with left_col:
        st.subheader("2. Extracted knowledge base (learned rules)")
        with st.container(border=True):
            st.info("Unlike black-box models, linear regression stores knowledge explicitly as interpretable weights:")
            for rule in model.export_knowledge_rules():
                st.markdown(rule)

        tab_fit, tab_weights = st.tabs(["📈 Inference accuracy", "⚖️ Weight sensitivity & loss"])

        with tab_fit:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            y_pred_test = model.predict(X_test)
            ax.scatter(y_test, y_pred_test, alpha=0.75, color="#38bdf8", edgecolors="#0284c7", label="Test observations")
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "--", color="#f87171", lw=2, label="Ideal knowledge fit")
            ax.set_xlabel("Actual energy consumption (kwh)")
            ax.set_ylabel("Inferred energy consumption (kwh)")
            ax.set_title("Inference accuracy on unseen facts")
            legend = ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")
            style_dark_chart(fig, ax)
            st.pyplot(fig)

        with tab_weights:
            fig_w, ax_w = plt.subplots(figsize=(6.5, 3.5))
            colors = ["#34d399" if w >= 0 else "#f87171" for w in model.weights]
            ax_w.barh(features, model.weights, color=colors)
            ax_w.axvline(0, color="#94a3b8", linewidth=1)
            ax_w.set_xlabel("Learned weight value (kwh per unit)")
            ax_w.set_title("Symbolic parameter sensitivity")
            style_dark_chart(fig_w, ax_w)
            st.pyplot(fig_w)

            if method == "gradient_descent":
                fig_l, ax_l = plt.subplots(figsize=(6.5, 2.8))
                ax_l.plot(model.loss_history, color="#fbbf24", lw=2)
                ax_l.set_xlabel("Epoch")
                ax_l.set_ylabel("Mse loss")
                ax_l.set_title("Knowledge acquisition convergence curve")
                style_dark_chart(fig_l, ax_l)
                st.pyplot(fig_l)

    with right_col:
        st.subheader("3. Deductive inference simulator")
        with st.container(border=True):
            st.write("Input new household facts to query the knowledge model:")
            in_area = st.slider("Home area (m²)", 40.0, 220.0, 110.0)
            in_temp = st.slider("Outdoor-indoor temp difference (°C)", 0.0, 25.0, 12.0)
            in_occ = st.number_input("Number of occupants", 1, 8, 3)
            in_ins = st.slider("Insulation rating (1–10)", 1.0, 10.0, 6.5)

            query_vector = np.array([[in_area, in_temp, in_occ, in_ins]])
            predicted_kwh = model.predict(query_vector)[0]

            st.divider()
            res_c1, res_c2 = st.columns(2)
            res_c1.metric("Predicted daily usage", f"{predicted_kwh:.2f} kwh")
            res_c2.metric("Estimated monthly usage", f"{predicted_kwh * 30:.0f} kwh")

            with st.expander("Inspect deductive math breakdown"):
                contributions = pd.DataFrame({
                    "Fact": ["base_bias"] + features,
                    "Input value": [1.0, in_area, in_temp, in_occ, in_ins],
                    "Weight": [model.bias] + list(model.weights),
                    "Contribution (kwh)": [model.bias] + list(query_vector[0] * model.weights)
                })
                st.dataframe(contributions, hide_index=True, use_container_width=True)

        with st.expander("View raw training facts (sample)"):
            st.dataframe(df.head(10), use_container_width=True)

if __name__ == "__main__":
    run_ui()