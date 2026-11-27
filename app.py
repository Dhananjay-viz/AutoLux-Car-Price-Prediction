import os
from datetime import datetime

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AutoLux | Car Price Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

def load_css():
    css_path = "static/css/style.css"

    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css()


# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

DATA_FILE = "car_price_practice_dataset.csv"
MODEL_FILE = "car_price_model.pkl"
TARGET = "Price_Lakh"


# --------------------------------------------------
# LOAD DATASET AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


if not os.path.exists(DATA_FILE):
    st.error(
        f"Dataset not found: {DATA_FILE}. "
        "Place the CSV file in your project folder."
    )
    st.stop()


if not os.path.exists(MODEL_FILE):
    st.error(
        "Trained model not found. Please run "
        "`python train_model.py` first."
    )
    st.stop()


try:
    df = load_data()
    model = load_model()
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


if TARGET not in df.columns:
    st.error(f"Target column '{TARGET}' was not found in the dataset.")
    st.stop()


if df.empty:
    st.error("Your dataset is empty.")
    st.stop()


FEATURES = [column for column in df.columns if column != TARGET]


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# --------------------------------------------------
# REUSABLE UI FUNCTIONS
# --------------------------------------------------

def section_heading(title, subtitle=None):
    st.markdown(
        f"""
        <div class="section-heading">
            <h2>{title}</h2>
            <p>{subtitle or ""}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def format_price(value):
    return f"₹ {value:,.2f} Lakh"


def show_footer():
    st.markdown(
        """
        <div class="app-footer">
            AUTOLUX · CAR PRICE INTELLIGENCE
            <br>
            <span>Machine Learning Powered Vehicle Valuation</span>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------


# SIDEBAR NAVIGATION

with st.sidebar:

    st.markdown(
        """
        <div class="brand-area">
            <div class="brand-icon">A</div>
            <div>
                <div class="brand-name">AUTOLUX</div>
                <div class="brand-subtitle">CAR INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### MAIN MENU")

    page = st.radio(
        "Navigation",
        options=[
            "Home",
            "Dashboard",
            "Predict Price",
            "Prediction History",
            "Vehicle Inventory",
            "About Project"
        ],
        index=0,
        key="main_navigation",
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.success("Prediction System Online")

    st.caption("RANDOM FOREST MODEL | VERSION 1.0")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        """
        <div class="hero-section">
            <div class="hero-content">
                <div class="hero-tag">INTELLIGENT VEHICLE VALUATION</div>
                <h1>Discover Your Car's<br>
                <span>True Value.</span></h1>
                <p>
                    Smart vehicle price estimation powered by
                    machine learning. Explore vehicle insights
                    and get an estimated price in seconds.
                </p>
                <div class="hero-bottom">
                    <span class="hero-line"></span>
                    <span>PRECISION · INSIGHT · INTELLIGENCE</span>
                </div>
            </div>
            <div class="hero-number">01</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    section_heading(
        "Platform Overview",
        "A smarter way to understand vehicle prices."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TOTAL VEHICLES",
            f"{len(df):,}",
            "Records in your dataset"
        )

    with c2:
        metric_card(
            "AVERAGE PRICE",
            format_price(df[TARGET].mean()),
            "Dataset average"
        )

    with c3:
        metric_card(
            "PRICE RANGE",
            f"{format_price(df[TARGET].min())} – "
            f"{format_price(df[TARGET].max())}",
            "Minimum to maximum"
        )

    st.write("")

    section_heading(
        "Explore AutoLux",
        "Choose a service to continue."
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">↗</div>
                <h3>Vehicle Insights</h3>
                <p>Explore price distributions, statistics,
                and relationships between vehicle features.</p>
                <div class="feature-caption">DATA ANALYTICS</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">⌕</div>
                <h3>Smart Price Estimator</h3>
                <p>Enter vehicle specifications and get
                a machine-learning based price estimate.</p>
                <div class="feature-caption">AI PREDICTION</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

elif page == "Dashboard":

    section_heading(
        "Vehicle Intelligence",
        "Dataset statistics and car price analysis."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL CARS", f"{len(df):,}", "Dataset records")

    with c2:
        metric_card(
            "AVERAGE PRICE",
            format_price(df[TARGET].mean()),
            "Average vehicle value"
        )

    with c3:
        metric_card(
            "HIGHEST PRICE",
            format_price(df[TARGET].max()),
            "Maximum dataset price"
        )

    with c4:
        metric_card(
            "LOWEST PRICE",
            format_price(df[TARGET].min()),
            "Minimum dataset price"
        )

    st.write("")
    section_heading(
        "Price Distribution",
        "Understand how vehicle prices are distributed."
    )

    fig = px.histogram(
        df,
        x=TARGET,
        nbins=30,
        title="Vehicle Price Distribution",
        labels={TARGET: "Price (Lakh)"},
        color_discrete_sequence=["#2684ff"]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dce7f5",
        title_font_size=18,
        margin=dict(l=20, r=20, t=55, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    numeric = df.select_dtypes(include="number")

    if TARGET in numeric.columns and len(numeric.columns) > 1:

        section_heading(
            "Feature Correlation",
            "Explore relationships between numeric features and price."
        )

        corr = (
            numeric.corr()[TARGET]
            .drop(TARGET)
            .dropna()
            .sort_values()
        )

        if not corr.empty:

            corr_df = (
                corr.rename("Correlation")
                .reset_index()
                .rename(columns={"index": "Feature"})
            )

            fig2 = px.bar(
                corr_df,
                x="Correlation",
                y="Feature",
                orientation="h",
                title="Correlation with Vehicle Price",
                color="Correlation",
                color_continuous_scale="Blues"
            )

            fig2.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce7f5",
                margin=dict(l=20, r=20, t=55, b=20)
            )

            st.plotly_chart(fig2, use_container_width=True)


# --------------------------------------------------
# PREDICT PRICE PAGE
# --------------------------------------------------

elif page == "Predict Price":

    section_heading(
        "Smart Price Estimator",
        "Enter vehicle specifications to estimate its price."
    )

    st.markdown(
        """
        <div class="prediction-banner">
            <div>
                <div class="banner-label">AUTOLUX PREDICTION ENGINE</div>
                <h3>Find the estimated value of your vehicle.</h3>
                <p>Complete the vehicle details below.</p>
            </div>
            <div class="banner-symbol">₹</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    form_values = {}

    with st.form("prediction_form"):

        st.markdown("### Vehicle Specifications")
        st.caption("Fill in all available vehicle details.")

        cols = st.columns(2)

        for i, feature in enumerate(FEATURES):

            series = df[feature]

            with cols[i % 2]:

                if pd.api.types.is_numeric_dtype(series):

                    clean_series = series.dropna()

                    if not clean_series.empty:

                        median = float(clean_series.median())
                        low = float(clean_series.min())
                        high = float(clean_series.max())

                        if low == high:
                            high = low + 1.0

                        form_values[feature] = st.number_input(
                            feature,
                            value=median,
                            min_value=low,
                            max_value=high,
                            key=f"input_{feature}"
                        )

                    else:

                        form_values[feature] = st.number_input(
                            feature,
                            value=0.0,
                            key=f"input_{feature}"
                        )

                else:

                    options = sorted(
                        series.dropna().astype(str).unique().tolist()
                    )

                    if not options:
                        options = ["Unknown"]

                    form_values[feature] = st.selectbox(
                        feature,
                        options,
                        key=f"input_{feature}"
                    )

        st.markdown("---")

        submitted = st.form_submit_button(
            "✦  ESTIMATE VEHICLE PRICE",
            use_container_width=True
        )

    if submitted:

        try:

            sample = pd.DataFrame(
                [form_values],
                columns=FEATURES
            )

            price = float(model.predict(sample)[0])

            st.session_state.history.append(
                {
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Predicted Price (Lakh)": round(price, 2),
                    **form_values
                }
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">ESTIMATED VEHICLE VALUE</div>
                    <div class="result-price">₹ {price:,.2f}</div>
                    <div class="result-unit">LAKH</div>
                    <div class="result-divider"></div>
                    <div class="result-note">
                        Your machine-learning based price estimate
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.info(
                "This is an estimated value based on your dataset "
                "and trained model. Actual market prices may differ."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# --------------------------------------------------
# PREDICTION HISTORY PAGE
# --------------------------------------------------

elif page == "Prediction History":

    section_heading(
        "Prediction Records",
        "Review estimates generated during this session."
    )

    if st.session_state.history:

        history = pd.DataFrame(st.session_state.history)

        st.markdown(
            f"""
            <div class="history-summary">
                <span>TOTAL PREDICTIONS</span>
                <strong>{len(history)}</strong>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        c1, c2 = st.columns(2)

        with c1:
            st.download_button(
                "⬇ Download History CSV",
                history.to_csv(index=False),
                file_name="prediction_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        with c2:
            if st.button(
                "Clear Session History",
                use_container_width=True
            ):
                st.session_state.history = []
                st.rerun()

    else:

        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">⌕</div>
                <h3>No predictions yet</h3>
                <p>Your vehicle price estimates will appear here.</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# VEHICLE INVENTORY PAGE
# --------------------------------------------------

elif page == "Vehicle Inventory":

    section_heading(
        "Vehicle Inventory",
        "Explore the records available in your dataset."
    )

    c1, c2 = st.columns(2)

    with c1:
        search = st.text_input(
            "Search vehicle records",
            placeholder="Enter a keyword..."
        )

    with c2:
        sort_order = st.selectbox(
            "Sort by price",
            [
                "Default order",
                "Price: Low to High",
                "Price: High to Low"
            ]
        )

    filtered_df = df.copy()

    if search.strip():

        mask = filtered_df.astype(str).apply(
            lambda column: column.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        filtered_df = filtered_df[mask]

    if sort_order == "Price: Low to High":
        filtered_df = filtered_df.sort_values(TARGET)

    elif sort_order == "Price: High to Low":
        filtered_df = filtered_df.sort_values(
            TARGET,
            ascending=False
        )

    st.caption(f"Showing {len(filtered_df):,} vehicle records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Vehicle Dataset",
        filtered_df.to_csv(index=False),
        file_name="car_dataset.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About Project":

    section_heading(
        "About AutoLux",
        "Technology behind intelligent vehicle price estimation."
    )

    st.markdown(
        """
        <div class="about-card">
            <div class="about-eyebrow">PROJECT OVERVIEW</div>
            <h2>Automotive Intelligence.<br>
            <span>Powered by Machine Learning.</span></h2>
            <p>
                AutoLux is a Car Price Prediction System that uses
                a trained Random Forest Regression model to estimate
                vehicle prices from the specifications in the dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    section_heading(
        "Technology Stack",
        "Tools and technologies used in this project."
    )

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        metric_card("LANGUAGE", "Python", "Programming")

    with tech2:
        metric_card("DATA ANALYSIS", "Pandas", "Data processing")

    with tech3:
        metric_card("ML MODEL", "Random Forest", "Regression")

    with tech4:
        metric_card("FRONTEND", "Streamlit", "Web application")

    st.write("")

    st.markdown(
        """
        <div class="disclaimer-card">
            <strong>IMPORTANT NOTE</strong>
            <p>
                Predictions are estimates generated by a machine-learning
                model. They are not guaranteed selling prices or professional
                vehicle valuations.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

show_footer()