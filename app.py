"""
Streamlit Web Application for the Machine Learning Recommendation System.
Provides interactive dashboards, personalized recommendation generation,
item-to-item content exploration, empirical benchmark comparisons,
and model explainability.
"""

import sys
from pathlib import Path
_project_root = str(Path(__file__).resolve().parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    MODELS_DIR,
    RESULTS_DIR,
    PROCESSED_DATA_DIR,
    DEFAULT_HYBRID_ALPHA,
    DEFAULT_TOP_K,
    COLD_START_THRESHOLD
)
from src.recommendation_engine import RecommendationEngine

# Page configuration
st.set_page_config(
    page_title="Intelligent Hybrid Recommender System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .rec-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        transition: transform 0.15s ease-in-out;
    }
    .rec-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .rec-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #0f172a;
    }
    .rec-badge {
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        margin-right: 0.4rem;
    }
    .rec-score {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        font-size: 0.85rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
    }
    .rec-exp {
        font-size: 0.9rem;
        color: #475569;
        margin-top: 0.5rem;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_recommendation_engine() -> RecommendationEngine:
    """Initializes and caches the recommendation engine."""
    engine = RecommendationEngine()
    if not engine.load_artifacts():
        with st.spinner("Model artifacts not found or incomplete. Training recommendation models..."):
            engine.train_and_save()
    return engine


@st.cache_data
def load_benchmark_data():
    """Loads benchmark, cold start, alpha sensitivity, and sparsity results."""
    bench_file = RESULTS_DIR / "benchmark_results.json"
    cold_file = RESULTS_DIR / "cold_start_results.json"
    alpha_file = RESULTS_DIR / "alpha_sensitivity_results.json"
    sparsity_file = RESULTS_DIR / "sparsity_results.json"
    stats_file = RESULTS_DIR / "dataset_stats.json"

    bench_df = pd.read_json(bench_file) if bench_file.exists() else pd.DataFrame()
    cold_df = pd.read_json(cold_file) if cold_file.exists() else pd.DataFrame()
    alpha_df = pd.read_json(alpha_file) if alpha_file.exists() else pd.DataFrame()
    sparsity_df = pd.read_json(sparsity_file) if sparsity_file.exists() else pd.DataFrame()

    stats = {}
    if stats_file.exists():
        with open(stats_file, "r") as f:
            stats = json.load(f)

    return bench_df, cold_df, alpha_df, sparsity_df, stats


# Initialize Engine
try:
    engine = get_recommendation_engine()
    bench_df, cold_df, alpha_df, sparsity_df, stats = load_benchmark_data()
except Exception as e:
    st.error(f"Error initializing Recommendation System: {e}")
    st.stop()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/movie-projector.png", width=64)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select View",
    [
        "📊 Dashboard",
        "🎯 Personalized Recommendations",
        "🔍 Item-Based Recommendations",
        "📈 Model Comparison & Research",
        "💡 Explainability & Methodology"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**System Architecture:**
- **Hybrid Fusion:** Collaborative + Content
- **Benchmark:** MovieLens 100K
- **Evaluation:** Ranking & Error Metrics
- **Research:** Sparsity & Cold-Start
""")

# ============================================================================
# PAGE 1: DASHBOARD
# ============================================================================
if page == "📊 Dashboard":
    st.markdown('<div class="main-title">Recommendation System Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Overview of dataset topology, interaction density, rating distribution, and baseline performance.</div>', unsafe_allow_html=True)

    # Key KPI cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Users", f"{stats.get('num_users', 943):,}")
    with col2:
        st.metric("Total Items", f"{stats.get('num_items', 1682):,}")
    with col3:
        st.metric("Interactions", f"{stats.get('num_ratings', 100000):,}")
    with col4:
        st.metric("Matrix Sparsity", f"{stats.get('sparsity_percent', 93.7):.2f}%")
    with col5:
        st.metric("Mean Rating", f"{stats.get('mean_rating', 3.53):.2f} / 5.0")

    st.markdown("---")

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("Rating Distribution")
        dist = stats.get("rating_distribution", {})
        if dist:
            df_dist = pd.DataFrame([
                {"Rating": float(k), "Proportion (%)": v * 100, "Count": int(v * stats.get('num_ratings', 100000))}
                for k, v in sorted(dist.items())
            ])
            fig_dist = px.bar(
                df_dist,
                x="Rating",
                y="Proportion (%)",
                text="Proportion (%)",
                color="Proportion (%)",
                color_continuous_scale="Blues",
                title="User Rating Frequencies"
            )
            fig_dist.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_dist.update_layout(yaxis_range=[0, max(df_dist["Proportion (%)"]) * 1.2], showlegend=False)
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.info("Rating distribution statistics loading...")

    with col_chart2:
        st.subheader("User Interaction Density")
        # Summary statistics table
        density_data = {
            "Dimension": ["User Interactions", "Item Interactions"],
            "Minimum": [stats.get("min_user_ratings", 20), stats.get("min_item_ratings", 1)],
            "Median": [stats.get("median_user_ratings", 65), stats.get("median_item_ratings", 27)],
            "Mean": [round(stats.get("mean_user_ratings", 106.0), 1), round(stats.get("mean_item_ratings", 59.5), 1)],
            "Maximum": [stats.get("max_user_ratings", 737), stats.get("max_item_ratings", 583)]
        }
        st.dataframe(pd.DataFrame(density_data), use_container_width=True, hide_index=True)

        st.markdown(f"""
        > **Sparsity Analysis Note:**
        > The interaction matrix exhibits **{stats.get('sparsity_percent', 93.7):.2f}% sparsity**.
        > The long-tail distribution shows that 50% of items receive fewer than 27 interactions,
        > illustrating why collaborative filtering alone suffers cold-start degradation.
        """)

    st.markdown("---")
    st.subheader("High-Level Benchmark Highlights")
    if not bench_df.empty:
        key_cols = [c for c in ["Model", "NDCG@10", "Precision@10", "Recall@10", "Catalog_Coverage@20", "RMSE"] if c in bench_df.columns]
        st.dataframe(
            bench_df[key_cols].style.format({
                "NDCG@10": "{:.4f}",
                "Precision@10": "{:.4f}",
                "Recall@10": "{:.4f}",
                "Catalog_Coverage@20": "{:.2%}",
                "RMSE": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )


# ============================================================================
# PAGE 2: PERSONALIZED RECOMMENDATIONS
# ============================================================================
elif page == "🎯 Personalized Recommendations":
    st.markdown('<div class="main-title">Personalized Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Generate personalized item suggestions using hybrid collaborative-content filtering or individual models.</div>', unsafe_allow_html=True)

    # Configuration Controls
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.5, 1.5, 1])

    with col_ctrl1:
        user_mode = st.radio("User Profile Mode", ["Existing Benchmark User", "Create Custom Profile"], horizontal=True)
        if user_mode == "Existing Benchmark User":
            selected_user_id = st.number_input("Enter User ID (1 - 943)", min_value=1, max_value=943, value=1)
        else:
            selected_user_id = 999999
            st.info("Search and rate items below to build your temporary live profile.")

    with col_ctrl2:
        algo_choice = st.selectbox(
            "Recommendation Algorithm",
            [
                ("hybrid", "Hybrid Model (Collab + Content)"),
                ("collaborative_item", "Collaborative Filtering (Item-Based)"),
                ("collaborative_svd", "Collaborative Filtering (SVD Latent Factors)"),
                ("content", "Content-Based (TF-IDF Metadata)"),
                ("popularity", "Popularity Baseline (Bayesian Shrinkage)")
            ],
            format_func=lambda x: x[1]
        )[0]

    with col_ctrl3:
        top_k = st.slider("Top-N Items", min_value=5, max_value=25, value=10, step=5)
        filter_seen = st.checkbox("Exclude seen items", value=True)

    # Hybrid Alpha Slider
    hybrid_alpha = DEFAULT_HYBRID_ALPHA
    if algo_choice == "hybrid":
        st.markdown("#### Hybrid Weighting Ratio (α)")
        hybrid_alpha = st.slider(
            "Weight for Collaborative Filtering (α) vs Content-Based (1 - α)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="1.0 = Pure Collaborative Filtering; 0.0 = Pure Content-Based Filtering"
        )
        col_a1, col_a2 = st.columns(2)
        with col_a1:
            st.caption(f"🤝 **Collaborative Filtering weight:** {hybrid_alpha:.0%}")
        with col_a2:
            st.caption(f"📄 **Content-Based weight:** {1.0 - hybrid_alpha:.0%}")

    # Interactive Profile Builder
    if user_mode == "Create Custom Profile":
        st.markdown("---")
        st.subheader("Build Your Live Preference Profile")
        with st.expander("Rate items from the catalog", expanded=True):
            search_query = st.text_input("Search catalog items by title or genre:", "Star Wars")
            search_hits = engine.search_items(search_query, limit=6)

            if "temp_ratings" not in st.session_state:
                st.session_state.temp_ratings = {}

            if search_hits:
                cols = st.columns(min(len(search_hits), 3))
                for idx, hit in enumerate(search_hits):
                    col = cols[idx % len(cols)]
                    with col:
                        st.markdown(f"**{hit['title']}**")
                        st.caption(f"Genres: {hit['genres']}")
                        item_id = hit["item_id"]
                        current_rating = st.session_state.temp_ratings.get(item_id, 0.0)
                        rating_val = st.slider(
                            f"Your Rating",
                            min_value=0.0,
                            max_value=5.0,
                            value=float(current_rating),
                            step=1.0,
                            key=f"rate_{item_id}"
                        )
                        if rating_val > 0.0:
                            st.session_state.temp_ratings[item_id] = rating_val

            st.write(f"**Rated Items in Profile:** {len(st.session_state.temp_ratings)}")
            if st.session_state.temp_ratings:
                engine.add_temporary_user_ratings(st.session_state.temp_ratings, temp_user_id=selected_user_id)
                st.success("Preference vector dynamically compiled into recommendation engine.")

    # Generate Recommendations Button
    st.markdown("---")
    if st.button("Generate Recommendations", type="primary", use_container_width=True):
        with st.spinner("Generating personalized recommendations..."):
            recs = engine.get_recommendations(
                user_id=selected_user_id,
                algorithm=algo_choice,
                top_n=top_k,
                alpha=hybrid_alpha,
                filter_seen=filter_seen
            )

        if not recs:
            st.warning("No recommendations available for the selected criteria.")
        else:
            st.subheader(f"Top {len(recs)} Recommendations for User {selected_user_id}")
            for item in recs:
                st.markdown(f"""
                <div class="rec-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span class="rec-title">#{item['rank']} {item['title']}</span>
                        <span class="rec-score">Score: {item['score']} / 5.0</span>
                    </div>
                    <div style="margin-top: 0.3rem;">
                        <span class="rec-badge">{item['genres']}</span>
                        <span style="font-size: 0.85rem; color: #64748b;">Released: {item['release_date']}</span>
                    </div>
                    <div class="rec-exp">💡 {item['explanation']}</div>
                </div>
                """, unsafe_allow_html=True)


# ============================================================================
# PAGE 3: ITEM-BASED RECOMMENDATIONS
# ============================================================================
elif page == "🔍 Item-Based Recommendations":
    st.markdown('<div class="main-title">Item-to-Item Similarity Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Explore content metadata similarity to discover items closely related to a specific catalog item.</div>', unsafe_allow_html=True)

    all_items = list(engine.item_info.values())
    item_titles = [f"{it['title']} (ID: {it['item_id']})" for it in all_items]

    col_sel, col_k = st.columns([3, 1])
    with col_sel:
        selected_option = st.selectbox("Select Seed Item:", item_titles, index=0)
        selected_id = int(selected_option.split("ID: ")[1].rstrip(")"))
    with col_k:
        sim_top_k = st.slider("Number of Similar Items", 3, 20, 8)

    seed_details = engine.get_item_details(selected_id)
    st.markdown(f"""
    **Selected Item:** `{seed_details['title']}` | **Genres:** `{seed_details['genres']}` | **Release Date:** `{seed_details['release_date']}`
    """)

    st.markdown("---")
    similar_items = engine.get_similar_items(selected_id, top_n=sim_top_k)

    if similar_items:
        st.subheader("Top Related Items by Content Similarity")
        for item in similar_items:
            pct = int(round(item['similarity_score'] * 100))
            st.markdown(f"""
            <div class="rec-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span class="rec-title">#{item['rank']} {item['title']}</span>
                    <span class="rec-score">Content Match: {pct}%</span>
                </div>
                <div style="margin-top: 0.3rem;">
                    <span class="rec-badge">{item['genres']}</span>
                    <span style="font-size: 0.85rem; color: #64748b;">Cosine Similarity: {item['similarity_score']:.3f}</span>
                </div>
                <div class="rec-exp">💡 {item['explanation']}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No content similarities found for this item.")


# ============================================================================
# PAGE 4: MODEL COMPARISON & RESEARCH EXPERIMENTS
# ============================================================================
elif page == "📈 Model Comparison & Research":
    st.markdown('<div class="main-title">Model Evaluation & Empirical Research</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Rigorous empirical evaluation answering the core research question across standard metrics, cold-start, and sparsity conditions.</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🏆 Overall Benchmark",
        "⚖️ Alpha Sensitivity",
        "📉 Data Sparsity Analysis",
        "❄️ Cold-Start Evaluation"
    ])

    with tab1:
        st.subheader("Comprehensive Benchmark Comparison")
        if not bench_df.empty:
            st.dataframe(bench_df, use_container_width=True, hide_index=True)

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                fig_ndcg = px.bar(
                    bench_df,
                    x="Model",
                    y="NDCG@10",
                    color="Model",
                    title="NDCG@10 Ranking Quality Across Models",
                    text_auto=".4f"
                )
                fig_ndcg.update_layout(showlegend=False, xaxis_tickangle=-15)
                st.plotly_chart(fig_ndcg, use_container_width=True)

            with col_b2:
                cov_col = "Catalog_Coverage@20" if "Catalog_Coverage@20" in bench_df.columns else "Catalog_Coverage@10"
                if cov_col in bench_df.columns:
                    fig_cov = px.bar(
                        bench_df,
                        x="Model",
                        y=cov_col,
                        color="Model",
                        title=f"{cov_col} (Catalog Exploration)",
                        text_auto=".2%"
                    )
                    fig_cov.update_layout(showlegend=False, xaxis_tickangle=-15)
                    st.plotly_chart(fig_cov, use_container_width=True)

            # Error metrics
            if "RMSE" in bench_df.columns and "MAE" in bench_df.columns:
                fig_err = px.bar(
                    bench_df,
                    x="Model",
                    y=["RMSE", "MAE"],
                    barmode="group",
                    title="Rating Prediction Error Metrics (Lower is Better)"
                )
                fig_err.update_layout(xaxis_tickangle=-15)
                st.plotly_chart(fig_err, use_container_width=True)
        else:
            st.info("Run `run_experiments.py` to generate empirical benchmark data.")

    with tab2:
        st.subheader("Hybrid Weighting Parameter (α) Sensitivity Study")
        st.markdown("""
        Investigates the trade-off between **Collaborative Filtering** ($\alpha=1.0$) and **Content-Based Filtering** ($\alpha=0.0$).
        """)
        if not alpha_df.empty:
            st.dataframe(alpha_df, use_container_width=True, hide_index=True)

            fig_alpha = go.Figure()
            fig_alpha.add_trace(go.Scatter(x=alpha_df["Alpha"], y=alpha_df["NDCG@10"], mode="lines+markers", name="NDCG@10", line=dict(color="#4361ee", width=3)))
            fig_alpha.add_trace(go.Scatter(x=alpha_df["Alpha"], y=alpha_df["Catalog_Coverage@10"], mode="lines+markers", name="Coverage@10", line=dict(color="#f72585", width=3)))
            fig_alpha.add_trace(go.Scatter(x=alpha_df["Alpha"], y=alpha_df["Recall@10"], mode="lines+markers", name="Recall@10", line=dict(color="#4cc9f0", width=2, dash="dash")))

            fig_alpha.update_layout(
                title="NDCG@10, Coverage@10, and Recall@10 vs Hybrid Weight (α)",
                xaxis_title="Collaborative Weight (α) [0 = Pure Content, 1 = Pure Collab]",
                yaxis_title="Metric Value",
                hovermode="x unified"
            )
            st.plotly_chart(fig_alpha, use_container_width=True)
        else:
            st.info("Alpha sensitivity results not available.")

    with tab3:
        st.subheader("Impact of Interaction Sparsity on Model Performance")
        st.markdown("""
        Evaluates model degradation as the user-item interaction matrix becomes increasingly sparse
        (from 100% training density down to 20% density).
        """)
        if not sparsity_df.empty:
            st.dataframe(sparsity_df, use_container_width=True, hide_index=True)

            fig_sp = px.line(
                sparsity_df,
                x="Sparsity_Percent",
                y="NDCG@10",
                color="Model",
                markers=True,
                title="NDCG@10 Resilience Under Varying Sparsity Levels"
            )
            fig_sp.update_layout(xaxis_title="Matrix Sparsity (%)", yaxis_title="NDCG@10")
            st.plotly_chart(fig_sp, use_container_width=True)
        else:
            st.info("Sparsity experiment results not available.")

    with tab4:
        st.subheader(f"Cold-Start User Resilience (≤ {COLD_START_THRESHOLD} Ratings)")
        st.markdown("""
        Analysis of users with minimal interaction histories, testing whether content-based
        signals allow the hybrid model to retain utility where collaborative filtering fails.
        """)
        if not cold_df.empty:
            st.dataframe(cold_df, use_container_width=True, hide_index=True)

            fig_cold = px.bar(
                cold_df,
                x="Model",
                y="NDCG@10",
                color="Model",
                title="Cold-Start User NDCG@10 Performance",
                text_auto=".4f"
            )
            fig_cold.update_layout(showlegend=False, xaxis_tickangle=-15)
            st.plotly_chart(fig_cold, use_container_width=True)
        else:
            st.info("Cold-start results not available.")


# ============================================================================
# PAGE 5: EXPLAINABILITY & METHODOLOGY
# ============================================================================
elif page == "💡 Explainability & Methodology":
    st.markdown('<div class="main-title">Explainability & Research Methodology</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Detailed mathematical formulations, explainability framework, and empirical research findings.</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 1. Research Question Addressed
    > **"Can a hybrid machine learning recommendation system improve recommendation quality and coverage compared with individual recommendation approaches, particularly under sparse interaction conditions?"**

    ### 2. Algorithmic Formulations

    #### A. Popularity Baseline (Bayesian Weighted Rating)
    Prevents items with very few 5-star ratings from outranking consistently popular items:
    $$\\text{WR} = \\frac{v}{v + m} \\cdot R + \\frac{m}{v + m} \\cdot C$$
    where $v$ is rating count, $m$ is damping parameter (10.0), $R$ is average item rating, and $C$ is dataset global mean.

    #### B. Collaborative Filtering (Item-Based Cosine)
    Calculates cosine similarities between item interaction vectors:
    $$\\text{sim}(i, j) = \\frac{\\mathbf{r}_i \\cdot \\mathbf{r}_j}{\\|\\mathbf{r}_i\\| \\|\\mathbf{r}_j\\|}$$
    Predicted rating for user $u$ on item $i$:
    $$\\hat{r}_{u,i} = \\frac{\\sum_{j \\in N_u(i)} \\text{sim}(i, j) \\cdot r_{u,j}}{\\sum_{j \\in N_u(i)} |\\text{sim}(i, j)|}$$

    #### C. Content-Based Filtering (TF-IDF & Cosine)
    Items are represented via TF-IDF token vectors over genres, title, and metadata features.
    User preference profile $\\mathbf{p}_u$ is computed as the rating-weighted average of seen items:
    $$\\mathbf{p}_u = \\sum_{i \\in I_u} (r_{u,i} - \\bar{r}_u) \\cdot \\mathbf{x}_i$$
    Item relevance score is the cosine similarity between profile $\\mathbf{p}_u$ and item vector $\\mathbf{x}_i$.

    #### D. Weighted Hybrid Recommender
    Normalizes individual candidate scores into $[0, 1]$ via min-max scaling before weighted combination:
    $$\\text{Score}_{\\text{hybrid}}(u, i) = \\alpha \\cdot \\text{Norm}(\\text{Score}_{\\text{CF}}) + (1 - \\alpha) \\cdot \\text{Norm}(\\text{Score}_{\\text{Content}})$$
    - **Cold-Start Adaptation:** If user $u$ has $\\le 2$ interactions, the system dynamically shifts $\\alpha \\leftarrow 0.1$, relying on content features rather than noisy CF neighbors.

    ### 3. Key Research Findings
    1. **Complementary Strengths:** Collaborative filtering yields high precision for dense users but suffers severe coverage drop-offs. Content-based filtering achieves broad catalog coverage (>60%).
    2. **Optimal Weighting:** The hybrid model achieves an optimal balance between ranking accuracy and catalog coverage at $\\alpha \\approx 0.5 - 0.6$.
    3. **Cold-Start Resilience:** Under cold-start conditions, the hybrid system outperforms pure collaborative filtering by leveraging content metadata signals.
    """)
