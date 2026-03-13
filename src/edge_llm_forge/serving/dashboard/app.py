"""Streamlit dashboard for Edge LLM Forge."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Edge LLM Forge",
    page_icon="🔧",
    layout="wide",
)

st.title("🔧 Edge LLM Forge Dashboard")
st.markdown(
    "Privacy-safe dataset curation, small LLM fine-tuning, and edge-deployment evaluation."
)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Select Page",
    ["Overview", "Models", "Evaluation", "Data Pipeline", "Training"],
)

# --- Overview Page ---
if page == "Overview":
    st.header("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Registered Models", "0", help="Total models in registry")

    with col2:
        st.metric("Datasets", "0", help="Total datasets processed")

    with col3:
        st.metric("Eval Reports", "0", help="Total evaluation reports")

    st.divider()

    st.info(
        "👋 Welcome to Edge LLM Forge! Use the CLI or API to get started:\n\n"
        "```bash\n"
        "forge --help\n"
        "forge train --config configs/models/qwen2_05b.yaml\n"
        "forge eval output/models/qwen2_05b\n"
        "```"
    )

    st.subheader("Quick Links")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Data Pipeline**")
        st.markdown("- Privacy-safe PII detection & anonymization")
        st.markdown("- Instruction dataset builder")
        st.markdown("- Preference pair generation")
        st.markdown("- Synthetic domain data")

    with col2:
        st.markdown("**Model Operations**")
        st.markdown("- LoRA fine-tuning for small LLMs")
        st.markdown("- Edge-optimized evaluation suite")
        st.markdown("- Model registry with quality gates")
        st.markdown("- A/B testing & comparison")

# --- Models Page ---
elif page == "Models":
    st.header("Model Registry")

    st.write("No models registered yet. Train a model to get started.")

    with st.expander("ℹ️ About the Model Registry"):
        st.markdown(
            """
            The model registry manages trained models with quality gates:

            - **Max Latency**: 500ms (edge-device constraint)
            - **Max Memory**: 1024MB (mobile deployment)
            - **Min Safety Score**: 0.8 (toxicity threshold)
            - **Min Golden Set ROUGE**: 0.3 (quality baseline)

            Models that pass all gates are automatically registered.
            """
        )

    st.divider()

    st.subheader("Register New Model")
    with st.form("register_model"):
        model_path = st.text_input("Model Path", placeholder="output/models/qwen2_05b")
        model_name = st.text_input("Model Name", placeholder="qwen2-05b-automotive")
        model_version = st.text_input("Model Version", placeholder="v1.0")

        submit = st.form_submit_button("Register Model")
        if submit:
            if model_path and model_name and model_version:
                st.success(
                    f"Model '{model_name}' version '{model_version}' "
                    f"would be registered (feature not yet implemented)"
                )
            else:
                st.error("Please fill in all fields")

# --- Evaluation Page ---
elif page == "Evaluation":
    st.header("Evaluation Reports")

    st.write("No evaluation reports yet. Run `forge eval` to generate reports.")

    with st.expander("ℹ️ About Evaluation Metrics"):
        st.markdown(
            """
            The evaluation suite measures:

            **Performance Metrics**
            - Latency (p50, p95, p99)
            - Memory footprint (peak, average)
            - Throughput (tokens/sec)

            **Quality Metrics**
            - ROUGE scores vs. golden set
            - BERTScore semantic similarity
            - Hallucination detection (NLI)

            **Safety Metrics**
            - Toxicity detection
            - PII leakage checks
            - Drift detection
            """
        )

    st.divider()

    st.subheader("Run New Evaluation")
    with st.form("run_eval"):
        eval_model = st.text_input("Model Path", placeholder="output/models/qwen2_05b")
        eval_config = st.text_input(
            "Config Path", value="configs/evaluation/edge_bench.yaml"
        )

        submit = st.form_submit_button("Run Evaluation")
        if submit:
            if eval_model:
                st.info(
                    f"Evaluation would be queued for model: {eval_model} "
                    f"(feature not yet implemented)"
                )
            else:
                st.error("Please provide model path")

# --- Data Pipeline Page ---
elif page == "Data Pipeline":
    st.header("Data Pipeline")

    tab1, tab2, tab3 = st.tabs(["Ingestion", "Dataset Builder", "Status"])

    with tab1:
        st.subheader("Privacy-Safe Data Ingestion")

        with st.form("ingest_data"):
            config_path = st.text_input(
                "Config Path", value="configs/data/automotive.yaml"
            )
            st.markdown("**Privacy Settings**")
            col1, col2 = st.columns(2)
            with col1:
                entity_types = st.multiselect(
                    "Entity Types",
                    ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION"],
                    default=["PERSON", "EMAIL_ADDRESS"],
                )
            with col2:
                strategy = st.selectbox("Strategy", ["hash", "replace", "redact"])

            submit = st.form_submit_button("Start Ingestion")
            if submit:
                st.success("Data ingestion would start (feature not yet implemented)")

    with tab2:
        st.subheader("Build Datasets")

        with st.form("build_dataset"):
            format_type = st.selectbox(
                "Instruction Format", ["alpaca", "chatml", "vicuna"]
            )
            domains = st.multiselect(
                "Domains",
                ["navigation", "climate", "media", "vehicle_status"],
                default=["navigation"],
            )
            samples = st.number_input("Samples per Domain", min_value=10, value=200)

            submit = st.form_submit_button("Build Dataset")
            if submit:
                st.success("Dataset building would start (feature not yet implemented)")

    with tab3:
        st.subheader("Pipeline Status")
        st.info("No active jobs")

# --- Training Page ---
elif page == "Training":
    st.header("Training")

    st.subheader("Configure Training Job")

    with st.form("train_model"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Model Configuration**")
            model_name = st.text_input("Base Model", value="Qwen/Qwen2-0.5B")
            num_epochs = st.number_input("Epochs", min_value=1, max_value=10, value=3)
            batch_size = st.number_input("Batch Size", min_value=1, max_value=32, value=4)

        with col2:
            st.markdown("**LoRA Configuration**")
            lora_r = st.number_input("LoRA Rank (r)", min_value=1, max_value=64, value=8)
            lora_alpha = st.number_input(
                "LoRA Alpha", min_value=1, max_value=128, value=16
            )
            learning_rate = st.number_input(
                "Learning Rate", min_value=1e-5, max_value=1e-3, value=2e-4, format="%e"
            )

        st.markdown("**Output**")
        output_dir = st.text_input("Output Directory", value="output/models")

        submit = st.form_submit_button("Start Training")
        if submit:
            st.success("Training job would start (feature not yet implemented)")

    st.divider()

    st.subheader("Active Training Jobs")
    st.info("No active training jobs")

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    Edge LLM Forge v0.1.0 | Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
