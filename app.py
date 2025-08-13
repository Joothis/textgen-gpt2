import streamlit as st
import subprocess
import os

st.set_page_config(layout="wide")

st.title("GPT-2 Text Generation Fine-Tuning App")

# --- Data Preparation Section ---
st.header("1. Data Preparation")
st.write("Upload your raw text data (.txt or .jsonl) to prepare it for training.")

uploaded_file = st.file_uploader("Choose a file", type=["txt", "jsonl"])

if uploaded_file is not None:
    # Save the uploaded file to data/raw
    data_raw_path = "data/raw"
    os.makedirs(data_raw_path, exist_ok=True)
    file_path = os.path.join(data_raw_path, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"File saved to {file_path}")

    if st.button("Prepare Data"):
        with st.spinner("Preparing data... This might take a while."):
            try:
                command = ["python", "scripts/prepare_data.py", "--input_dir", data_raw_path, "--output_dir", "data/processed"]
                process = subprocess.run(command, capture_output=True, text=True, check=True)
                st.success("Data preparation complete!")
                st.text(process.stdout)
                if process.stderr:
                    st.error("Errors during data preparation:")
                    st.text(process.stderr)
            except subprocess.CalledProcessError as e:
                st.error(f"Data preparation failed: {e}")
                st.text(e.stdout)
                st.text(e.stderr)
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown("---")

# --- Model Training Section ---
st.header("2. Model Training")
st.write("Configure and start the fine-tuning process for your GPT-2 model.")

# Training parameters
config_file = st.selectbox("Select Configuration File", ["configs/train.small.yaml"]) # For now, only small config
train_script = st.selectbox("Select Training Script", ["scripts/train.py", "scripts/train_lora.py"])

if st.button("Start Training"):
    with st.spinner("Training model... This will take a significant amount of time."):
        try:
            command = ["python", train_script, "--config", config_file]
            process = subprocess.run(command, capture_output=True, text=True, check=True)
            st.success("Model training complete!")
            st.text(process.stdout)
            if process.stderr:
                st.error("Errors during training:")
                st.text(process.stderr)
        except subprocess.CalledProcessError as e:
            st.error(f"Model training failed: {e}")
            st.text(e.stdout)
            st.text(e.stderr)
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")

st.markdown("---")

# --- Text Generation Section ---
st.header("3. Text Generation")
st.write("Generate text using your fine-tuned model.")

model_path = st.text_input("Model Path (e.g., outputs/best)", "outputs/best")
prompt = st.text_area("Enter your prompt", "Write a short intro about...")

if st.button("Generate Text"):
    if not prompt:
        st.warning("Please enter a prompt to generate text.")
    else:
        with st.spinner("Generating text..."):
            try:
                command = ["python", "scripts/generate.py", "--model_path", model_path, "--prompt", prompt]
                process = subprocess.run(command, capture_output=True, text=True, check=True)
                st.success("Text generation complete!")
                st.subheader("Generated Text:")
                st.write(process.stdout)
                if process.stderr:
                    st.error("Errors during generation:")
                    st.text(process.stderr)
            except subprocess.CalledProcessError as e:
                st.error(f"Text generation failed: {e}")
                st.text(e.stdout)
                st.text(e.stderr)
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown("---")

# --- Evaluation Section (Placeholder) ---
st.header("4. Model Evaluation")
st.write("Evaluate the performance of your fine-tuned model.")
st.info("Evaluation functionality will be added here in a future update.")
