# Private runtime artifact

The public source contains no adapter weights. The deployment publisher adds the verified GGUF adapter directly to this path in a **protected Hugging Face Space**, without copying it into the GitHub checkout. The Docker image copies the directory into `/opt/models`, which is blocked from Gradio file serving.

Without the adapter, the source-only image still starts and shows the evaluation, with live inference disabled. No model prediction is simulated.
