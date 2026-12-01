# Planned Streamlit Community Cloud demo

**Superseded:** the selected implementation is [Gradio on a CPU Hugging Face Docker Space](huggingface_deployment.md). The notes below describe the earlier Streamlit option, not the current deployment target.

## Proposed first version

A Streamlit page with generated example messages, a text input, extracted entities, redacted output when validation succeeds, and an explicit review state when it fails. Show the recorded model/version, limits and measured failure cases. Never describe detection as identity verification, a real-address check or a phishing verdict.

Keep the training environment separate from the app environment. The app should use a CPU-compatible backend or an explicitly selected inference service; it must not run Colab training code on startup. Benchmark cold start, resident memory, generation time and concurrency on the actual host before choosing a serving configuration. The local Q8 server peaked around 2.48 GB before app overhead; hosting feasibility is unverified.

## Public-model prerequisites

Resolve the artifact rights described in [third-party notices](../THIRD_PARTY_NOTICES.md) before a public model-backed demo. A generated-example results explorer can be the first deployment while those rights remain unresolved.

The measured detector is vulnerable to instructions inside message data and has substantial missed PII. A future demonstration should use generated inputs and clearly present review states and limitations. Avoid persistent message storage, raw-input logging or cached user text. Cache model resources separately from user data. Any external inference service changes where input text is processed and must be disclosed before submission.

## Deployment steps after the app is built

1. Add an app entrypoint and its runtime dependency file to the repository; keep GPU-training dependencies separate.
2. Run local app and inference smoke checks on generated fixtures, including invalid outputs, long inputs and embedded instructions.
3. In Community Cloud, select this repository, the intended branch and the app entrypoint. Select a supported Python version matching the tested runtime.
4. Configure secrets in the Community Cloud app settings. Do not commit `.streamlit/secrets.toml`, tokens or private model URLs.
5. Inspect deployment logs and verify the public app's actual behavior before sharing its URL.

Official references: [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app), [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).
