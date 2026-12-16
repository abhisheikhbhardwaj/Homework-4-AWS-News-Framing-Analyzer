import json
import os
import time
from datetime import datetime

import boto3
import pandas as pd
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

REGION = "eu-west-1"
BEDROCK_MODEL_ID = "eu.amazon.nova-lite-v1:0"

# Pricing table in USD (eu-west-1 approximate public rates)
# - Translate: $15.00 per 1M characters
# - Comprehend (Sentiment / Entities): $0.0001 per unit (100 chars, min 3 units = 300 chars)
# - Bedrock Nova Lite (eu-west-1): ~$0.00006 / 1K input tokens, ~$0.00024 / 1K output tokens
PRICING = {
    "translate_per_char": 15.0 / 1_000_000,
    "comprehend_per_unit": 0.0001,
    "nova_lite_input_per_1k_tok": 0.00006,
    "nova_lite_output_per_1k_tok": 0.00024,
}


def estimate_cost(service: str, operation: str, meta: dict) -> float:
    if service == "translate":
        chars = meta.get("chars", 0)
        return chars * PRICING["translate_per_char"]
    if service == "comprehend":
        chars = meta.get("chars", 0)
        units = max(3, (chars + 99) // 100)
        return units * PRICING["comprehend_per_unit"]
    if service == "bedrock-runtime":
        in_tok = meta.get("input_tokens", 0)
        out_tok = meta.get("output_tokens", 0)
        return (in_tok / 1000.0) * PRICING["nova_lite_input_per_1k_tok"] + (
            out_tok / 1000.0
        ) * PRICING["nova_lite_output_per_1k_tok"]
    return 0.0


if "aws_logs" not in st.session_state:
    st.session_state.aws_logs = []
if "results_df" not in st.session_state:
    st.session_state.results_df = None


def record_call(
    service: str, operation: str, response: dict, latency_ms: float, cost_meta: dict
) -> None:
    req_id = response.get("ResponseMetadata", {}).get("RequestId", "N/A")
    cost = estimate_cost(service, operation, cost_meta)
    st.session_state.aws_logs.append(
        {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Service": service,
            "Operation": operation,
            "Request ID": req_id,
            "Latency (ms)": round(latency_ms, 1),
            "Estimated Cost ($)": round(cost, 6),
        }
    )


def handle_client_error(service: str, operation: str, err: ClientError) -> None:
    error_code = err.response.get("Error", {}).get("Code", "Unknown")
    error_msg = err.response.get("Error", {}).get("Message", str(err))
    st.error(f"AWS {service}.{operation} failed [{error_code}]: {error_msg}")


st.set_page_config(page_title="Cross-Lingual News Framing Analyzer", layout="wide")
st.title("Cross-Lingual European News Framing Analyzer")

# Verify required environment variables
required_vars = [
    "APP_USERNAME",
    "APP_PASSWORD",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_DEFAULT_REGION",
]
missing_vars = [v for v in required_vars if not os.environ.get(v)]
if missing_vars:
    st.error(f"Missing environment variables: {', '.join(missing_vars)}")
    st.stop()

# Login gate before anything else runs
with st.form("login_form"):
    user_input = st.text_input("Username")
    pass_input = st.text_input("Password", type="password")
    submitted = st.form_submit_button("Log in")

if (
    user_input != os.environ["APP_USERNAME"]
    or pass_input != os.environ["APP_PASSWORD"]
):
    st.info("Please log in with valid credentials to access the analysis app.")
    st.stop()

# Initialize boto3 clients in eu-west-1 (credentials read automatically from env)
translate_client = boto3.client("translate", region_name=REGION)
comprehend_client = boto3.client("comprehend", region_name=REGION)
bedrock_client = boto3.client("bedrock-runtime", region_name=REGION)

SAMPLE_ARTICLES = [
    {
        "id": "EN-1",
        "outlet": "BBC News",
        "language": "en",
        "title": "EU leaders debate stricter emissions targets amid industrial pushback",
        "text": (
            "European Union ministers met in Brussels on Thursday to negotiate tighter 2035 "
            "industrial carbon reduction rules. While climate advocates praised the proposal "
            "as essential for energy independence, manufacturing groups warned that higher "
            "compliance costs could weaken European competitiveness against global rivals."
        ),
    },
    {
        "id": "DE-1",
        "outlet": "Deutsche Welle",
        "language": "de",
        "title": "EU-Industrie warnt vor neuen Klimavorgaben aus Brüssel",
        "text": (
            "In Brüssel beraten die EU-Umweltminister über schärfere Emissionsziele bis 2035. "
            "Deutsche Industrieverbände befürchten steigende Energiepreise und eine Abwanderung "
            "von Arbeitsplätzen, während Umweltorganisationen auf schnelle Investitionen in "
            "saubere Technologien drängen."
        ),
    },
    {
        "id": "HU-1",
        "outlet": "Telex",
        "language": "hu",
        "title": "Brüsszel új klímacélokról vitázik, az európai ipar versenyképessége a tét",
        "text": (
            "Az Európai Unió miniszterei Brüsszelben tárgyalnak a 2035-ös szén-dioxid-kibocsátási "
            "szabályok szigorításáról. A gazdasági szereplők szerint a magasabb költségek "
            "veszélyeztetik a növekedést, míg a zöld szervezetek a gyors átállást sürgetik."
        ),
    },
]

st.subheader("1. Input Dataset (JSON list of articles)")
st.caption(
    "Provide 10+ articles across en, de, hu to generate 30+ AWS calls (at least 5 per service)."
)
raw_json = st.text_area(
    "Articles JSON",
    value=json.dumps(SAMPLE_ARTICLES, indent=2, ensure_ascii=False),
    height=260,
)

if st.button("Run AWS Analysis Pipeline", type="primary"):
    try:
        articles = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON input: {exc}")
        st.stop()

    rows = []
    progress = st.progress(0.0)

    for idx, art in enumerate(articles):
        lang = art.get("language", "en").lower()
        text = art.get("text", "").strip()
        if not text:
            continue

        english_text = text

        # 1. Amazon Translate (for non-English articles)
        if lang != "en":
            try:
                t0 = time.perf_counter()
                tr_resp = translate_client.translate_text(
                    Text=text, SourceLanguageCode=lang, TargetLanguageCode="en"
                )
                lat = (time.perf_counter() - t0) * 1000
                record_call(
                    "translate",
                    "translate_text",
                    tr_resp,
                    lat,
                    {"chars": len(text)},
                )
                english_text = tr_resp["TranslatedText"]
            except ClientError as e:
                handle_client_error("translate", "translate_text", e)
                continue
            except BotoCoreError as e:
                st.error(f"BotoCoreError in translate: {e}")
                continue

        # 2a. Amazon Comprehend - Sentiment
        sentiment_label = "N/A"
        pos_score = neg_score = neu_score = mix_score = 0.0
        try:
            t0 = time.perf_counter()
            sent_resp = comprehend_client.detect_sentiment(
                Text=english_text[:4500], LanguageCode="en"
            )
            lat = (time.perf_counter() - t0) * 1000
            record_call(
                "comprehend",
                "detect_sentiment",
                sent_resp,
                lat,
                {"chars": len(english_text[:4500])},
            )
            sentiment_label = sent_resp["Sentiment"]
            scores = sent_resp["SentimentScore"]
            pos_score = round(scores["Positive"], 3)
            neg_score = round(scores["Negative"], 3)
            neu_score = round(scores["Neutral"], 3)
            mix_score = round(scores["Mixed"], 3)
        except ClientError as e:
            handle_client_error("comprehend", "detect_sentiment", e)

        # 2b. Amazon Comprehend - Entities
        entities_str = ""
        try:
            t0 = time.perf_counter()
            ent_resp = comprehend_client.detect_entities(
                Text=english_text[:4500], LanguageCode="en"
            )
            lat = (time.perf_counter() - t0) * 1000
            record_call(
                "comprehend",
                "detect_entities",
                ent_resp,
                lat,
                {"chars": len(english_text[:4500])},
            )
            top_ents = [
                f"{ent['Text']} ({ent['Type']})"
                for ent in ent_resp.get("Entities", [])[:5]
            ]
            entities_str = ", ".join(top_ents)
        except ClientError as e:
            handle_client_error("comprehend", "detect_entities", e)

        # 3. Amazon Bedrock - Framing Summary
        framing_summary = ""
        try:
            prompt = (
                "Analyze the editorial framing of this news excerpt in 2 concise sentences. "
                "Identify who is portrayed as benefiting or bearing costs.\n\n"
                f"Text: {english_text[:3000]}"
            )
            t0 = time.perf_counter()
            br_resp = bedrock_client.converse(
                modelId=BEDROCK_MODEL_ID,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 150, "temperature": 0.2},
            )
            lat = (time.perf_counter() - t0) * 1000
            usage = br_resp.get("usage", {})
            record_call(
                "bedrock-runtime",
                "converse",
                br_resp,
                lat,
                {
                    "input_tokens": usage.get("inputTokens", 0),
                    "output_tokens": usage.get("outputTokens", 0),
                },
            )
            framing_summary = br_resp["output"]["message"]["content"][0]["text"].strip()
        except ClientError as e:
            handle_client_error("bedrock-runtime", "converse", e)

        rows.append(
            {
                "ID": art.get("id", f"ART-{idx+1}"),
                "Outlet": art.get("outlet", ""),
                "Language": lang.upper(),
                "Sentiment": sentiment_label,
                "Positive": pos_score,
                "Negative": neg_score,
                "Neutral": neu_score,
                "Mixed": mix_score,
                "Top Entities": entities_str,
                "Bedrock Framing Summary": framing_summary,
                "English Text": english_text,
            }
        )
        progress.progress((idx + 1) / len(articles))

    if rows:
        st.session_state.results_df = pd.DataFrame(rows)

if st.session_state.results_df is not None:
    st.subheader("2. Analysis Results")
    df = st.session_state.results_df
    st.dataframe(df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Average Sentiment Scores by Language**")
        st.bar_chart(df.groupby("Language")[["Positive", "Negative", "Neutral"]].mean())
    with col2:
        st.markdown("**Sentiment Label Distribution**")
        st.bar_chart(df["Sentiment"].value_counts())

    st.download_button(
        "Download Results CSV (for README charts/tables)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="aws_news_framing_results.csv",
        mime="text/csv",
    )

# Under the hood panel (C4 + C5)
with st.expander("Under the hood (AWS API Calls, Latency & Estimated Cost)", expanded=True):
    if st.session_state.aws_logs:
        logs_df = pd.DataFrame(st.session_state.aws_logs)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total AWS Calls", len(logs_df))
        c2.metric("Total Latency (s)", round(logs_df["Latency (ms)"].sum() / 1000, 2))
        c3.metric("Total Est. Cost ($)", f"${logs_df['Estimated Cost ($)'].sum():.6f}")

        st.markdown("**Calls per Service (Target: 30+ total, 5+ per service)**")
        st.dataframe(
            logs_df.groupby(["Service", "Operation"])
            .agg(
                Calls=("Request ID", "count"),
                Avg_Latency_ms=("Latency (ms)", "mean"),
                Total_Cost_USD=("Estimated Cost ($)", "sum"),
            )
            .reset_index(),
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(logs_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No AWS calls logged yet.")