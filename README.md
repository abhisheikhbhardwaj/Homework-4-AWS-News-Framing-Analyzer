# Cross-Lingual European News Framing Analyzer

## Team
* **Abhishek Bhardwaj:** Amazon Bedrock (`bedrock-runtime` editorial framing summarization), Streamlit Community Cloud deployment, and authentication/telemetry UI.
* **Asad:** Amazon Translate (`translate_text` multilingual normalization), Amazon Comprehend (`detect_sentiment` & `detect_entities`), and data visualization scripts.

## App
Live Streamlit Community Cloud app: [https://homework-4-aws-news-framing-analyzer-khorfvphhzt8rqvmwfhaya.streamlit.app](https://homework-4-aws-news-framing-analyzer-khorfvphhzt8rqvmwfhaya.streamlit.app)

## Problem
How do English, German, and Hungarian news outlets frame major European policy and economic stories differently in emotional tone, named-entity focus, and editorial narrative emphasis?

## Data
The dataset consists of European news coverage across three languages (`en`, `de`, `hu`) addressing EU industrial climate targets, AI Act compliance, energy price stabilization, automotive CO2 standards, and the EU multiannual budget:
* **EN-1 (BBC News):** [https://www.bbc.com/news](https://www.bbc.com/news)
* **EN-2 (Reuters):** [https://www.reuters.com/world/europe/](https://www.reuters.com/world/europe/)
* **DE-1 (Deutsche Welle):** [https://www.dw.com/de/](https://www.dw.com/de/)
* **DE-2 (Tagesschau):** [https://www.tagesschau.de/](https://www.tagesschau.de/)
* **DE-3 (Der Spiegel):** [https://www.spiegel.de/](https://www.spiegel.de/)
* **DE-4 (Frankfurter Allgemeine):** [https://www.faz.net/](https://www.faz.net/)
* **DE-5 (Süddeutsche Zeitung):** [https://www.sueddeutsche.de/](https://www.sueddeutsche.de/)
* **HU-1 (Telex):** [https://telex.hu/](https://telex.hu/)
* **HU-2 (HVG):** [https://hvg.hu/](https://hvg.hu/)
* **HU-3 (Portfolio):** [https://www.portfolio.hu/](https://www.portfolio.hu/)
* **HU-4 (24.hu):** [https://24.hu/](https://24.hu/)
* **HU-5 (Index):** [https://index.hu/](https://index.hu/)

Processed dataset CSV: [`data/aws_news_framing_results.csv`](data/aws_news_framing_results.csv)

## Method
All AWS calls run in region `eu-west-1` via `boto3`:
1. **Amazon Translate (`translate_text`):** Translates German (`de`) and Hungarian (`hu`) articles into English (`en`) so downstream NLP operates on a uniform language.
2. **Amazon Comprehend (`detect_sentiment` & `detect_entities`):** Scores each standardized article across `Positive`, `Negative`, `Neutral`, and `Mixed` sentiment dimensions and extracts named entities (`ORGANIZATION`, `LOCATION`, `DATE`, `QUANTITY`).
3. **Amazon Bedrock (`converse` with `eu.amazon.nova-lite-v1:0`):** Generates a concise two-sentence editorial framing summary identifying which stakeholders are portrayed as benefiting versus bearing regulatory or economic costs.

## Results
Charts and summary tables were generated with [`analysis/make_charts.py`](analysis/make_charts.py).

### 1. Mean Comprehend Sentiment Scores by Source Language

| Language   |   Positive |   Negative |   Neutral |   Mixed |
|:-----------|-----------:|-----------:|----------:|--------:|
| DE         |      0.022 |      0.035 |     0.716 |   0.227 |
| EN         |      0.066 |      0.012 |     0.798 |   0.124 |
| HU         |      0.007 |      0.021 |     0.939 |   0.032 |

![Average AWS Comprehend Sentiment Scores by Source Language](assets/chart1_sentiment_by_language.png)

### 2. Sentiment Composition Across Outlets
![Sentiment Composition Across European News Outlets](assets/chart2_sentiment_by_outlet.png)

### 3. Named Entity Distribution Across Corpus
![Frequency of Named Entity Types](assets/chart3_entity_types.png)

## Conclusion
* **Neutral-dominant reporting with clear cross-lingual nuance:** Across all three languages, EU policy reporting is predominantly `NEUTRAL`, with Hungarian articles showing the highest neutrality (`0.939`).
* **Stronger tension framing in German coverage:** German outlets exhibit the highest `Mixed` (`0.227`) and `Negative` (`0.035`) sentiment scores, reflecting sharper domestic debate between industrial competitiveness/energy costs and climate targets, whereas English coverage carries slightly higher `Positive` framing (`0.066`).
* **Value of combining deterministic NLP with generative summarization:** Pairing Comprehend's quantitative sentiment and entity extraction with Bedrock Nova Lite's stakeholder framing summaries surfaces both tone shifts and policy trade-offs across languages.

## Costs
Estimated AWS costs in `eu-west-1` across development, local testing, and the 55-call live deployment run:
* **Amazon Translate (`translate_text`):** 12 calls (~3,300 characters @ $15.00 / 1M chars) = **$0.0495**
* **Amazon Comprehend (`detect_sentiment` & `detect_entities`):** 36 calls (~36 billing units @ $0.0001 / unit) = **$0.0036**
* **Amazon Bedrock (`eu.amazon.nova-lite-v1:0` `converse`):** 18 calls (~4,500 input tokens, ~1,800 output tokens) = **$0.0007**
* **Total Estimated AWS Cost:** **~$0.0538** (well under the $5.00 group budget)
