from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

Path("assets").mkdir(exist_ok=True)
df = pd.read_csv("data/aws_news_framing_results.csv")

# Chart 1: Average Comprehend Sentiment Scores by Language
lang_means = df.groupby("Language")[["Positive", "Negative", "Neutral", "Mixed"]].mean()
ax = lang_means.plot(kind="bar", figsize=(8, 4.5), colormap="Set2", edgecolor="black")
ax.set_title("Average AWS Comprehend Sentiment Scores by Source Language")
ax.set_ylabel("Mean Confidence Score")
ax.set_xlabel("Source Language")
ax.set_ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("assets/chart1_sentiment_by_language.png", dpi=200)
plt.close()

# Chart 2: Sentiment Composition Across Outlets
outlet_means = df.groupby("Outlet")[["Neutral", "Mixed", "Positive", "Negative"]].mean()
ax = outlet_means.plot(kind="barh", stacked=True, figsize=(9, 5), colormap="Paired", edgecolor="black")
ax.set_title("Sentiment Composition Across European News Outlets")
ax.set_xlabel("Mean Score Proportion")
ax.set_ylabel("News Outlet")
plt.tight_layout()
plt.savefig("assets/chart2_sentiment_by_outlet.png", dpi=200)
plt.close()

# Chart 3: Top Extracted Entity Types Across Corpus
entity_types = []
for row in df["Top Entities"].dropna():
    for item in str(row).split(", "):
        if "(" in item and item.endswith(")"):
            etype = item.split("(")[-1].rstrip(")")
            entity_types.append(etype)

ent_counts = pd.Series(entity_types).value_counts()
ax = ent_counts.plot(kind="bar", figsize=(8, 4.5), color="#2a5298", edgecolor="black")
ax.set_title("Frequency of Named Entity Types (AWS Comprehend)")
ax.set_ylabel("Count")
ax.set_xlabel("Entity Category")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("assets/chart3_entity_types.png", dpi=200)
plt.close()

print("Saved 3 charts to assets/!")
print("\nMarkdown Table - Mean Scores by Language:")
print(lang_means.round(3).to_markdown())
