# Census Analytics Chat — Kafka, MCP, Seaborn and ML

Final project for the Big Data course (Champlain College Saint-Lambert, Fall 2026).

Ask a question about census data in plain English, for example *"Does education explain household income in the USA?"*, and the chat answers with a seaborn chart, the key numbers and the Kafka source of the data.

## How it works

you → census_chat.py (Qwen3-0.6B + LoRA) → MCP → census_mcp_server.py → Kafka (census.canada, census.usa)
                                                        ↓
                                        census_ml.py (regression, KMeans) → charts/*.png + *.csv

- **Kafka**: each CSV row is published as one message (key = area_code) to the topics census.canada (292 census divisions) and census.usa (600 counties).
- **MCP server**: reads both topics and exposes 5 tools (list_topics, query_census, run_linear_regression, run_kmeans, plot_chart), 1 resource (census://schema) and 1 prompt. Errors are returned as results; every chart shows its source topic and offsets.
- **Machine learning written from scratch**: linear regression with the normal equation and KMeans with z-scores and the elbow method, both checked against scikit-learn (10/10 tests pass).
- **AI agent**: Qwen3-0.6B fine-tuned with LoRA on recorded tool-use conversations, so it picks the right tool, topic and chart. Step 11 evaluation: 2/12 tasks before training, 12/12 after.
- **Six chart types**: bar, box, histogram, scatter, regression, heatmap.

## Tech stack
Python · Apache Kafka (Docker) · confluent-kafka · MCP Python SDK · PyTorch · Hugging Face Transformers + PEFT (LoRA) · pandas · NumPy · seaborn · scikit-learn (tests only)
