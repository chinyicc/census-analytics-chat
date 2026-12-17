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

## Note on the data
The census files are synthetic practice data provided by the course: real region names and code formats, generated numbers. Do not quote them as facts about Canada or the USA.

## Run it
See the step-by-step guide below.

---

# Census Analytics Chat — step-by-step guide

Follow the steps **in order**. Each step says what to type, what you should see (✅), and which report question it
gives evidence for (📸 = take a screenshot). If you see something else, copy the error and ask for help.

Screenshots: press **Win + Shift + S**, drag over the window, then paste into a Word document (or save the image).
Make a folder `screenshots` inside the project and keep everything there.

---

## PART 1 — Set up the folder (15 min)

**1. Unzip.** Right-click `census_final_project.zip` → **Extract All** → choose `Documents`.
You now have `Documents\census_final_project` with files like `census_chat.py` and `Census_MCP_Agent.ipynb`.

**2. Install Anaconda and Docker Desktop** if you do not have them yet. Open **Command Prompt** as administrator
(Start → type `cmd` → right-click → Run as administrator) and run:
```
winget install -e --id Anaconda.Anaconda3
winget install -e --id Docker.DockerDesktop
```
Then **restart the computer**.

**3. Open a terminal in the project folder.** Open **Anaconda Prompt** (Start menu → type `Anaconda Prompt`) and type:
```
cd %USERPROFILE%\Documents\census_final_project
```
(If your Documents folder is in OneDrive, type `cd ` with a space, drag the `census_final_project` folder from File
Explorer into the window, and press Enter.)
✅ The line now ends with `census_final_project>`. Every grey box below is typed in this window, then **Enter**.

**4. Install the libraries** (5–10 minutes, it downloads about 1 GB):
```
pip install torch transformers peft datasets accelerate mcp confluent-kafka scikit-learn psutil seaborn pandas matplotlib notebook
```
✅ It ends with "Successfully installed …".

The AI model (Qwen3-0.6B, about 1.2 GB) downloads by itself the first time the notebook runs: keep the internet on.

---

## PART 2 — Start Kafka (10 min)

**5.** Open **Docker Desktop** (Start menu). Wait until the bottom-left says **Engine running**.

**6. Create the Kafka broker** (first time only):
```
docker run -d --name census-kafka -p 9092:9092 apache/kafka:3.8.0
docker ps
```
✅ `docker ps` shows a line with `census-kafka` and `Up`.
After a restart of your computer: open Docker Desktop, then `docker start census-kafka`. **Never** `docker rm` it.

---

## PART 3 — Data and topics (20 min)

**7. Check the data:**
```
python build_census_files.py
python check_census_files.py
```
✅ Both files end with `result: NO ERRORS`. 📸 **D1**

**8. Create the two topics** (one command at a time):
```
docker exec census-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic census.canada --partitions 1 --replication-factor 1
docker exec census-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic census.usa --partitions 1 --replication-factor 1
```
✅ `Created topic census.canada.` and `Created topic census.usa.`

**9. Send the data to Kafka** (run each **once** only):
```
python produce_census.py --file data/canada_census_2021.csv --topic census.canada
python produce_census.py --file data/usa_census_2021.csv --topic census.usa
```
✅ `sent 292 messages … offsets 0-291` and `sent 600 messages … offsets 0-599`.

**10. Evidence K1:**
```
docker exec census-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --describe
docker exec census-kafka /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic census.canada
docker exec census-kafka /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic census.usa
```
✅ `census.canada:0:292` and `census.usa:0:600`. 📸 **K1**

**11. Evidence K2:**
```
docker exec census-kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic census.usa --from-beginning --max-messages 3 --property print.key=true --property print.offset=true
```
✅ Three lines starting `Offset:0`, `Offset:1`, `Offset:2`, with keys like `01001`. 📸 **K2**

---

## PART 4 — Test the ML code (2 min)

**12.**
```
python test_census_ml.py
```
✅ Last line: `10/10 checks passed`. 📸 **M1**

---

## PART 5 — The notebook: server tests + training (2–3 hours, mostly waiting)

**13. Open Jupyter** in the same terminal:
```
jupyter notebook
```
A browser opens. Click **`Census_MCP_Agent.ipynb`**.

**14. Run everything:** menu **Run → Run All Cells** (older Jupyter: **Cell → Run All**).
Kafka must be running (Part 2). Leave the laptop plugged in. The long cell is **Step 10** (1–2 hours).
You can watch the progress bar. Do not close the browser tab.

**15. While it runs, take screenshots of these cell outputs:**

| Where in the notebook | 📸 Report question | What you should see |
|---|---|---|
| Step 3, the error cell | **S1** | 3 `"error"` results + `S2: … (equal: True)` |
| Step 3, the M3 cell | **M3** | two scatter charts: with and without z-scores |
| Step 4, first cell | (Kafka proof) | `"source": "kafka"` in list_topics |
| Step 4, evidence cell | **M2, M4, S2** | the regression result + chart, `inertia_by_k` + elbow chart |
| Step 7 table | **A1** (before) | success X/12 |
| Step 11 comparison table | **A1** (after) | `A1: before X/12, after Y/12` |
| Step 12 | `trained_at` | the date and time training finished |

**16. When the last cell has finished**, save: **File → Save**. Keep the outputs (do not clear them; the teacher
wants them). Close the browser tab, then press **Ctrl + C** twice in the terminal to stop Jupyter.

✅ A folder `census_agent_ft\qwen3-census-agent-lora` now exists, and `charts\` holds PNG + CSV files of all six types.

---

## PART 6 — The chat (20 min)

**17. The 8-message test conversation (C1, A3, A4, C3).**
```
python census_chat.py --script demo_conversation.txt --trace
```
Loading the model takes about a minute. Then it types the messages of `demo_conversation.txt` by itself.
📸 Scroll and take screenshots of the **whole** output → **C1**. Inside it:
- "now as a box plot" uses the **same dataset_id** as the message before → **A3**
- "Average unemployment in Canada as a scatter plot": the scatter is refused (`error … allowed_charts`), then another
  chart is drawn → **A4**
- `/stats` at the end prints the RAM; each answer ends with `(x.x s, n tool calls)` → **C3**

**18. Chat yourself** (for the demo and the video):
```
python census_chat.py
```
Type a question, for example `Compare the median age of Canadian provinces and US states`, then `now as a box plot`.
Commands: `/topic usa`, `/topics`, `/charts`, `/open`, `/data`, `/trace on`, `/reset`, `/stats`, `/exit`.

---

## PART 7 — Duplicates in Kafka (K3, 5 min)

**19.** Start the chat (`python census_chat.py`), type `/topics` → 📸 (rows 292, messages read 292).
**20.** Open a **second** Anaconda Prompt, go to the folder (step 3), and send the Canadian file **again**:
```
python produce_census.py --file data/canada_census_2021.csv --topic census.canada
```
**21.** Back in the chat, type `/topics refresh` → 📸 **K3**.
✅ census.canada: `messages read 584`, `duplicates removed 292`, but still `rows 292`. Type `/exit`.

---

## PART 8 — Final test table (Phase 7, 1 hour)

**22.**
```
python census_chat.py --script phase7_test_messages.txt --trace > phase7_output.txt
```
Open `phase7_output.txt` in Notepad. For each of the 15 messages, write 1 or 0 in a table:
right topic? · right tool? · right arguments? · right chart? · numbers correct? → **E1**

**23. Check one chart's numbers with pandas (E3).** Take a bar chart CSV from the output, for example
`charts\q_784f0e78_bar.csv` (yours has another name), and run:
```
python verify_numbers.py charts\q_784f0e78_bar.csv --metric median_age --agg mean --topic both
```
(use the metric and topic of that chart) ✅ `all values match: True` 📸 **E3**

---

## PART 9 — Report, video, submit

**24. Report.** Open `REPORT_DRAFT.md` (Notepad or VS Code). Copy it into Word. Replace every `[PASTE …]` with your
screenshot, fill the `__/12` numbers and your Phase 7 results. **Rewrite the answers in your own words.**
Save as PDF (File → Save As → PDF).

**25. Video (max 3 min).** Press **Win + Alt + R** to record (Xbox Game Bar). Show: `docker ps`, the chat with
`/topics`, two questions with charts, `now as a box plot`, `/charts`. Press Win + Alt + R again to stop.

**26. Zip for LEA.** Make a new folder `submission` and copy into it:
- all `.py` files, `census_schema.md`, `demo_conversation.txt`, `phase7_test_messages.txt`
- `Census_MCP_Agent.ipynb` (with outputs), the `charts` folder, the `data` folder
- your screenshots, the report PDF, the video

**Do NOT copy** `census_agent_ft` (model weights are not allowed).
Right-click `submission` → Send to → Compressed (zipped) folder. Upload to LEA **by December 14**.

**27. Book the demo now:** email your teacher for a slot between 8 and 11 AM (office F-251 or Teams),
**before December 17 at noon**. Missing the demo costs 50 points.

---

## If something goes wrong

| You see | Do this |
|---|---|
| `Kafka is not reachable at localhost:9092` | Open Docker Desktop, then `docker start census-kafka` |
| `Topic census.canada is empty` | Do step 9 again |
| `'python' is not recognized` | Use **Anaconda Prompt**, not the normal Command Prompt |
| `No module named confluent_kafka` | Do step 4 again; in Jupyter: **Kernel → Restart**, then run again |
| `error: … already exists` when creating a topic | Fine: the topic was already created |
| Step 9 of the notebook: many examples "dropped" | In the Step 1 cell change `2560` to `3072`, run all again |
| The chat answers in plain text instead of a chart | Normal sometimes for a 0.6B model: note it in the Phase 7 table |

## Files

| File | Role |
|---|---|
| `build_census_files.py`, `check_census_files.py`, `census_schema.md` | Phase 1: data |
| `produce_census.py` | Phase 2: CSV → Kafka (one row = one message, key = area_code) |
| `census_ml.py`, `test_census_ml.py` | Phase 3: our linear regression and KMeans, checked against scikit-learn |
| `census_mcp_server.py` | Phase 4: MCP server, 5 tools, 6 seaborn charts |
| `census_agent_core.py` | the agent loop (from the course file `champlain_agent.py`), shared by the notebook and the chat |
| `Census_MCP_Agent.ipynb` | Phase 5: tests, training, evaluation (built from the teacher's tutorial notebook) |
| `census_chat.py` | Phase 6: the chat host |
| `demo_conversation.txt`, `phase7_test_messages.txt`, `verify_numbers.py` | Phases 6–7: tests |
| `REPORT_DRAFT.md` | answers to all report questions, with places for your screenshots |
