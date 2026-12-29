# Demonstration guide

Start Streamlit from the project root. The dashboard begins with zero session predictions. Its lower charts show the fixed synthetic labels independently.

1. Open **Single Log Detector**. Choose a sample, inspect its JSON and click Analyze log. Switch to Manual to edit individual fields. Sample names describe generator labels. Model decisions may disagree. Choose another classifier to compare the same input.
2. Use **Bulk Log Analysis** to download the template. Keep the 13 input headers and provide a UTF-8 comma-separated file with 1–2,000 rows up to 5 MB. Extra columns are ignored. Check the filtered export. An invalid row rejects the batch. Uploads never update the corpus.
3. Search **Dataset Explorer** by message or ID. Combine filters and compare service and level patterns.
4. Open **Model Comparison**. Inspect the validation ranking before the held-out scores. Choose a model to see its matrix and curves. Matrix rows are actual classes.
5. In **Live Simulation**, set seconds per event and press Start for a fresh run. Pause preserves the table, Resume continues it, Stop ends updates and Clear resets events. Leaving the page halts updates. The display retains the latest 500 events.
6. Filter and export **History** or clear the current session. Reloading may start a new session. Uploaded rows and form contents remain in transient session memory. Use synthetic or sanitized examples.
7. Review **About Project** for method, scope and results.

## Input contract

Use a single flat JSON object with exactly the following keys. Each value must be present. Numeric strings are accepted. Use an ISO timestamp, an IP address, nonempty text and the units and ranges in DATASET_DESCRIPTION.md. No measurement is inferred from prose.

```json
{"Timestamp":"2025-03-15T09:05:00Z","IP_Address":"10.4.2.6","Log_Level":"WARN","Service":"gateway","Event_Type":"query","Log_Message":"Processed query on /v2/jobs via west pool, HTTP 429","Failed_Attempts":2,"Request_Count":240,"CPU_Usage":77,"Memory_Usage":61,"Response_Time":320,"Data_Transferred":11,"Status_Code":429}
```

## Reading alerts

A score at or above the selected model's saved threshold yields an anomaly. Scores are uncalibrated and are not interchangeable across models. Rules only provide investigation suggestions.

|Indicator|Possible interpretation|
|---|---|
|5+ failed attempts|Failed authentication|
|HTTP 401 or 403|Unauthorized access|
|180+ requests|Excessive requests|
|CPU ≥85%|High CPU|
|Memory ≥90%|Memory overload|
|Transfer ≥60 MB|Suspicious transfer|
|HTTP ≥500|Server error|
|Latency ≥800 ms|Abnormal response time|

High requires an anomaly prediction and at least two indicators. Review applies to remaining anomalies or any indicator. Otherwise severity is Low. These illustrative cutoffs have no role in assigning the binary prediction.
