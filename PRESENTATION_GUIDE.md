# FedForensic — Five-Minute Viva

## 0:00–0:30 · Opening Pitch

> IoT gateways see different kinds of traffic, so a model trained at one site misses threats common at another. FedForensic trains on these non-IID datasets locally and combines class-aware forest votes after applying Laplace noise to leaf distributions. For an investigation, the dashboard reconstructs flows, decodes HTTP, MQTT, and CoAP on the wire, and maps predicted threats onto an IoT Kill Chain timeline. Local Ollama explains the evidence, and the report records the classifier and SHA-256 of the original capture.

## 0:30–4:15 · Five-Step Live Demo

Before the viva, start Ollama with an installed local model and run `.\venv\Scripts\python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000` from the repo root. Open [the local dashboard](http://localhost:8000). Keep the default **Centralized RF** selected.

1. Click **Upload File** → **Browse files** and choose `data/processed/demo_iot_attack.pcap`. Show the SHA-256 badge and the decoded HTTP, MQTT, and CoAP findings. The fixture uses inert HTTP and MQTT scenario markers.
2. Click **Ollama AI**, **Check Connection**, then **Explain Attack**. Show how the local model summarizes the decoded fields and why the PCAP's model predictions are inconclusive.
3. Click **Upload File** and choose `test_traffic_for_upload.csv` with **Centralized RF** selected. Open **Kill Chain** and **Alerts** to show which predictions passed the model checks.
4. Select **Federated + DP** and upload the same CSV again. Show that the SHA-256 stays the same and compare the models' agreement and alert counts.
5. Click **Export Report** and point out the filename, full hash, and applied model in the print preview.

## 4:15–5:00 · Architecture and Results

- **Training.** Five domain-skewed edge datasets stay with their clients. Clients train local forests and perturb leaf-class distributions with Laplace noise. Three rounds of class-aware forest fusion combine the probability votes for classes each client has seen.
- **Investigation.** CSV inputs supply flow features. Uploaded PCAPs go through flow reconstruction and DPI. The selected classifier gets the same 35 named, scaled features. Accepted predictions feed the alerts and Kill Chain, and the current analysis summary feeds Ollama.
- **Evidence.** The API hashes the original file bytes. The report records that digest, the filename, and the model used. Model agreement is the percentage of flows assigned the same class by both classifiers.
- **Reported results.** The **Master RF scored 91.4%** in the main benchmark. In the separate federated benchmark, **44.58%** average isolated-node accuracy rose to **84.98%** with Non-IID DP-FedAvg at ε = 2.0. That experiment's centralized baseline was **88.20%**.
- **Data locality.** The recorded federated HTTP run shared **0 raw rows**. Ollama inference is **100% local** with the default loopback configuration and a locally installed model.

Benchmark sources include [the Master RF results](README.md), [the federated results](data/processed/federated_results.json), and [the HTTP audit](data/processed/fl_http_summary.json).

### Explain the Two Classifiers

> Both classifiers solve the same detection task. Centralized RF trains on pooled data. Federated + DP combines forests trained separately by five simulated IoT gateways, which share model updates with Laplace noise and keep raw training rows local. The selected classifier drives the alerts and Kill Chain. Ollama explains the results in plain language.

If asked about the specialist models, explain that they were standalone experiments for individual attack categories. The dashboard compares the two classifiers used for uploaded evidence.

## Examiner Q&A

1. **What makes the data non-IID?** Each edge profile sees a different distribution and subset of attacks, as a hospital IoT network and a smart home would.
2. **How can you combine forests with different class sets?** Each forest votes for the classes it was trained to recognize. The aggregator weights those votes by tree count and normalizes across classes.
3. **What does Laplace DP protect here?** The client perturbs tree-leaf class distributions using Laplace noise calibrated with ε = 2.0 in this run. A formal end-to-end privacy guarantee would also need to account for the released tree structure and composition across rounds.
4. **How do you reconcile 91.4% and 84.98%?** They come from different benchmarks. Use 88.20%, the centralized baseline in the federation experiment, for the within-experiment comparison with 84.98%.
5. **What does DPI add?** It decodes visible protocol fields such as MQTT topics and CoAP URI paths, giving the analyst packet evidence alongside flow-level model scores. Payloads protected by TLS or DTLS require decryption to inspect their contents.
6. **How is the attack chronology reconstructed?** The dashboard maps predicted flow labels to Kill Chain stages and plots their capture start times. The timeline supports investigation of ordering and correlation.
7. **What does the SHA-256 prove?** Matching SHA-256 digests verify that two evidence files have identical bytes for practical forensic purposes. Custody also requires acquisition and handling records.
8. **What role does Ollama play?** A local model summarizes the classifier and DPI telemetry and suggests mitigations. The investigator checks its claims against the underlying evidence.
