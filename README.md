# NPO AI Tools

[English](#english) | [日本語](#日本語)

---

## 日本語

NPO・社会的企業向けのAIアセスメント・計画支援ツールです。FastAPI + Claude + BigQueryで構築されており、ISVDの社会インパクト評価基盤として稼働しています。

### SDI（社会構想デザイン指標）

5問の自由回答をClaude Sonnetが分析し、以下の7軸で社会インパクトをスコアリングします（各軸1.0〜5.0、0.5刻み）：

| 軸 | 評価観点 |
|----|---------|
| 構造的妥当性 | 課題→活動→成果の因果連鎖は論理的に成立しているか |
| 因果の明瞭性 | 活動が変化を生む理由を説明できるか |
| 社会的波及性 | 個人を超えた構造的変革へのビジョンがあるか |
| 実装可能性 | リソース・チーム・計画が実行に足るか |
| 再現性 | 他地域・他組織への展開モデルとして機能するか |
| 共創性 | 多様なステークホルダーが当事者として関与しているか |
| 学習・進化性 | フィードバックループによる継続的改善の仕組みがあるか |

結果はサマリー・強み・改善提案・次のアクションとともに返却され、BigQueryに蓄積されます。

### ロジックモデル生成

課題を自然文で記述するだけで、5層のロジックモデル（投入→活動→産出→成果→目標）とMermaidダイアグラムを自動生成します。

### Knowledge RAG

Vertex AI `text-embedding-004` でユーザー入力をベクトル化し、BigQueryのコサイン距離検索で関連知識チャンクを取得してClaudeのプロンプトに注入します。

対応分野：高齢福祉・障害福祉・子ども教育・まちづくり・環境・多文化共生・医療・貧困・ジェンダー・雇用（計11分野）

### 本番実績

ISVDの社会インパクト評価基盤として稼働中です。

### 著者

横田直也 / 一般社団法人社会構想デザイン機構（ISVD）

---

## English

AI-powered assessment and planning tools for nonprofits, built with FastAPI + Claude + BigQuery

> These tools power [ISVD](https://isvd.or.jp)'s social impact assessment platform. Designed to be reusable for any organization working in the social sector.

---

## What this does

### SDI — Social Design Index

A structured impact diagnostic built for nonprofits and social ventures.

Submit answers to 5 free-text questions about your organization's work. Claude Sonnet analyzes the responses and produces a **7-axis social impact score**:

| Axis | Key question |
|------|-------------|
| **Structure** (構造的妥当性) | Is the cause → activity → outcome chain logically sound? |
| **Causality** (因果の明瞭性) | Can you explain *why* your activities produce the change? |
| **Impact** (社会的波及性) | Does the vision reach beyond individuals to systemic change? |
| **Feasibility** (実装可能性) | Do you have the resources, team, and plan to execute? |
| **Reproducibility** (再現性) | Can the model be replicated in other regions or organizations? |
| **Co-creation** (共創性) | Are diverse stakeholders genuinely involved as agents, not just targets? |
| **Learning** (学習・進化性) | Is there a feedback loop to continuously improve the design? |

Each axis is scored 1.0–5.0 (0.5 increments). The response also includes a summary, top strengths, improvement suggestions per axis, and a concrete next action.

Results are saved to BigQuery for longitudinal research and aggregated benchmarking (opt-in).

---

### Logic Model Generator

Describe your NPO's problem in plain text. Claude generates a complete **logic model** with all five layers, plus a Mermaid diagram you can paste directly into documentation.

**Output layers:**

```
Inputs → Activities → Outputs → Outcomes (with KPIs) → Goal/Impact
```

Also generated:
- **Mermaid diagram** — ready to render in GitHub, Notion, or Obsidian
- **Causal hypothesis** — a paragraph explaining *why* your activities produce your outcomes
- **KPI guide** — the 2–3 most important measurement priorities for your program

---

## Architecture

```mermaid
graph LR
    U[User Input] --> F[FastAPI]
    F --> K[Knowledge RAG\nVertex AI Embeddings\n+ BQ vector search]
    K --> C[Claude API\nclaude-sonnet-4-6]
    C --> R[Structured Analysis\nJSON response]
    R --> B[BigQuery\nPersistence]
    R --> M[Mermaid Diagram\nLogic Model only]
```

---

## API Endpoints

### POST `/api/sdi/diagnose`

Run a Social Design Index assessment.

**Request body:**

```json
{
  "org_name": "Example NPO",
  "project_name": "Community Re-entry Support",
  "org_type": "NPO",
  "industry": "welfare",
  "region": "Tokyo",
  "org_size": "small",
  "q1": "Many released prisoners reoffend within 2 years due to lack of stable housing and employment.",
  "q2": "We provide transitional housing, job skills training, and peer mentorship for 6 months post-release.",
  "q3": "Reduce 2-year reoffending rate by 30% among program graduates.",
  "q4": "Released prisoners (primary), parole officers, local employers, volunteer mentors.",
  "q5": "Pilot with 40 participants over 18 months showed 22% lower reoffending vs. control group.",
  "sdgs_goals": [16, 10],
  "is_public": true,
  "referral_source": "organic"
}
```

**Response:**

```json
{
  "assessment_id": "SDI-20260101-A3F7B2C1",
  "scores": {
    "structure": 4.0,
    "causality": 3.5,
    "impact": 3.0,
    "feasibility": 4.0,
    "reproducibility": 3.0,
    "cocreation": 3.5,
    "learning": 3.5
  },
  "score_total": 3.5,
  "grade": "B",
  "summary": "...",
  "strengths": ["Evidence-based pilot data", "Multi-stakeholder design"],
  "improvements": [
    {"axis": "impact", "score": 3.0, "suggestion": "Articulate systemic policy change goal"},
    {"axis": "reproducibility", "score": 3.0, "suggestion": "Document the model for replication"}
  ],
  "next_step": "Publish the pilot methodology as an open playbook."
}
```

Grades: **A** (≥4.0) / **B** (≥3.0) / **C** (≥2.0) / **D** (<2.0)

Rate limit: 10 requests per hour per IP.

---

### POST `/api/logic-model/generate`

Generate a complete logic model from a problem description.

**Request body:**

```json
{
  "org_name": "Example NPO",
  "project_name": "Digital Literacy for Seniors",
  "description": "Many elderly people in rural areas are excluded from digital services (banking, medical appointments, administrative procedures) due to lack of smartphone skills and social support.",
  "goal_input": "Enable independent digital participation for seniors aged 70+ in rural municipalities.",
  "activities_input": [
    "Monthly hands-on smartphone workshops at community centers",
    "One-on-one peer support pairing with younger volunteers"
  ],
  "is_public": true,
  "referral_source": "organic"
}
```

**Response:**

```json
{
  "model_id": "LM-20260101-D9E2F4A8",
  "goal": "Rural elderly achieve independent digital participation, reducing social isolation.",
  "outcomes": [
    {"label": "Seniors complete digital tasks independently", "kpi": "Tasks completed unassisted / month"},
    {"label": "Reduced digital anxiety", "kpi": "Self-efficacy score (pre/post)"}
  ],
  "outputs": [
    {"label": "Workshop sessions delivered"},
    {"label": "Peer support pairs formed"}
  ],
  "activities": [
    {"label": "Monthly community center workshops"},
    {"label": "Volunteer peer matching program"}
  ],
  "inputs": [
    {"label": "Volunteer trainers (10)"},
    {"label": "Municipal venue access"},
    {"label": "Loan device pool (20 tablets)"}
  ],
  "mermaid": "graph LR\n  subgraph Inputs\n    ...",
  "hypothesis": "Repeated hands-on practice in a psychologically safe environment, combined with ongoing peer support, builds procedural memory and self-efficacy. This reduces the avoidance cycle that keeps seniors offline.",
  "kpi_guide": "Prioritize behavioral KPIs (tasks completed, services accessed) over attitude KPIs. Measure at 3 months post-program to capture sustained behavior change."
}
```

Rate limit: 10 requests per hour per IP.

---

## Knowledge RAG (`lib/knowledge_retrieval.py`)

Both endpoints optionally enrich Claude's context with domain-relevant knowledge before generating a response.

**How it works:**

1. The user's input text is converted to a 768-dimensional embedding using **Vertex AI `text-embedding-004`**
2. A **BigQuery ML.DISTANCE (COSINE)** query finds the closest chunks in `isvd_sdi.knowledge_chunks`
3. Top-k chunks (default: 4) are prepended to the Claude prompt as reference material
4. Claude uses this context to ground scores, KPIs, and hypotheses in real-world frameworks and data

Domain inference is done via keyword matching before the vector search, allowing the system to pre-filter chunks by sector.

**Supported domains:**

| Domain key | Description |
|-----------|-------------|
| `elderly_care` | Elderly welfare, dementia care, in-home support |
| `disability_welfare` | Physical, intellectual, developmental, mental disability |
| `child_education` | Child welfare, education, youth support, truancy |
| `community_development` | Community revitalization, rural depopulation, placemaking |
| `environment` | Environment, climate, transport, recycling, agriculture |
| `immigration` | Multicultural co-existence, refugees, foreign residents |
| `politics_governance` | Policy, public administration, civic participation |
| `healthcare` | Medical care, preventive health, mental health, home care |
| `poverty_welfare` | Poverty, food banks, social safety net, economic inequality |
| `gender_equality` | Gender equity, LGBTQ+, DV, diversity and inclusion |
| `labor_employment` | Employment support, reskilling, NEET, hikikomori |

The knowledge base is optional — both endpoints degrade gracefully if the BQ table does not exist or the embedding call fails.

---

## Setup

### Prerequisites

- Python 3.12+
- A GCP project with BigQuery API enabled
- An Anthropic API key
- (For knowledge RAG) Vertex AI API enabled + populated `isvd_sdi.knowledge_chunks` table

### Environment variables

```bash
cp .env.example .env
# Edit .env with your values
```

Required:
- `GCP_PROJECT_ID` — your GCP project ID
- `ANTHROPIC_API_KEY` — your Anthropic API key

For Vertex AI embeddings, authenticate with:

```bash
gcloud auth application-default login
```

### Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
```

Open the interactive API docs at [http://localhost:8080/docs](http://localhost:8080/docs).

---

## Deployment (Cloud Run)

```bash
# Build and push container
gcloud builds submit --tag gcr.io/$GCP_PROJECT_ID/npo-ai-tools

# Deploy
gcloud run deploy npo-ai-tools \
  --image gcr.io/$GCP_PROJECT_ID/npo-ai-tools \
  --region asia-northeast1 \
  --set-env-vars GCP_PROJECT_ID=$GCP_PROJECT_ID \
  --set-secrets ANTHROPIC_API_KEY=anthropic-api-key:latest \
  --allow-unauthenticated
```

BigQuery tables (`isvd_sdi.simple_assessments` and `isvd_sdi.logic_models`) are created automatically on the first request if they do not exist.

---

## License

MIT License — see [LICENSE](./LICENSE)

---

## Author

Naoya Yokota / [ISVD](https://isvd.or.jp) (一般社団法人社会構想デザイン機構)
