"""Logic Model generation endpoint

POST /api/logic-model/generate
  - Problem description → Claude Sonnet logic model generation
  - 5-layer structure: Goal / Outcomes (with KPIs) / Outputs / Activities / Inputs
  - Also generates a Mermaid diagram and causal hypothesis text
  - Results saved to BigQuery `isvd_sdi.logic_models`

BQ dataset: {GCP_PROJECT_ID}.isvd_sdi (shared with SDI, auto-created on first run)
"""
import hashlib
import json
import logging
import re
import threading
import uuid
from datetime import datetime
from typing import Annotated

import anthropic
from fastapi import APIRouter, HTTPException, Request
from google.cloud import bigquery
from pydantic import BaseModel, Field

from config import ANTHROPIC_API_KEY, JST, PROJECT_ID, SONNET_MODEL
from db import get_bq_client
from lib.knowledge_retrieval import build_knowledge_context, infer_domains, retrieve_knowledge
from rate_limit import limiter

logger = logging.getLogger(__name__)

router = APIRouter()

LM_DATASET = "isvd_sdi"
LM_TABLE = "logic_models"
LM_TABLE_REF = f"{PROJECT_ID}.{LM_DATASET}.{LM_TABLE}"
MODEL_VERSION = "1.0"

# Anthropic client singleton
_anthropic_client: anthropic.Anthropic | None = None

# Table initialization flag (thread-safe)
_table_ready = False
_table_lock = threading.Lock()


def _get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic_client


# ============================================================
# Pydantic models
# ============================================================

class LogicModelGenerateRequest(BaseModel):
    # Organization / project info (optional)
    org_name: str = Field("", max_length=100, description="Organization name (optional)")
    project_name: str = Field("", max_length=100, description="Project name (optional)")

    # Problem description (required)
    description: str = Field(
        ..., min_length=20, max_length=1000,
        description="Problem / background / current situation (20–1000 chars)"
    )

    # Optional inputs (improve output quality when provided)
    goal_input: str = Field(
        "", max_length=200,
        description="Desired goal / impact (optional)"
    )
    activities_input: list[Annotated[str, Field(max_length=200)]] = Field(
        default=[],
        description="Existing or planned activities (optional, up to 10 items, 200 chars each)",
        max_length=10,
    )

    # Metadata
    is_public: bool = Field(False, description="Consent for anonymized aggregation / research use")
    referral_source: str = Field("", max_length=50, description="Traffic source")


# ============================================================
# Claude prompt
# ============================================================

LM_SYSTEM_PROMPT = """あなたはロジックモデル設計の専門家AIです。
提供された社会課題・事業説明から、以下の5層構造のロジックモデルを生成してください。

【ロジックモデルの5層構造】
1. Inputs（インプット）: 事業に投入するリソース（人・金・物・情報・パートナーシップ）
2. Activities（活動）: 具体的に行うこと・提供するサービス
3. Outputs（アウトプット）: 活動によって生み出される直接的な産出物・提供回数
4. Outcomes（アウトカム）: 受益者や地域に起きる変化（行動・状況・能力の変化）
5. Goal/Impact（ゴール）: 最終的に目指す社会的変化・インパクト

【KPI設計の原則】
- Outcomes の各項目には定量的なKPIを設定する
- KPIは「何を・どのように測るか」が明確な指標にする
- 例: ✅「月あたり外出回数（人/月）」 ❌「満足度向上」

【Mermaid図の形式】
graph LR
  subgraph Inputs
    I1[リソース1]
    I2[リソース2]
  end
  subgraph Activities
    A1[活動1]
    A2[活動2]
  end
  subgraph Outputs
    O1[産出物1]
  end
  subgraph Outcomes
    R1[変化1]
    R2[変化2]
  end
  G[ゴール・インパクト]
  I1 --> A1
  I2 --> A1
  I2 --> A2
  A1 --> O1
  A2 --> O1
  O1 --> R1
  O1 --> R2
  R1 --> G
  R2 --> G

【出力形式】
以下のJSONのみを返してください。前後に説明文・コードブロックは不要です。

{
  "goal": "最終的に目指す社会的変化・インパクト（1文、50字以内）",
  "outcomes": [
    {"label": "受益者・地域に起きる変化（30字以内）", "kpi": "測定指標（20字以内）"},
    {"label": "変化2", "kpi": "測定指標2"}
  ],
  "outputs": [
    {"label": "活動による直接的な産出物（30字以内）"},
    {"label": "産出物2"}
  ],
  "activities": [
    {"label": "具体的な活動（25字以内）"},
    {"label": "活動2"}
  ],
  "inputs": [
    {"label": "投入リソース（20字以内）"},
    {"label": "リソース2"}
  ],
  "mermaid": "graph LR\n  subgraph Inputs\n    ...",
  "hypothesis": "なぜこの活動がこの変化をもたらすのかの因果仮説（100〜200字の1段落）",
  "kpi_guide": "この事業のKPI測定で最も重要な2〜3点のアドバイス（100字以内）"
}

各層の件数の目安:
- Inputs: 3〜5件
- Activities: 3〜5件
- Outputs: 2〜4件
- Outcomes: 2〜4件（各KPI付き）
- Goal: 1件

【参考情報の活用】
ユーザーメッセージに「【参考: 関連する評価フレームワーク・事例・統計】」が含まれる場合、
KPI設計・仮説・kpi_guide の根拠として積極的に活用すること。
特に類似事業の先行事例・測定指標・統計データがあれば、
それを参考にしたことを hypothesis または kpi_guide 内で示すことが望ましい。
ただし参考情報に引きずられず、入力内容への適合を常に優先すること。"""


def _build_user_prompt(req: LogicModelGenerateRequest) -> str:
    lines = []
    if req.org_name:
        lines.append(f"【組織名】{req.org_name}")
    if req.project_name:
        lines.append(f"【事業名】{req.project_name}")
    lines.append(f"\n【課題・背景・現状】\n{req.description}")
    if req.goal_input:
        lines.append(f"\n【目指すゴール（ユーザー指定）】\n{req.goal_input}")
    if req.activities_input:
        lines.append("\n【既存の活動（ユーザー指定）】")
        for act in req.activities_input:
            lines.append(f"- {act}")
    return "\n".join(lines)


# ============================================================
# BQ table initialization
# ============================================================

def _ensure_bq_table():
    """Create isvd_sdi.logic_models table if it does not exist."""
    global _table_ready
    if _table_ready:
        return
    with _table_lock:
        if _table_ready:
            return

        bq = get_bq_client()

        # Dataset may already exist (created by sdi.py)
        dataset_ref = bigquery.DatasetReference(PROJECT_ID, LM_DATASET)
        try:
            bq.get_dataset(dataset_ref)
        except Exception:
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = "asia-northeast1"
            bq.create_dataset(dataset, exists_ok=True)
            logger.info("BQ dataset created: %s", LM_DATASET)

        ddl = f"""
CREATE TABLE IF NOT EXISTS `{LM_TABLE_REF}` (
  model_id          STRING    NOT NULL,
  model_version     STRING    NOT NULL,

  org_name          STRING,
  project_name      STRING,
  description       STRING    NOT NULL,
  goal_input        STRING,
  activities_input  JSON,

  lm_goal           STRING,
  lm_outcomes       JSON,
  lm_outputs        JSON,
  lm_activities     JSON,
  lm_inputs         JSON,

  mermaid_diagram   STRING,
  hypothesis        STRING,
  kpi_guide         STRING,

  is_public         BOOL,
  created_at        TIMESTAMP NOT NULL,
  ip_hash           STRING,
  referral_source   STRING
)"""
        bq.query(ddl).result()
        logger.info("BQ table ready: %s", LM_TABLE_REF)
        _table_ready = True


# ============================================================
# Endpoint
# ============================================================

@router.post("/generate")
@limiter.limit("10/hour")
async def logic_model_generate(body: LogicModelGenerateRequest, request: Request):
    """Logic model generation: problem description → 5-layer structure + Mermaid + causal hypothesis

    - Rate limit: 10 requests per hour per IP
    - BQ save is best-effort (failure does not affect response)
    """
    # 1. Initialize BQ table (first call only)
    try:
        _ensure_bq_table()
    except Exception as e:
        logger.warning("BQ table init failed (continuing): %s", e)

    created_at = datetime.now(JST)

    # 2. Knowledge base retrieval (best-effort)
    query_text = f"{body.description} {body.goal_input}"
    domains = infer_domains(query_text)
    knowledge_context = ""
    try:
        chunks = retrieve_knowledge(query_text, domains=domains or None, top_k=4)
        knowledge_context = build_knowledge_context(chunks)
    except Exception as e:
        logger.warning("Knowledge retrieval failed (continuing without): %s", e)

    # 3. Claude API logic model generation
    raw_text = ""
    try:
        client = _get_anthropic_client()
        user_content = _build_user_prompt(body)
        if knowledge_context:
            user_content = knowledge_context + "\n\n---\n\n" + user_content
        response = client.messages.create(
            model=SONNET_MODEL,
            max_tokens=2000,
            system=LM_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        raw_text = response.content[0].text.strip()

        # Strip code block if present
        m = re.search(r"```(?:json)?\s*\n?(.*?)```", raw_text, re.DOTALL)
        if m:
            raw_text = m.group(1).strip()

        result = json.loads(raw_text)

    except json.JSONDecodeError as e:
        logger.error("LogicModel JSON parse error: %s | raw: %.200s", e, raw_text)
        raise HTTPException(
            status_code=502,
            detail="ロジックモデルの生成に失敗しました。しばらくしてから再試行してください。",
        )
    except Exception as e:
        logger.error("LogicModel Claude API error: %s", e)
        raise HTTPException(
            status_code=502,
            detail="AI処理中にエラーが発生しました。",
        )

    # 4. Structure validation
    for field in ("goal", "outcomes", "outputs", "activities", "inputs", "mermaid", "hypothesis"):
        if field not in result:
            logger.error("LogicModel missing field '%s' | raw: %.200s", field, raw_text)
            raise HTTPException(
                status_code=502,
                detail="ロジックモデルの生成に失敗しました。しばらくしてから再試行してください。",
            )

    if not isinstance(result.get("goal"), str):
        logger.error("LogicModel type error: goal not str | raw: %.200s", raw_text)
        raise HTTPException(
            status_code=502,
            detail="ロジックモデルの生成に失敗しました。しばらくしてから再試行してください。",
        )

    for list_field in ("outcomes", "outputs", "activities", "inputs"):
        if not isinstance(result.get(list_field), list):
            logger.error("LogicModel type error: '%s' not list | raw: %.200s", list_field, raw_text)
            raise HTTPException(
                status_code=502,
                detail="ロジックモデルの生成に失敗しました。しばらくしてから再試行してください。",
            )

    # 5. BQ save
    model_id = f"LM-{created_at.strftime('%Y%m%d')}-{str(uuid.uuid4())[:8].upper()}"
    ip = request.client.host if request.client else ""
    ip_hash = hashlib.sha256(ip.encode()).hexdigest()[:16] if ip else ""

    row = {
        "model_id": model_id,
        "model_version": MODEL_VERSION,
        "org_name": body.org_name or None,
        "project_name": body.project_name or None,
        "description": body.description,
        "goal_input": body.goal_input or None,
        "activities_input": json.dumps(body.activities_input, ensure_ascii=False) if body.activities_input else None,
        "lm_goal": result.get("goal"),
        "lm_outcomes": json.dumps(result.get("outcomes", []), ensure_ascii=False),
        "lm_outputs": json.dumps(result.get("outputs", []), ensure_ascii=False),
        "lm_activities": json.dumps(result.get("activities", []), ensure_ascii=False),
        "lm_inputs": json.dumps(result.get("inputs", []), ensure_ascii=False),
        "mermaid_diagram": result.get("mermaid"),
        "hypothesis": result.get("hypothesis"),
        "kpi_guide": result.get("kpi_guide"),
        "is_public": body.is_public,
        "created_at": created_at.isoformat(),
        "ip_hash": ip_hash,
        "referral_source": body.referral_source or None,
    }

    try:
        bq = get_bq_client()
        errors = bq.insert_rows_json(LM_TABLE_REF, [row])
        if errors:
            logger.error("LogicModel BQ insert errors: %s", errors)
        else:
            logger.info("LogicModel saved: %s", model_id)
    except Exception as e:
        logger.error("LogicModel BQ insert error: %s", e)

    # 6. Response
    return {
        "model_id": model_id,
        "goal": result.get("goal"),
        "outcomes": result.get("outcomes", []),
        "outputs": result.get("outputs", []),
        "activities": result.get("activities", []),
        "inputs": result.get("inputs", []),
        "mermaid": result.get("mermaid"),
        "hypothesis": result.get("hypothesis"),
        "kpi_guide": result.get("kpi_guide"),
    }
