"""SDI (Social Design Index) diagnosis endpoint

POST /api/sdi/diagnose
  - 5 free-text questions → Claude Sonnet 7-axis social impact scoring
  - Results saved to BigQuery `isvd_sdi.simple_assessments`
  - BQ save is best-effort: assessment result is returned even if BQ fails

BQ dataset: {GCP_PROJECT_ID}.isvd_sdi (auto-created on first run)
"""
import hashlib
import json
import logging
import re
import threading
import uuid
from datetime import datetime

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

SDI_DATASET = "isvd_sdi"
SDI_TABLE = "simple_assessments"
SDI_TABLE_REF = f"{PROJECT_ID}.{SDI_DATASET}.{SDI_TABLE}"
ASSESSMENT_VERSION = "1.0"

# 7-axis definitions (used for score normalization)
EXPECTED_AXES = ["structure", "causality", "impact", "feasibility", "reproducibility", "cocreation", "learning"]

# Anthropic client singleton (connection pool reuse)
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

class SDIDiagnoseRequest(BaseModel):
    # Organization info (optional)
    org_name: str = Field("", max_length=100, description="Organization name (optional)")
    project_name: str = Field("", max_length=100, description="Project name (optional)")
    org_type: str = Field("", max_length=20, description="NPO / municipality / company / research / school / other")
    industry: str = Field("", max_length=20, description="welfare / environment / education / community / culture / healthcare / other")
    region: str = Field("", max_length=10, description="Prefecture / region (optional)")
    org_size: str = Field("", max_length=10, description="small(<10) / medium(10-50) / large(50+)")

    # 5 questions (required) — max_length prevents token/cost explosion
    q1: str = Field(..., min_length=10, max_length=500, description="Q1: Social issue you address")
    q2: str = Field(..., min_length=10, max_length=500, description="Q2: Activities / approach")
    q3: str = Field(..., min_length=10, max_length=500, description="Q3: Target change / outcome")
    q4: str = Field(..., min_length=10, max_length=500, description="Q4: Beneficiaries and partners")
    q5: str = Field(..., min_length=10, max_length=500, description="Q5: Track record / reproducibility evidence")

    # Optional
    sdgs_goals: list[int] = Field(default=[], description="SDG goal numbers e.g. [1, 3, 11]")
    is_public: bool = Field(False, description="Consent for anonymized aggregation / research use")
    referral_source: str = Field("", max_length=50, description="Traffic source: organic / adgrants / fieldnote / other")


# ============================================================
# Claude prompt
# ============================================================

SDI_SYSTEM_PROMPT = """あなたはSDI（Social Design Index）評価の専門家AIです。
社会構想の質を以下の7軸で評価し、結果を指定のJSON形式で返してください。
各軸は1.0〜5.0点（0.5刻み）でスコアリングします。

【7軸評価基準】

1. 構造的妥当性 (structure): 課題→活動→成果の因果連鎖が論理的か
   5点: 三層の因果が明確・具体的・検証可能
   3点: 因果はあるが一部曖昧
   1点: 因果が見えない・論理の飛躍がある

2. 因果の明瞭性 (causality): 「なぜその活動でその変化が起きるか」を説明できるか
   5点: メカニズムが具体的に説明されている
   3点: 直感的には理解できるが根拠が薄い
   1点: 相関と因果を混同している

3. 社会的波及性 (impact): 個人・局所を超えて社会全体に広がる構想か
   5点: 制度・文化・構造レベルの変化を視野に入れている
   3点: コミュニティレベルの変化は見えている
   1点: 個人支援に留まっている

4. 実装可能性 (feasibility): 現実に動かせる体制・リソース・計画があるか
   5点: 実績・体制・パートナーシップが揃っている
   3点: 計画はあるがリソースが未確定
   1点: アイデア段階で実装の具体性がない

5. 再現性 (reproducibility): 他の地域・組織でも展開できる設計か
   5点: 移転・横展開のためのモデル化が意識されている
   3点: 地域固有の要素があるが核心は汎用
   1点: 固有条件に強く依存している

6. 共創性 (cocreation): 多様なステークホルダーを巻き込む設計か
   5点: 受益者・行政・企業・専門家など多様な主体が主体的に参画
   3点: 特定パートナーとの連携はある
   1点: 単独実施で他者を「対象」として扱っている

7. 学習・進化性 (learning): フィードバックを取り込んで構想を育てる仕組みがあるか
   5点: PDCAまたは継続的改善の仕組みが設計されている
   3点: 振り返りの意識はあるが仕組みが曖昧
   1点: 固定的で改善の余地が設計されていない

【出力形式】
以下のJSONのみを返してください。前後に説明文・コードブロックは不要です。

{
  "scores": {
    "structure": 3.5,
    "causality": 3.0,
    "impact": 4.0,
    "feasibility": 2.5,
    "reproducibility": 3.0,
    "cocreation": 4.0,
    "learning": 3.0
  },
  "summary": "この構想の全体的な評価（200字以内）",
  "strengths": ["強み1（30字以内）", "強み2（30字以内）"],
  "improvements": [
    {"axis": "feasibility", "score": 2.5, "suggestion": "具体的な改善提案（50字以内）"},
    {"axis": "causality", "score": 3.0, "suggestion": "具体的な改善提案（50字以内）"}
  ],
  "next_step": "今すぐできる次のアクション（100字以内）"
}

improvements はスコアが低い2〜3軸を選んでください。

【参考情報の活用】
ユーザーメッセージに「【参考: 関連する評価フレームワーク・事例・統計】」が含まれる場合、
評価の根拠として積極的に活用し、スコアリングの理由や改善提案に反映させること。
ただし参考情報に引きずられず、入力内容への適合を常に優先すること。"""


def _build_user_prompt(req: SDIDiagnoseRequest) -> str:
    lines = []
    if req.org_name:
        lines.append(f"【組織名】{req.org_name}")
    if req.project_name:
        lines.append(f"【事業名】{req.project_name}")
    lines.append(f"\nQ1. 取り組む社会課題:\n{req.q1}")
    lines.append(f"\nQ2. 活動・アプローチ:\n{req.q2}")
    lines.append(f"\nQ3. 目標とする変化:\n{req.q3}")
    lines.append(f"\nQ4. 受益者・巻き込む主体:\n{req.q4}")
    lines.append(f"\nQ5. 実績・再現性の根拠:\n{req.q5}")
    return "\n".join(lines)


# ============================================================
# BQ table initialization
# ============================================================

def _ensure_bq_table():
    """Create isvd_sdi dataset + simple_assessments table if they do not exist."""
    global _table_ready
    if _table_ready:
        return
    with _table_lock:
        if _table_ready:  # double-checked locking
            return

        bq = get_bq_client()

        # Create dataset
        dataset_ref = bigquery.DatasetReference(PROJECT_ID, SDI_DATASET)
        try:
            bq.get_dataset(dataset_ref)
        except Exception:
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = "asia-northeast1"
            bq.create_dataset(dataset, exists_ok=True)
            logger.info("BQ dataset created: %s", SDI_DATASET)

        # Create table
        ddl = f"""
CREATE TABLE IF NOT EXISTS `{SDI_TABLE_REF}` (
  assessment_id         STRING    NOT NULL,
  assessment_version    STRING    NOT NULL,
  org_name              STRING,
  project_name          STRING,
  org_type              STRING,
  industry              STRING,
  region                STRING,
  org_size              STRING,
  q1                    STRING    NOT NULL,
  q2                    STRING    NOT NULL,
  q3                    STRING    NOT NULL,
  q4                    STRING    NOT NULL,
  q5                    STRING    NOT NULL,
  score_structure       FLOAT64,
  score_causality       FLOAT64,
  score_impact          FLOAT64,
  score_feasibility     FLOAT64,
  score_reproducibility FLOAT64,
  score_cocreation      FLOAT64,
  score_learning        FLOAT64,
  score_total           FLOAT64,
  grade                 STRING,
  summary               STRING,
  strengths             JSON,
  improvements          JSON,
  next_step             STRING,
  sdgs_goals            JSON,
  is_public             BOOL,
  assessed_at           TIMESTAMP NOT NULL,
  ip_hash               STRING,
  referral_source       STRING
)"""
        bq.query(ddl).result()
        logger.info("BQ table ready: %s", SDI_TABLE_REF)
        _table_ready = True


# ============================================================
# Endpoint
# ============================================================

@router.post("/diagnose")
@limiter.limit("10/hour")
async def sdi_diagnose(body: SDIDiagnoseRequest, request: Request):
    """SDI quick diagnosis: 5 questions → Claude evaluation → BQ save → result

    - Rate limit: 10 requests per hour per IP
    - BQ save is best-effort (failure does not affect response)
    """
    # 1. Initialize BQ table (first call only)
    try:
        _ensure_bq_table()
    except Exception as e:
        logger.warning("BQ table init failed (continuing): %s", e)

    # 2. Knowledge base retrieval (best-effort — continue without on failure)
    assessed_at = datetime.now(JST)
    query_text = f"{body.q1} {body.q2} {body.q3} {body.q4} {body.q5}"
    domains = infer_domains(query_text)
    knowledge_context = ""
    try:
        chunks = retrieve_knowledge(query_text, domains=domains or None, top_k=4)
        knowledge_context = build_knowledge_context(chunks)
    except Exception as e:
        logger.warning("Knowledge retrieval failed (continuing without): %s", e)

    # 3. Claude API evaluation
    raw_text = ""
    try:
        client = _get_anthropic_client()
        user_content = _build_user_prompt(body)
        if knowledge_context:
            user_content = knowledge_context + "\n\n---\n\n" + user_content
        response = client.messages.create(
            model=SONNET_MODEL,
            max_tokens=1500,
            system=SDI_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        raw_text = response.content[0].text.strip()

        # Strip code block if present
        m = re.search(r"```(?:json)?\s*\n?(.*?)```", raw_text, re.DOTALL)
        if m:
            raw_text = m.group(1).strip()

        result = json.loads(raw_text)

    except json.JSONDecodeError as e:
        logger.error("SDI JSON parse error: %s | raw: %.200s", e, raw_text)
        raise HTTPException(
            status_code=502,
            detail="AI評価の解析に失敗しました。しばらくしてから再試行してください。",
        )
    except Exception as e:
        logger.error("SDI Claude API error: %s", e)
        raise HTTPException(
            status_code=502,
            detail="AI評価中にエラーが発生しました。",
        )

    # 4. Score aggregation (7 fixed axes — missing axes excluded from average)
    raw_scores = result.get("scores", {})
    if not isinstance(raw_scores, dict):
        logger.error("SDI scores type error: expected dict, got %s | raw: %.200s", type(raw_scores), raw_text)
        raise HTTPException(
            status_code=502,
            detail="AI評価の解析に失敗しました。しばらくしてから再試行してください。",
        )

    scores: dict[str, float] = {}
    for axis in EXPECTED_AXES:
        val = raw_scores.get(axis)
        if isinstance(val, (int, float)):
            scores[axis] = float(val)

    score_total = round(sum(scores.values()) / len(scores), 2) if scores else 0.0
    grade = (
        "A" if score_total >= 4.0
        else "B" if score_total >= 3.0
        else "C" if score_total >= 2.0
        else "D"
    )

    # 5. BQ save
    assessment_id = f"SDI-{assessed_at.strftime('%Y%m%d')}-{str(uuid.uuid4())[:8].upper()}"
    ip = request.client.host if request.client else ""
    ip_hash = hashlib.sha256(ip.encode()).hexdigest()[:16] if ip else ""

    row = {
        "assessment_id": assessment_id,
        "assessment_version": ASSESSMENT_VERSION,
        "org_name": body.org_name or None,
        "project_name": body.project_name or None,
        "org_type": body.org_type or None,
        "industry": body.industry or None,
        "region": body.region or None,
        "org_size": body.org_size or None,
        "q1": body.q1,
        "q2": body.q2,
        "q3": body.q3,
        "q4": body.q4,
        "q5": body.q5,
        "score_structure": scores.get("structure"),
        "score_causality": scores.get("causality"),
        "score_impact": scores.get("impact"),
        "score_feasibility": scores.get("feasibility"),
        "score_reproducibility": scores.get("reproducibility"),
        "score_cocreation": scores.get("cocreation"),
        "score_learning": scores.get("learning"),
        "score_total": score_total,
        "grade": grade,
        "summary": result.get("summary", ""),
        "strengths": json.dumps(result.get("strengths", []), ensure_ascii=False),
        "improvements": json.dumps(result.get("improvements", []), ensure_ascii=False),
        "next_step": result.get("next_step", ""),
        "sdgs_goals": json.dumps(body.sdgs_goals, ensure_ascii=False) if body.sdgs_goals else None,
        "is_public": body.is_public,
        "assessed_at": assessed_at.isoformat(),
        "ip_hash": ip_hash,
        "referral_source": body.referral_source or None,
    }

    try:
        bq = get_bq_client()
        errors = bq.insert_rows_json(SDI_TABLE_REF, [row])
        if errors:
            logger.error("SDI BQ insert errors: %s", errors)
        else:
            logger.info("SDI assessment saved: %s (grade=%s, total=%.2f)", assessment_id, grade, score_total)
    except Exception as e:
        logger.error("SDI BQ insert error: %s", e)

    # 6. Response
    return {
        "assessment_id": assessment_id,
        "scores": scores,
        "score_total": score_total,
        "grade": grade,
        "summary": result.get("summary", ""),
        "strengths": result.get("strengths", []),
        "improvements": result.get("improvements", []),
        "next_step": result.get("next_step", ""),
    }
