"""Knowledge base retrieval module

Fetches vector-similar chunks from BQ isvd_sdi.knowledge_chunks and
builds context strings for injection into Claude prompts.

Embedding model : Vertex AI text-embedding-004 (768-dim, multilingual)
Search method   : BQ ML.DISTANCE (COSINE similarity)
"""
import concurrent.futures
import logging
import threading
from typing import Optional

from google import genai
from google.genai import types
from google.cloud import bigquery

from config import PROJECT_ID
from db import get_bq_client

logger = logging.getLogger(__name__)

KB_DATASET = "isvd_sdi"
KB_TABLE = "knowledge_chunks"
KB_TABLE_REF = f"{PROJECT_ID}.{KB_DATASET}.{KB_TABLE}"
EMBEDDING_MODEL = "text-embedding-004"
EMBEDDING_LOCATION = "asia-northeast1"
EMBEDDING_DIMS = 768

# Vertex AI genai client (singleton)
_genai_client: genai.Client | None = None
_genai_lock = threading.Lock()


def _get_genai_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        with _genai_lock:
            if _genai_client is None:
                _genai_client = genai.Client(
                    vertexai=True,
                    project=PROJECT_ID,
                    location=EMBEDDING_LOCATION,
                )
    return _genai_client


# ============================================================
# Domain inference
# ============================================================

# Keyword → domain mapping (Japanese NPO/social sector vocabulary)
_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "elderly_care": [
        "高齢者", "介護", "認知症", "老人", "シニア", "デイサービス", "在宅介護",
        "特別養護", "老健", "見守り", "孤立防止", "外出支援", "生活支援",
    ],
    "disability_welfare": [
        "障害", "障がい", "障碍", "就労支援", "グループホーム", "自立支援",
        "精神障害", "知的障害", "身体障害", "発達障害", "インクルーシブ",
    ],
    "child_education": [
        "子ども", "子供", "児童", "学校", "教育", "保育", "不登校", "学習支援",
        "放課後", "子育て", "育児", "養育", "若者", "ユース", "青少年",
    ],
    "community_development": [
        "まちづくり", "地域", "コミュニティ", "地方創生", "過疎", "空き家",
        "商店街", "町おこし", "移住", "定住", "関係人口", "地域活性",
    ],
    "environment": [
        "環境", "交通", "移動", "公共交通", "脱炭素", "再生可能エネルギー",
        "ゼロカーボン", "廃棄物", "リサイクル", "生態系", "自然保護", "農業",
    ],
    "immigration": [
        "移民", "外国人", "多文化", "国際", "難民", "技能実習", "在留",
        "日本語教育", "共生", "ダイバーシティ",
    ],
    "politics_governance": [
        "行政", "政策", "制度", "法律", "規制", "自治体", "市民参加",
        "民主主義", "ガバナンス", "公共サービス",
    ],
    "healthcare": [
        "医療", "健康", "保健", "病院", "診療", "メンタルヘルス", "精神科",
        "予防医療", "在宅医療", "訪問看護",
    ],
    "poverty_welfare": [
        "貧困", "生活困窮", "ホームレス", "フードバンク", "生活保護",
        "格差", "経済的困難", "支援給付",
    ],
    "gender_equality": [
        "ジェンダー", "女性", "男女平等", "LGBTQ", "DV", "ハラスメント",
        "多様性", "包摂", "フェミニズム",
    ],
    "labor_employment": [
        "就労", "雇用", "労働", "働き方", "ひきこもり", "ニート", "職業訓練",
        "リスキリング", "副業", "フリーランス",
    ],
}


def infer_domains(text: str, max_domains: int = 3) -> list[str]:
    """Infer NPO domains from text using keyword matching.

    Args:
        text: Free-form input text (Japanese or English)
        max_domains: Maximum number of domains to return

    Returns:
        List of domain keys ranked by keyword match count
    """
    scores: dict[str, int] = {}
    text_lower = text.lower()
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[domain] = score
    sorted_domains = sorted(scores, key=lambda d: scores[d], reverse=True)
    return sorted_domains[:max_domains]


# ============================================================
# Embedding generation
# ============================================================

def generate_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    """Convert text to an embedding vector using Vertex AI text-embedding-004.

    Args:
        text: Text to embed
        task_type: RETRIEVAL_DOCUMENT (for storage) / RETRIEVAL_QUERY (for search)

    Returns:
        768-dimensional float list
    """
    client = _get_genai_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    if not response.embeddings:
        raise ValueError(
            f"Embedding API returned empty result (text length={len(text)}, task_type={task_type})"
        )
    return list(response.embeddings[0].values)


# ============================================================
# Knowledge chunk retrieval
# ============================================================

def retrieve_knowledge(
    query: str,
    domains: Optional[list[str]] = None,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve knowledge chunks from BigQuery relevant to the query.

    Args:
        query: User input text
        domains: Optional domain filter (None = all domains)
        top_k: Maximum number of chunks to return

    Returns:
        List of dicts: [{chunk_id, content, domain, source_name, source_type, distance}, ...]
    """
    try:
        # Generate query embedding (10-second timeout)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(generate_embedding, query, "RETRIEVAL_QUERY")
            query_embedding = future.result(timeout=10)
    except concurrent.futures.TimeoutError:
        logger.warning("Embedding generation timed out after 10s")
        return []
    except Exception as e:
        logger.error("Embedding generation failed: %s", e)
        return []

    # Build domain filter clause
    domain_clause = ""
    query_params: list[bigquery.ScalarQueryParameter | bigquery.ArrayQueryParameter] = [
        bigquery.ArrayQueryParameter("query_embedding", "FLOAT64", query_embedding),
    ]
    if domains:
        domain_placeholders = ", ".join(f"@domain_{i}" for i in range(len(domains)))
        domain_clause = f"AND domain IN ({domain_placeholders})"
        for i, d in enumerate(domains):
            query_params.append(bigquery.ScalarQueryParameter(f"domain_{i}", "STRING", d))

    sql = f"""
SELECT
  chunk_id,
  content,
  domain,
  source_name,
  source_type,
  ML.DISTANCE(embedding, @query_embedding, 'COSINE') AS distance
FROM `{KB_TABLE_REF}`
WHERE is_active = TRUE
  {domain_clause}
ORDER BY distance ASC
LIMIT {top_k}
"""
    try:
        bq = get_bq_client()
        job_config = bigquery.QueryJobConfig(query_parameters=query_params)
        results = bq.query(sql, job_config=job_config).result()
        chunks = [dict(row) for row in results]
        logger.info(
            "Knowledge retrieved: %d chunks for query (domains=%s)",
            len(chunks), domains
        )
        return chunks
    except Exception as e:
        logger.error("Knowledge retrieval BQ error: %s", e)
        return []


def build_knowledge_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a prompt-injection context string."""
    if not chunks:
        return ""

    lines = ["【参考: 関連する評価フレームワーク・事例・統計】"]
    for i, c in enumerate(chunks, 1):
        source = c.get("source_name", "不明")
        domain = c.get("domain", "")
        content = c.get("content", "").strip()
        lines.append(f"\n[参考{i}] {source}（{domain}）\n{content}")

    return "\n".join(lines)
