"""BigQuery client helper."""
import logging
from google.cloud import bigquery

from config import PROJECT_ID

logger = logging.getLogger(__name__)

_bq_client = None


def get_bq_client() -> bigquery.Client:
    """Return a singleton BigQuery client."""
    global _bq_client
    if _bq_client is None:
        _bq_client = bigquery.Client(project=PROJECT_ID)
    return _bq_client
