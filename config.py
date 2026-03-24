"""Configuration for NPO AI Tools."""
import os
from datetime import timezone, timedelta

# Timezone
JST = timezone(timedelta(hours=9))

# GCP
PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "")

# Anthropic (Claude API)
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Claude model names
SONNET_MODEL = os.environ.get("ANTHROPIC_SONNET_MODEL", "claude-sonnet-4-6")
