"""Where the operator commands point: the AWS region, the stacks, Supabase.

Shared by import-pdf, recover and delete-user so they cannot drift apart.
"""

from __future__ import annotations

REGION = "us-east-1"
STACKS = ("dev", "prod")
# One Supabase project serves both stacks (environments/*.tfvars).
SUPABASE_URL = "https://beyeaonteiydmxeaykfq.supabase.co"
