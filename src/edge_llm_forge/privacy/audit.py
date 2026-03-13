"""Privacy operation audit logging."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class AuditLogger:
    """Log privacy operations for compliance and debugging."""

    def __init__(self, log_path: Path):
        """Initialize audit logger.

        Args:
            log_path: Path to audit log file (JSONL format)
        """
        self.log_path = Path(log_path)
        # Ensure parent directory exists
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_operation(
        self,
        operation: str,
        entity_count: int,
        strategy: str,
        metadata: dict | None = None,
    ) -> None:
        """Log a privacy operation.

        Args:
            operation: Type of operation (e.g., "pseudonymize", "detect")
            entity_count: Number of entities processed
            strategy: Strategy used (e.g., "hash", "replace", "redact")
            metadata: Additional metadata to include in log entry
        """
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "operation": operation,
            "entity_count": entity_count,
            "strategy": strategy,
        }

        # Merge additional metadata
        if metadata:
            entry.update(metadata)

        # Append to log file
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_audit_trail(self, limit: int | None = None) -> list[dict]:
        """Read audit trail entries.

        Args:
            limit: Maximum number of entries to return (most recent first)

        Returns:
            List of audit log entries as dictionaries
        """
        if not self.log_path.exists():
            return []

        entries = []
        with open(self.log_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))

        # Return most recent first
        entries.reverse()

        if limit is not None:
            entries = entries[:limit]

        return entries

    def clear(self) -> None:
        """Clear the audit log."""
        if self.log_path.exists():
            self.log_path.unlink()
