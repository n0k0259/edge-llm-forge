"""Tests for privacy audit logging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from edge_llm_forge.privacy.audit import AuditLogger


@pytest.fixture
def audit_log_path(tmp_path: Path) -> Path:
    """Temporary audit log path."""
    return tmp_path / "audit" / "test_audit.jsonl"


def test_audit_logger_init_creates_parent_directory(audit_log_path):
    """Test AuditLogger creates parent directory if it doesn't exist."""
    assert not audit_log_path.parent.exists()

    logger = AuditLogger(audit_log_path)

    assert audit_log_path.parent.exists()
    assert logger.log_path == audit_log_path


def test_log_operation_writes_to_file(audit_log_path):
    """Test log_operation writes entry to file."""
    logger = AuditLogger(audit_log_path)

    logger.log_operation(
        operation="pseudonymize",
        entity_count=3,
        strategy="hash",
    )

    # Verify file exists and has content
    assert audit_log_path.exists()
    content = audit_log_path.read_text()
    assert len(content) > 0

    # Parse JSON line
    entry = json.loads(content.strip())
    assert entry["operation"] == "pseudonymize"
    assert entry["entity_count"] == 3
    assert entry["strategy"] == "hash"
    assert "timestamp" in entry


def test_log_operation_with_metadata(audit_log_path):
    """Test log_operation includes additional metadata."""
    logger = AuditLogger(audit_log_path)

    metadata = {
        "user_id": "test-user",
        "session_id": "session-123",
        "entity_types": ["PERSON", "EMAIL"],
    }

    logger.log_operation(
        operation="detect",
        entity_count=2,
        strategy="replace",
        metadata=metadata,
    )

    # Read and parse entry
    entry = json.loads(audit_log_path.read_text().strip())
    assert entry["user_id"] == "test-user"
    assert entry["session_id"] == "session-123"
    assert entry["entity_types"] == ["PERSON", "EMAIL"]


def test_log_multiple_operations(audit_log_path):
    """Test logging multiple operations."""
    logger = AuditLogger(audit_log_path)

    logger.log_operation("detect", 1, "hash")
    logger.log_operation("pseudonymize", 2, "replace")
    logger.log_operation("detect", 0, "redact")

    # Read all lines
    lines = audit_log_path.read_text().strip().split("\n")
    assert len(lines) == 3

    # Parse and verify
    entries = [json.loads(line) for line in lines]
    assert entries[0]["operation"] == "detect"
    assert entries[0]["entity_count"] == 1
    assert entries[1]["operation"] == "pseudonymize"
    assert entries[1]["entity_count"] == 2
    assert entries[2]["operation"] == "detect"
    assert entries[2]["entity_count"] == 0


def test_get_audit_trail_reads_entries(audit_log_path):
    """Test get_audit_trail reads back log entries."""
    logger = AuditLogger(audit_log_path)

    # Log some operations
    logger.log_operation("op1", 1, "hash")
    logger.log_operation("op2", 2, "replace")
    logger.log_operation("op3", 3, "redact")

    # Read back
    trail = logger.get_audit_trail()

    assert len(trail) == 3
    # Should be in reverse order (most recent first)
    assert trail[0]["operation"] == "op3"
    assert trail[1]["operation"] == "op2"
    assert trail[2]["operation"] == "op1"


def test_get_audit_trail_with_limit(audit_log_path):
    """Test get_audit_trail respects limit parameter."""
    logger = AuditLogger(audit_log_path)

    # Log 5 operations
    for i in range(5):
        logger.log_operation(f"op{i}", i, "hash")

    # Get only 3 most recent
    trail = logger.get_audit_trail(limit=3)

    assert len(trail) == 3
    assert trail[0]["operation"] == "op4"  # Most recent
    assert trail[1]["operation"] == "op3"
    assert trail[2]["operation"] == "op2"


def test_get_audit_trail_empty_log(audit_log_path):
    """Test get_audit_trail with no log file."""
    logger = AuditLogger(audit_log_path)

    trail = logger.get_audit_trail()

    assert trail == []


def test_get_audit_trail_preserves_all_fields(audit_log_path):
    """Test get_audit_trail preserves all logged fields."""
    logger = AuditLogger(audit_log_path)

    metadata = {"key1": "value1", "key2": 42}
    logger.log_operation("test_op", 5, "hash", metadata=metadata)

    trail = logger.get_audit_trail()

    assert len(trail) == 1
    entry = trail[0]
    assert entry["operation"] == "test_op"
    assert entry["entity_count"] == 5
    assert entry["strategy"] == "hash"
    assert entry["key1"] == "value1"
    assert entry["key2"] == 42
    assert "timestamp" in entry


def test_clear_removes_log_file(audit_log_path):
    """Test clear removes the audit log file."""
    logger = AuditLogger(audit_log_path)

    # Create some entries
    logger.log_operation("op1", 1, "hash")
    logger.log_operation("op2", 2, "replace")
    assert audit_log_path.exists()

    # Clear
    logger.clear()

    assert not audit_log_path.exists()
    # get_audit_trail should return empty list
    assert logger.get_audit_trail() == []


def test_clear_on_nonexistent_log(audit_log_path):
    """Test clear doesn't error when log doesn't exist."""
    logger = AuditLogger(audit_log_path)

    # Call clear without creating log
    logger.clear()  # Should not raise


def test_log_operation_appends_to_existing_log(audit_log_path):
    """Test log_operation appends to existing log file."""
    logger = AuditLogger(audit_log_path)

    # First operation
    logger.log_operation("op1", 1, "hash")
    trail1 = logger.get_audit_trail()

    # Second operation (should append)
    logger.log_operation("op2", 2, "replace")
    trail2 = logger.get_audit_trail()

    assert len(trail1) == 1
    assert len(trail2) == 2
    assert trail2[0]["operation"] == "op2"
    assert trail2[1]["operation"] == "op1"


def test_multiple_loggers_same_file(audit_log_path):
    """Test multiple logger instances can write to same file."""
    logger1 = AuditLogger(audit_log_path)
    logger2 = AuditLogger(audit_log_path)

    logger1.log_operation("op1", 1, "hash")
    logger2.log_operation("op2", 2, "replace")

    # Both should see all entries
    trail1 = logger1.get_audit_trail()
    trail2 = logger2.get_audit_trail()

    assert len(trail1) == 2
    assert len(trail2) == 2
    assert trail1 == trail2


def test_log_operation_with_empty_metadata(audit_log_path):
    """Test log_operation with empty metadata dict."""
    logger = AuditLogger(audit_log_path)

    logger.log_operation("op", 1, "hash", metadata={})

    trail = logger.get_audit_trail()
    assert len(trail) == 1
    # Should have base fields only
    assert "operation" in trail[0]
    assert "entity_count" in trail[0]
    assert "strategy" in trail[0]
    assert "timestamp" in trail[0]
