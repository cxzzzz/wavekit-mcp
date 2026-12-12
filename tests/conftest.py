"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def temp_vcd_file():
    """Create a minimal valid VCD file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcd", delete=False) as f:
        f.write(
            """$timescale 1ns $end
$scope module tb $end
$var wire 1 a clk $end
$var wire 8 b data [7:0] $end
$upscope $end
$enddefinitions $end
#0
0a
b00000000 b
#10
1a
#20
0a
b00000101 b
#30
1a
#40
0a
b00001010 b
#50
1a
"""
        )
        path = f.name
    yield path
    Path(path).unlink(missing_ok=True)
