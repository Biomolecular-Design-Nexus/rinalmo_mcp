#!/usr/bin/env python3
"""Compatibility entrypoint for the maintained integration suite."""

from __future__ import annotations

from run_integration_tests import main


if __name__ == "__main__":
    raise SystemExit(main())
