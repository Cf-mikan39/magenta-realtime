#!/usr/bin/env python3
"""Saved generation logs only; explicit --allow-main for completed user Main."""
import sys
from h1_performance_check import main
if __name__=='__main__':
    raise SystemExit(main(['--extract',*sys.argv[1:]]))
