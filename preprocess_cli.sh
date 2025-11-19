#!/bin/bash
# Convenience wrapper for the preprocessing CLI
# Usage: ./preprocess_cli.sh --dataset FD001 --rul-cap 125

cd "$(dirname "$0")"
PYTHONPATH=src python -m predictive_maintenance.data.preprocess "$@"
