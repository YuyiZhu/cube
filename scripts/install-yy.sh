#!/usr/bin/env bash
# Backward-compatible entry point for existing installation commands.
exec bash "$(dirname "$0")/install.sh" "$@"
