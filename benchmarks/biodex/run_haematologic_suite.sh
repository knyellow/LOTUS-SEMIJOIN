#!/usr/bin/env bash
# Keep the blood-panel launcher entry point used by existing runbooks.
exec bash "$(dirname "$0")/run_biodex_suite.sh" haematologic "$@"
