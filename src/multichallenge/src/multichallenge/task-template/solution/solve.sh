#!/bin/bash
# Writes a reply that meets the task's criterion. MultiChallenge itself has no
# reference replies.
set -euo pipefail

mkdir -p /app
cp "$(dirname "$0")/reply.txt" /app/reply.txt
