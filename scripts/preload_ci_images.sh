#!/usr/bin/env bash
# Keep the Docker Hub names used by Testcontainers, Compose and the liveness checks.
set -euo pipefail

# Print the registry reference that worked for callers that pull again.
for image in "$@"; do
  source_image="mirror.gcr.io/$image"
  if docker pull --quiet "$source_image" >&2; then
    docker tag "$source_image" "docker.io/$image"
  else
    source_image="docker.io/$image"
    docker pull --quiet "$source_image" >&2
  fi
  echo "$source_image"
done
