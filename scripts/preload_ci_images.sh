#!/usr/bin/env bash
# Keep the Docker Hub names used by Testcontainers, Compose and the liveness checks.
set -euo pipefail

for image in "$@"; do
  if docker pull --quiet "mirror.gcr.io/$image"; then
    docker tag "mirror.gcr.io/$image" "docker.io/$image"
  else
    docker pull --quiet "docker.io/$image"
  fi
done
