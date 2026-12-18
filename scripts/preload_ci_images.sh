#!/usr/bin/env bash
# Keep the Docker Hub names used by Testcontainers, Compose and the liveness checks.
set -euo pipefail

# Pin Docker Hub's multi-platform manifest so both registries must supply the same image.
for image in "$@"; do
  case "$image" in
    chrislusf/seaweedfs:4.47) digest=sha256:ce9e796f1fe6f06968f4c04bdaf8f678dad9c8acdfef3d244133d71bfa6bf882 ;;
    library/postgres:16-alpine) digest=sha256:32d89e53fae4fdd5b1dfc4d5b3bab30ddc63bc11828467ac89f80e4fcb9ae585 ;;
    library/postgres:17) digest=sha256:2c8b5bd9fc09bfde001dd6a6f7cd19294a20be098d555b64c945a1de8a233a49 ;;
    library/postgres:17-alpine) digest=sha256:af0fdbc877fc571fd90e131fc083cd84b6ab35e2123a34192592c016cffb8428 ;;
    library/python:3.14-slim) digest=sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e ;;
    library/redis:7) digest=sha256:6b645a37f49b0546582468706b32e71a8b7fbb5ba4583d0f9e27a8004716b738 ;;
    library/redis:7-alpine) digest=sha256:7f7d30b7fdd09467bac58198a1f166dd69789d348d4fe859cccb20e0cf287fbe ;;
    moby/buildkit:buildx-stable-1) digest=sha256:806a47f64ca083ba5729962932a9a5221cce2caf09948e20e671161835091f0c ;;
    testcontainers/ryuk:0.8.1) digest=sha256:bf3f74a47dee0acda89aba4b2fc9c7fdcf994a084db02a2d06566f07baae022e ;;
    *) echo "No CI digest pinned for $image" >&2; exit 1 ;;
  esac

  ref="${image%:*}@$digest"
  source_image="mirror.gcr.io/$ref"
  if ! docker pull --quiet "$source_image" >&2; then
    source_image="docker.io/$ref"
    docker pull --quiet "$source_image" >&2
  fi
  docker tag "$source_image" "docker.io/$image"
  # setup-buildx-action pulls again, so it needs the verified reference too.
  echo "$source_image"
done
