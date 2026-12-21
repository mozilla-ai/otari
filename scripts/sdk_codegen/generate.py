#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gateway.core.config import API_ROOT

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPEC = REPO_ROOT / "docs" / "public" / "openapi.json"
DEFAULT_OUT_DIR = REPO_ROOT / "dist" / "sdk-codegen"

DEFAULT_SPEC_VERSION = "0.0.0-dev"

CONTROL_PLANE_TAGS: frozenset[str] = frozenset({"keys", "users", "budgets", "pricing", "usage"})


@dataclass(frozen=True)
class LanguageTarget:
    generator: str
    additional_properties: str
    sdk_repo: str
    target_path: str
    inline_module: bool = False


# ``target_path`` is where the codegen workflow drops the client in the SDK repo, matching what each
# SDK's hand-written wiring imports.
TARGETS: dict[str, LanguageTarget] = {
    "python": LanguageTarget(
        generator="python",
        additional_properties="packageName=otari._control_plane",
        sdk_repo="mozilla-ai/otari-sdk-python",
        target_path="src/otari/_control_plane",
    ),
    "typescript": LanguageTarget(
        generator="typescript-fetch",
        # No ``npmName``: that makes typescript-fetch emit a full npm project under ``src/``, but
        # the SDK imports the flat output.
        additional_properties="supportsES6=true,importFileExtension=.js",
        sdk_repo="mozilla-ai/otari-sdk-ts",
        target_path="src/_control_plane",
    ),
    "go": LanguageTarget(
        generator="go",
        additional_properties="packageName=generated,withGoMod=false",
        sdk_repo="mozilla-ai/otari-sdk-go",
        target_path="otari/generated",
    ),
    "rust": LanguageTarget(
        generator="rust",
        additional_properties="packageName=otari-control-plane,library=reqwest",
        sdk_repo="mozilla-ai/otari-sdk-rust",
        target_path="control-plane",
    ),
}

FULL_TARGETS: dict[str, LanguageTarget] = {
    "python": LanguageTarget(
        generator="python",
        additional_properties="packageName=otari._client",
        sdk_repo="mozilla-ai/otari-sdk-python",
        target_path="src/otari/_client",
    ),
    "typescript": LanguageTarget(
        generator="typescript-fetch",
        additional_properties="supportsES6=true,importFileExtension=.js",
        sdk_repo="mozilla-ai/otari-sdk-ts",
        target_path="src/_client",
    ),
    "go": LanguageTarget(
        generator="go",
        # Go enum constants share the package namespace, so enums with a common value (VALID,
        # EXPIRED) redeclare it without ``enumClassPrefix``.
        additional_properties="packageName=client,withGoMod=false,enumClassPrefix=true",
        sdk_repo="mozilla-ai/otari-sdk-go",
        target_path="otari/client",
    ),
    "rust": LanguageTarget(
        generator="rust",
        additional_properties="packageName=otari-client,library=reqwest",
        sdk_repo="mozilla-ai/otari-sdk-rust",
        # The SDK's ``src/lib.rs`` declares ``mod _client`` and re-exports ``apis`` and ``models``
        # at the crate root for the generated ``crate::`` paths.
        target_path="src/_client",
        inline_module=True,
    ),
}


_RUST_MODULE_HEADER = """\
//! OpenAPI-generated typed core. This module is produced by the otari codegen
//! pipeline (scripts/sdk_codegen) and is not hand-edited; the lint allowances
//! below exempt it from the SDK crate's strict lints, which it escaped when it
//! lived in its own crate. Do not add hand-written code here.
#![allow(unused_imports)]
#![allow(dead_code)]
// Schemas whose names carry their defining module (Pydantic disambiguates
// duplicate class names that way, e.g. anthropic__types__thinking_block__
// ThinkingBlock) generate module names with double underscores, which rustc's
// non_snake_case lint rejects under the SDK crate's -D warnings.
#![allow(non_snake_case)]
#![allow(clippy::all)]
#![allow(clippy::pedantic)]
#![allow(clippy::nursery)]

"""


# This typescript-fetch version's models import ``mapValues`` from ``runtime`` but its runtime
# template omits it.
_TS_MAPVALUES = """
// Added by sdk_codegen post-processing: the generated models import `mapValues`
// from runtime, but this generator version omits it.
export function mapValues(data: any, fn: (item: any) => any) {
  return Object.keys(data).reduce(
    (acc, key) => ({ ...acc, [key]: fn(data[key]) }),
    {} as Record<string, any>,
  );
}
"""


def _collect_schema_refs(node: Any, acc: set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
            acc.add(ref.rsplit("/", 1)[-1])
        for value in node.values():
            _collect_schema_refs(value, acc)
    elif isinstance(node, list):
        for item in node:
            _collect_schema_refs(item, acc)


def filter_spec(spec: dict[str, Any], tags: frozenset[str]) -> dict[str, Any]:
    paths: dict[str, Any] = spec.get("paths", {})
    kept_paths: dict[str, Any] = {}
    for path, methods in paths.items():
        kept_methods: dict[str, Any] = {}
        for method, operation in methods.items():
            if not isinstance(operation, dict):
                continue
            op_tags = operation.get("tags", [])
            if isinstance(op_tags, list) and tags.intersection(op_tags):
                kept_methods[method] = operation
        if kept_methods:
            kept_paths[path] = kept_methods

    all_schemas: dict[str, Any] = spec.get("components", {}).get("schemas", {})
    needed: set[str] = set()
    _collect_schema_refs(kept_paths, needed)
    queue: list[str] = list(needed)
    while queue:
        name = queue.pop()
        schema = all_schemas.get(name)
        if schema is None:
            continue
        found: set[str] = set()
        _collect_schema_refs(schema, found)
        for ref_name in found:
            if ref_name not in needed:
                needed.add(ref_name)
                queue.append(ref_name)

    kept_schemas = {name: all_schemas[name] for name in sorted(needed) if name in all_schemas}

    filtered: dict[str, Any] = {key: value for key, value in spec.items() if key not in {"paths", "components"}}
    filtered["paths"] = kept_paths
    components = {key: value for key, value in spec.get("components", {}).items() if key != "schemas"}
    components["schemas"] = kept_schemas
    filtered["components"] = components
    return filtered


def _flatten_content_part_unions(schemas: dict[str, Any]) -> None:
    """The generated Python models build a content part's nested union wrapper without choosing a
    member, so every part serializes as null.
    """
    free_form = {"$ref": f"#/components/schemas/{_FREE_FORM_OBJECT}"}
    flattened = False
    for name, body in schemas.items():
        if not name.startswith("MSG_"):
            continue
        content = body.get("properties", {}).get("content")
        for member in content.get("anyOf", []) if isinstance(content, dict) else []:
            items = member.get("items") if isinstance(member, dict) else None
            if member.get("type") == "array" and isinstance(items, dict) and "anyOf" in items:
                member["items"] = free_form
                flattened = True
    if flattened:
        schemas[_FREE_FORM_OBJECT] = {"type": "object", "additionalProperties": True}


def _flatten_message_content_blocks(schemas: dict[str, Any]) -> None:
    """``MessageResponse.content`` is a large union with no discriminator that typescript-fetch and
    rust fold into one model, so any block fails.
    """
    content = schemas.get("MessageResponse", {}).get("properties", {}).get("content")
    if isinstance(content, dict) and content.get("type") == "array":
        items = content.get("items")
        if isinstance(items, dict) and ("anyOf" in items or "oneOf" in items):
            content["items"] = {"$ref": f"#/components/schemas/{_FREE_FORM_OBJECT}"}
            schemas[_FREE_FORM_OBJECT] = {"type": "object", "additionalProperties": True}


def enrich_spec(spec: dict[str, Any]) -> dict[str, Any]:
    from any_llm.types.batch import Batch
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionChunk,
        CreateEmbeddingResponse,
    )
    from any_llm.types.image import ImagesResponse
    from any_llm.types.messages import MessageResponse
    from any_llm.types.rerank import RerankResponse
    from openai.types.chat import ChatCompletionMessageParam
    from pydantic import TypeAdapter

    schemas: dict[str, Any] = spec.setdefault("components", {}).setdefault("schemas", {})

    def absorb(js: dict[str, Any], prefix: str) -> dict[str, Any]:
        for name, body in js.pop("$defs", {}).items():
            schemas[f"{prefix}_{name}"] = body
        return js

    # Serialization mode reflects what the gateway emits: any-llm's ``Reasoning`` accepts an object
    # on input but serializes as a string.
    schemas["ChatCompletion"] = absorb(
        ChatCompletion.model_json_schema(mode="serialization", ref_template="#/components/schemas/CC_{model}"),
        "CC",
    )
    schemas["ChatCompletionChunk"] = absorb(
        ChatCompletionChunk.model_json_schema(mode="serialization", ref_template="#/components/schemas/CCK_{model}"),
        "CCK",
    )
    msgs = absorb(
        TypeAdapter(list[ChatCompletionMessageParam]).json_schema(ref_template="#/components/schemas/MSG_{model}"),
        "MSG",
    )
    schemas["ChatMessageInput"] = msgs.get("items", {})
    _flatten_content_part_unions(schemas)

    # Speech returns binary audio and transcription's shape varies by response_format with a hand-
    # written upload, so audio stays opaque.
    schemas["MessageResponse"] = absorb(
        MessageResponse.model_json_schema(mode="serialization", ref_template="#/components/schemas/MR_{model}"),
        "MR",
    )
    _flatten_message_content_blocks(schemas)
    schemas["RerankResponse"] = absorb(
        RerankResponse.model_json_schema(mode="serialization", ref_template="#/components/schemas/RR_{model}"),
        "RR",
    )
    schemas["CreateEmbeddingResponse"] = absorb(
        CreateEmbeddingResponse.model_json_schema(
            mode="serialization", ref_template="#/components/schemas/EMB_{model}"
        ),
        "EMB",
    )
    schemas["ImagesResponse"] = absorb(
        ImagesResponse.model_json_schema(mode="serialization", ref_template="#/components/schemas/IMG_{model}"),
        "IMG",
    )

    schemas["BatchResponse"] = absorb(
        Batch.model_json_schema(mode="serialization", ref_template="#/components/schemas/BATCH_{model}"),
        "BATCH",
    )
    schemas["BatchResponse"]["properties"]["provider"] = {
        "type": "string",
        "description": "Provider instance that owns the batch.",
    }
    schemas["BatchResponse"].setdefault("required", []).append("provider")
    schemas["BatchListResponse"] = {
        "type": "object",
        "required": ["data"],
        "properties": {"data": {"type": "array", "items": {"$ref": "#/components/schemas/BatchResponse"}}},
    }
    schemas["BatchResultItem"] = {
        "type": "object",
        "required": ["custom_id", "result", "error"],
        "properties": {
            "custom_id": {"type": "string", "description": "Identifier supplied for this request in the batch."},
            "result": {
                "description": "Serialized provider result, or null when the request failed.",
                "anyOf": [{"$ref": "#/components/schemas/ChatCompletion"}, {"type": "null"}],
            },
            "error": {
                "anyOf": [
                    {
                        "type": "object",
                        "required": ["code", "message"],
                        "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
                    },
                    {"type": "null"},
                ]
            },
        },
    }
    schemas["BatchResultsResponse"] = {
        "type": "object",
        "required": ["results"],
        "properties": {"results": {"type": "array", "items": {"$ref": "#/components/schemas/BatchResultItem"}}},
    }

    def set_json_200(path: str, schema_name: str, description: str, method: str = "post") -> None:
        op = spec["paths"][path][method]
        op["responses"]["200"] = {
            "description": description,
            "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{schema_name}"}}},
        }

    set_json_200(f"{API_ROOT}/chat/completions", "ChatCompletion", "Chat completion")
    set_json_200(f"{API_ROOT}/messages", "MessageResponse", "Anthropic-style message")
    set_json_200(f"{API_ROOT}/rerank", "RerankResponse", "Rerank result")
    set_json_200(f"{API_ROOT}/embeddings", "CreateEmbeddingResponse", "Embeddings")
    set_json_200(f"{API_ROOT}/images/generations", "ImagesResponse", "Generated images")
    set_json_200(f"{API_ROOT}/batches", "BatchResponse", "Created batch")
    set_json_200(f"{API_ROOT}/batches", "BatchListResponse", "Batches", method="get")
    set_json_200(f"{API_ROOT}/batches/{{batch_id}}", "BatchResponse", "Batch", method="get")
    set_json_200(f"{API_ROOT}/batches/{{batch_id}}/cancel", "BatchResponse", "Canceled batch")
    set_json_200(f"{API_ROOT}/batches/{{batch_id}}/results", "BatchResultsResponse", "Batch results", method="get")

    schemas["ChatCompletionRequest"]["properties"]["messages"] = {
        "type": "array",
        "minItems": 1,
        "items": {"$ref": "#/components/schemas/ChatMessageInput"},
    }
    return spec


_FREE_FORM_OBJECT = "FreeFormObject"


def _is_free_form_object(node: Any) -> bool:
    if not (
        isinstance(node, dict)
        and node.get("type") == "object"
        and "properties" not in node
        and set(node) <= {"type", "additionalProperties"}
    ):
        return False
    return node.get("additionalProperties", True) is True


def _is_empty_schema(node: Any) -> bool:
    """A direct empty ``{}`` union member gives the generator no name to bind to, so static SDKs
    emit a dangling placeholder type.
    """
    return isinstance(node, dict) and not (set(node) - {"title", "description"})


def sanitize_freeform_object_arrays(spec: dict[str, Any]) -> dict[str, Any]:
    """An array-of-free-form-object union member makes the Go generator emit an invalid identifier
    like ``ArrayOf*mapmapOfStringAny``, which fails gofmt.
    """
    schemas = spec.get("components", {}).get("schemas")
    if not isinstance(schemas, dict):
        return spec
    used = False

    def walk(node: Any) -> None:
        nonlocal used
        if isinstance(node, dict):
            for key in ("anyOf", "oneOf"):
                members = node.get(key)
                if not isinstance(members, list):
                    continue
                for index, member in enumerate(members):
                    if (
                        isinstance(member, dict)
                        and member.get("type") == "array"
                        and _is_free_form_object(member.get("items"))
                    ):
                        member["items"] = {"$ref": f"#/components/schemas/{_FREE_FORM_OBJECT}"}
                        used = True
                    elif _is_empty_schema(member):
                        members[index] = {"$ref": f"#/components/schemas/{_FREE_FORM_OBJECT}"}
                        used = True
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(spec)
    if used:
        desired = {"type": "object", "additionalProperties": True}
        existing = schemas.get(_FREE_FORM_OBJECT)
        if existing is not None and existing != desired:
            raise ValueError(
                f"schema {_FREE_FORM_OBJECT!r} already exists with a different shape; "
                "cannot reuse it for free-form array-item sanitization"
            )
        schemas[_FREE_FORM_OBJECT] = desired
    return spec


def drop_union_defaults(spec: dict[str, Any]) -> dict[str, Any]:
    """The Go generator renders a union ``default`` like ``complete`` as a bare identifier that does
    not compile.
    """

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            members = node.get("anyOf") or node.get("oneOf")
            if "default" in node and isinstance(members, list):
                non_null = [m for m in members if not (isinstance(m, dict) and m.get("type") == "null")]
                if len(non_null) > 1:
                    del node["default"]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(spec)
    return spec


def _generator_cli() -> str:
    return os.environ.get("OPENAPI_GENERATOR_CLI", "openapi-generator-cli")


def _patch_rust_cargo_toml(dest: Path) -> None:
    """The rust generator emits a truncated ``version``, a ``reqwest ^0.13`` pin the SDK's 0.12
    cannot build against, and the wrong rustls feature.
    """
    cargo = dest / "Cargo.toml"
    if not cargo.exists():
        return
    text = cargo.read_text()

    text = re.sub(
        r'^(version\s*=\s*)"0\.0\.0[^"]*"',
        r'\1"0.1.0"',
        text,
        count=1,
        flags=re.MULTILINE,
    )

    text = re.sub(
        r"^reqwest\s*=\s*\{[^}]*\}",
        'reqwest = { version = "0.12", default-features = false, features = ["json", "multipart"] }',
        text,
        count=1,
        flags=re.MULTILINE,
    )

    # rustls feature must map onto reqwest's rustls-tls (not rustls).
    text = text.replace('"reqwest/rustls"', '"reqwest/rustls-tls"')

    cargo.write_text(text)


def postprocess(language: str, dest: Path) -> None:
    """The generated Go ``test/`` dir has unfilled ``GIT_USER_ID/GIT_REPO_ID`` placeholders that
    break ``go vet``, and its Go is not gofmt'd.
    """
    if language == "rust":
        (dest / "rustfmt.toml").write_text("disable_all_formatting = true\n")
        _patch_rust_cargo_toml(dest)
    elif language == "typescript":
        runtime = dest / "runtime.ts"
        if runtime.exists() and "export function mapValues" not in runtime.read_text():
            with runtime.open("a") as handle:
                handle.write(_TS_MAPVALUES)
    elif language == "go":
        test_dir = dest / "test"
        if test_dir.is_dir():
            shutil.rmtree(test_dir)
        gofmt = shutil.which("gofmt")
        if gofmt is None:
            warnings.warn(
                "gofmt not found on PATH; skipping gofmt of generated Go "
                "(the SDK repo's gofmt -l check may then fail).",
                stacklevel=2,
            )
        else:
            subprocess.run([gofmt, "-w", str(dest)], check=True)


def normalize(language: str, dest: Path, python_package: str) -> None:
    """The python generator emits a full project; ``dest`` collapses to the package directory so the
    workflow's copy lands ``otari.<package>`` directly.
    """
    if language == "python":
        package = dest / "otari" / python_package
        if package.is_dir():
            staged = dest.parent / f"{dest.name}__pkg"
            shutil.move(str(package), str(staged))
            shutil.rmtree(dest)
            shutil.move(str(staged), str(dest))


def _go_package_name(target: LanguageTarget) -> str:
    """The marker file must declare the same ``package`` as the rest of the generated Go core."""
    for prop in target.additional_properties.split(","):
        key, _, value = prop.partition("=")
        if key.strip() == "packageName" and value.strip():
            return value.strip()
    return target.target_path.rsplit("/", 1)[-1]


def write_spec_version(language: str, dest: Path, version: str, target: LanguageTarget) -> None:
    """Compatibility between an SDK and the gateway is expressed through the spec version, so each
    generated core carries the version it came from.
    """
    if language == "python":
        (dest / "_spec_version.py").write_text(f'__spec_version__ = "{version}"\n')
    elif language == "typescript":
        (dest / "specVersion.ts").write_text(f'export const SPEC_VERSION = "{version}";\n')
    elif language == "go":
        package = _go_package_name(target)
        (dest / "spec_version.go").write_text(f'package {package}\n\nconst SpecVersion = "{version}"\n')
    elif language == "rust":
        # The crate root is ``dest/mod.rs`` for the inlined full core, or ``dest/src/lib.rs`` for
        # the standalone crate in control-plane mode.
        root = dest / "mod.rs"
        if not root.exists() and (dest / "src" / "lib.rs").exists():
            root = dest / "src" / "lib.rs"
        (root.parent / "spec_version.rs").write_text(f'pub const SPEC_VERSION: &str = "{version}";\n')
        declaration = "pub mod spec_version;"
        if root.exists():
            text = root.read_text()
            if declaration not in text:
                root.write_text(f"{text.rstrip()}\n{declaration}\n")
        else:
            root.write_text(f"{declaration}\n")


def _rustfmt_tree(dest: Path) -> None:
    """rustfmt recurses into child ``mod`` declarations, so formatting ``mod.rs`` formats the whole
    tree.
    """
    rustfmt = shutil.which("rustfmt")
    if rustfmt is None:
        warnings.warn(
            "rustfmt not found on PATH; skipping format of the generated Rust "
            "core (the SDK repo's `cargo fmt --all -- --check` may then fail).",
            stacklevel=2,
        )
        return
    root = dest / "mod.rs"
    if root.exists():
        subprocess.run([rustfmt, "--edition", "2021", str(root)], check=True)


def _rust_inline_module(dest: Path) -> None:
    """A path dependency with no version made the SDK unpublishable, since ``cargo publish`` rejects
    it, so the core is inlined as a private module.
    """
    src = dest / "src"
    lib = src / "lib.rs"
    if lib.exists():
        lines = lib.read_text().splitlines()
        start = next(
            (i for i, line in enumerate(lines) if line.startswith(("pub mod ", "mod "))),
            len(lines),
        )
        body = "\n".join(lines[start:]).strip()
        lib.unlink()
    else:
        body = "pub mod apis;\npub mod models;"

    for child in sorted(src.iterdir()):
        target = dest / child.name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        shutil.move(str(child), str(target))
    src.rmdir()
    (dest / "mod.rs").write_text(_RUST_MODULE_HEADER + body + "\n")

    for name in (
        "Cargo.toml",
        "README.md",
        ".travis.yml",
        "git_push.sh",
        ".gitignore",
        "rustfmt.toml",
        ".openapi-generator-ignore",
    ):
        (dest / name).unlink(missing_ok=True)
    for directory in ("docs", ".openapi-generator"):
        shutil.rmtree(dest / directory, ignore_errors=True)

    _rustfmt_tree(dest)


def generate_language(language: str, spec_path: Path, out_dir: Path, target: LanguageTarget, spec_version: str) -> Path:
    dest = out_dir / language
    cmd = [
        _generator_cli(),
        "generate",
        "-i",
        str(spec_path),
        "-g",
        target.generator,
        "-o",
        str(dest),
        "--additional-properties",
        target.additional_properties,
    ]
    subprocess.run(cmd, check=True)
    if target.inline_module:
        _rust_inline_module(dest)
    else:
        postprocess(language, dest)
        normalize(language, dest, target.target_path.rsplit("/", 1)[-1])
    write_spec_version(language, dest, spec_version, target)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SDK clients from the otari OpenAPI spec.")
    parser.add_argument("--language", choices=[*TARGETS, "all"], default="all")
    parser.add_argument(
        "--mode",
        choices=["control-plane", "full"],
        default="control-plane",
        help="control-plane: typed management endpoints only. full: every endpoint "
        "(typed inference core) with the spec enriched.",
    )
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--spec-version",
        default=None,
        help="Gateway/spec version stamped into each generated core (and into the "
        "spec's info.version). Defaults to the spec's own info.version. The codegen "
        "workflow passes the gateway release tag here.",
    )
    parser.add_argument(
        "--write-spec",
        type=Path,
        default=None,
        help="Also write the (filtered or enriched) spec to this path, for inspection.",
    )
    args = parser.parse_args()

    spec: dict[str, Any] = json.loads(Path(args.spec).read_text())
    spec_version = args.spec_version or spec.get("info", {}).get("version", DEFAULT_SPEC_VERSION)
    if args.spec_version:
        spec.setdefault("info", {})["version"] = args.spec_version
    if args.mode == "full":
        prepared = enrich_spec(spec)
        targets = FULL_TARGETS
        spec_name = "otari-full.openapi.json"
    else:
        prepared = filter_spec(spec, CONTROL_PLANE_TAGS)
        targets = TARGETS
        spec_name = "control-plane.openapi.json"
    prepared = sanitize_freeform_object_arrays(prepared)
    prepared = drop_union_defaults(prepared)

    languages = list(targets) if args.language == "all" else [str(args.language)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.write_spec is not None:
        Path(args.write_spec).write_text(json.dumps(prepared, indent=2))

    with tempfile.TemporaryDirectory() as tmp:
        spec_path = Path(tmp) / spec_name
        spec_path.write_text(json.dumps(prepared, indent=2))
        for language in languages:
            dest = generate_language(language, spec_path, out_dir, targets[language], spec_version)
            print(f"generated {language} ({args.mode}) at spec version {spec_version} -> {dest}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
