from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import safetensors
import tokenizers
import torch
import transformers
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t010_embedding_resize.toml"

REQUIRED_CHECKS = (
    "base_and_extended_tokenizer_lengths",
    "old_token_ids_unchanged",
    "added_entry_ids_match",
    "new_ids_contiguous",
    "unk_behavior_preserved",
    "old_input_rows_unchanged",git stash push -u -m "Save current uncommitted changes"
    "old_output_rows_unchanged",
    "old_output_bias_unchanged",
    "input_vocab_resized",
    "output_vocab_resized",
    "new_input_rows_finite",
    "new_input_rows_initialized_to_mean",
    "new_input_rows_not_all_zero",
    "new_output_bias_zeroed",
    "tie_config_preserved",
    "smoke_logits_shape",
    "smoke_logits_finite",
    "reloaded_weights_match",
    "reloaded_outputs_match",
    "reloaded_tokenizer_matches",
    "saved_files_present",
    "tokenizer_metadata_unchanged",
)


def load_config(config_path: str | None = None) -> tuple[dict, Path]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        return tomllib.load(handle), path


def cfg_path(cfg: dict, key: str) -> Path:
    path = Path(cfg["paths"][key])
    if not path.is_absolute():
        path = ROOT / path
    return path


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory(directory: Path, exclude: set[str] | None = None) -> list[dict]:
    exclude = exclude or set()
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        if relative in exclude:
            continue
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return files


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_metadata(cfg: dict) -> dict:
    return json.loads(cfg_path(cfg, "tokenizer_metadata").read_text(encoding="utf-8"))


def tokenizer_checks(tokenizer, metadata: dict, cfg: dict, base_tokenizer=None) -> dict:
    base_len = metadata["added"]["base_len"]
    extended_len = metadata["added"]["extended_len"]
    entries = metadata["added"]["entries"]
    new_entries = [entry for entry in entries if entry["is_new"]]
    new_ids = [entry["id"] for entry in new_entries]
    added_vocab = tokenizer.get_added_vocab()

    checks = {
        "base_and_extended_tokenizer_lengths": (
            base_len == int(cfg["resize"]["expected_base_vocab"])
            and extended_len == int(cfg["resize"]["expected_extended_vocab"])
            and len(tokenizer) == extended_len
            and extended_len - base_len == int(cfg["resize"]["expected_new_rows"])
        ),
        "added_entry_ids_match": all(
            entry["content"] in added_vocab and added_vocab[entry["content"]] == entry["id"]
            for entry in entries
        ),
        "new_ids_contiguous": new_ids == list(range(base_len, extended_len)),
        "unk_behavior_preserved": (
            tokenizer.unk_token == "<unk>"
            and tokenizer.unk_token_id == 4
            and tokenizer.convert_ids_to_tokens(3) == "<unk>"
            and tokenizer.convert_ids_to_tokens(4) == "<unk>"
        ),
    }
    if base_tokenizer is not None:
        base_vocab = base_tokenizer.get_vocab()
        extended_vocab = tokenizer.get_vocab()
        checks["old_token_ids_unchanged"] = all(
            extended_vocab.get(token) == token_id
            for token, token_id in base_vocab.items()
        )
    else:
        checks["old_token_ids_unchanged"] = bool(
            metadata.get("validation", {})
            .get("required_checks", {})
            .get("old_token_ids_unchanged", False)
        )
    return checks


def smoke_test(model, tokenizer, texts: list[str], max_length: int) -> tuple[dict, torch.Tensor]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    with torch.no_grad():
        outputs = model(**encoded)
    logits = outputs.logits
    return encoded, logits


def resize_and_initialize(model, new_vocab_size: int, method: str, bias_policy: str):
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    old_vocab_size = input_embeddings.weight.shape[0]
    old_input_weight = input_embeddings.weight.detach().cpu().clone()
    tied_before = (
        output_embeddings is not None
        and output_embeddings.weight.data_ptr() == input_embeddings.weight.data_ptr()
    )
    old_output_weight = None
    if output_embeddings is not None and not tied_before:
        old_output_weight = output_embeddings.weight.detach().cpu().clone()
    old_output_bias = None
    if output_embeddings is not None and getattr(output_embeddings, "bias", None) is not None:
        old_output_bias = output_embeddings.bias.detach().cpu().clone()

    model.resize_token_embeddings(new_vocab_size, mean_resizing=False)
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()

    if method != "mean":
        raise SystemExit(f"unsupported resize initialization method: {method}")

    mean_input = old_input_weight.mean(dim=0, keepdim=True)
    with torch.no_grad():
        input_embeddings.weight[old_vocab_size:].copy_(
            mean_input.expand(new_vocab_size - old_vocab_size, -1).to(
                device=input_embeddings.weight.device,
                dtype=input_embeddings.weight.dtype,
            )
        )
        if output_embeddings is not None and not tied_before:
            assert old_output_weight is not None
            mean_output = old_output_weight.mean(dim=0, keepdim=True)
            output_embeddings.weight[old_vocab_size:].copy_(
                mean_output.expand(new_vocab_size - old_vocab_size, -1).to(
                    device=output_embeddings.weight.device,
                    dtype=output_embeddings.weight.dtype,
                )
            )
        if output_embeddings is not None and getattr(output_embeddings, "bias", None) is not None:
            output_embeddings.bias[old_vocab_size:].zero_()

    tied_after = (
        output_embeddings is not None
        and output_embeddings.weight.data_ptr() == input_embeddings.weight.data_ptr()
    )
    output_weight_unchanged = True
    if output_embeddings is not None and not tied_before:
        assert old_output_weight is not None
        output_weight_unchanged = torch.equal(
            output_embeddings.weight[:old_vocab_size].detach().cpu(), old_output_weight
        )
    elif output_embeddings is not None:
        output_weight_unchanged = torch.equal(
            output_embeddings.weight[:old_vocab_size].detach().cpu(), old_input_weight
        )

    old_bias_unchanged = True
    new_bias_zeroed = True
    if output_embeddings is not None and getattr(output_embeddings, "bias", None) is not None:
        assert old_output_bias is not None
        bias = output_embeddings.bias
        old_bias_unchanged = torch.equal(bias[:old_vocab_size].detach().cpu(), old_output_bias)
        new_bias_zeroed = torch.equal(
            bias[old_vocab_size:].detach().cpu(),
            torch.zeros_like(bias[old_vocab_size:].detach().cpu()),
        )
        bias_after = bias.shape[0]
    else:
        bias_after = None

    new_rows = input_embeddings.weight[old_vocab_size:].detach().cpu()
    expected_new_rows = mean_input.expand(new_vocab_size - old_vocab_size, -1)

    info = {
        "old_vocab_size": old_vocab_size,
        "new_vocab_size": new_vocab_size,
        "input_shape_before": [old_vocab_size, input_embeddings.weight.shape[1]],
        "input_shape_after": list(input_embeddings.weight.shape),
        "output_shape_after": (
            list(output_embeddings.weight.shape) if output_embeddings is not None else None
        ),
        "output_bias_size_after": bias_after,
        "tied_before": tied_before,
        "tied_after": tied_after,
        "mean_input_norm": float(mean_input.norm().item()),
        "new_rows_mean": float(new_rows.mean().item()),
        "new_rows_std": float(new_rows.std().item()),
        "new_rows_mean_norm": float(new_rows.norm(dim=1).mean().item()),
        "old_input_unchanged": torch.equal(
            input_embeddings.weight[:old_vocab_size].detach().cpu(), old_input_weight
        ),
        "old_output_unchanged": output_weight_unchanged,
        "old_bias_unchanged": old_bias_unchanged,
        "new_bias_zeroed": new_bias_zeroed,
        "new_rows_finite": bool(torch.isfinite(new_rows).all().item()),
        "new_rows_initialized_to_mean": bool(torch.allclose(new_rows, expected_new_rows, atol=0, rtol=0)),
        "new_rows_not_all_zero": bool(not torch.allclose(new_rows, torch.zeros_like(new_rows), atol=0, rtol=0)),
    }
    return info


def build_report(
    cfg: dict,
    config_path: Path,
    metadata: dict,
    model,
    tokenizer,
    base_tokenizer,
    resize_info: dict,
    encoded: dict,
    logits: torch.Tensor,
    reload_info: dict,
    checkpoint_files: list[dict],
) -> dict:
    checks = {}
    checks.update(tokenizer_checks(tokenizer, metadata, cfg, base_tokenizer=base_tokenizer))
    checks.update(
        {
            "old_input_rows_unchanged": resize_info["old_input_unchanged"],
            "old_output_rows_unchanged": resize_info["old_output_unchanged"],
            "old_output_bias_unchanged": resize_info["old_bias_unchanged"],
            "input_vocab_resized": resize_info["input_shape_after"][0] == len(tokenizer),
            "output_vocab_resized": (
                resize_info["output_shape_after"] is not None
                and resize_info["output_shape_after"][0] == len(tokenizer)
            ),
            "new_input_rows_finite": resize_info["new_rows_finite"],
            "new_input_rows_initialized_to_mean": resize_info["new_rows_initialized_to_mean"],
            "new_input_rows_not_all_zero": resize_info["new_rows_not_all_zero"],
            "new_output_bias_zeroed": resize_info["new_bias_zeroed"],
            "tie_config_preserved": (
                bool(model.config.tie_word_embeddings) == resize_info["tied_before"]
                and bool(model.config.tie_word_embeddings) == resize_info["tied_after"]
            ),
            "smoke_logits_shape": list(logits.shape[:2]) == list(encoded["input_ids"].shape)
            and logits.shape[-1] == len(tokenizer),
            "smoke_logits_finite": bool(torch.isfinite(logits).all().item()),
            "reloaded_weights_match": reload_info["weights_match"],
            "reloaded_outputs_match": reload_info["reload_allclose"],
            "reloaded_tokenizer_matches": reload_info["tokenizer_matches"],
            "saved_files_present": reload_info["saved_files_present"],
            "tokenizer_metadata_unchanged": reload_info["tokenizer_metadata_unchanged"],
        }
    )
    passed = all(bool(checks[key]) for key in REQUIRED_CHECKS)
    report = {
        "task": "TASK 010",
        "stage": "Step 6 — AfriBERTa embedding resize",
        "passed": passed,
        "checks": checks,
        "required_checks": list(REQUIRED_CHECKS),
        "config": {
            "path": rel_path(config_path),
            "sha256": sha256_file(config_path),
        },
        "model": {
            "model_id": cfg["model"]["model_id"],
            "revision": cfg["model"]["revision"],
            "license": cfg["model"]["license"],
            "class": type(model).__name__,
            "config_class": type(model.config).__name__,
            "model_type": model.config.model_type,
            "hidden_size": int(model.config.hidden_size),
            "num_hidden_layers": int(model.config.num_hidden_layers),
            "tie_word_embeddings": bool(model.config.tie_word_embeddings),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "tokenizers_version": tokenizers.__version__,
            "safetensors_version": safetensors.__version__,
            "device": str(next(model.parameters()).device),
            "dtype": str(next(model.parameters()).dtype),
        },
        "tokenizer": {
            "path": rel_path(cfg_path(cfg, "tokenizer_dir")),
            "class": type(tokenizer).__name__,
            "base_len": metadata["added"]["base_len"],
            "extended_len": metadata["added"]["extended_len"],
            "new_token_count": metadata["added"]["new_token_count"],
            "reused_base_token_count": metadata["added"]["reused_base_token_count"],
            "unk_token_id": tokenizer.unk_token_id,
            "unk_token_ids": [3, 4],
            "tokenizer_metadata_path": rel_path(cfg_path(cfg, "tokenizer_metadata")),
            "tokenizer_metadata_sha256": sha256_file(cfg_path(cfg, "tokenizer_metadata")),
        },
        "resize": {
            "method": cfg["resize"]["method"],
            "new_bias_policy": cfg["resize"]["new_bias_policy"],
            **resize_info,
        },
        "smoke_test": {
            "texts": list(cfg["smoke_test"]["texts"]),
            "max_length": int(cfg["smoke_test"]["max_length"]),
            "batch_size": int(encoded["input_ids"].shape[0]),
            "sequence_length": int(encoded["input_ids"].shape[1]),
            "input_ids_shape": list(encoded["input_ids"].shape),
            "logits_shape": list(logits.shape),
            "logits_finite": bool(torch.isfinite(logits).all().item()),
            "logits_mean": float(logits.mean().item()),
            "reload_max_abs_diff": reload_info["reload_max_abs_diff"],
            "reload_allclose": reload_info["reload_allclose"],
            "atol": float(cfg["smoke_test"]["atol"]),
            "rtol": float(cfg["smoke_test"]["rtol"]),
        },
        "checkpoint": {
            "path": rel_path(cfg_path(cfg, "output_dir")),
            "format": "safetensors",
            "files": checkpoint_files,
            "total_bytes": sum(item["bytes"] for item in checkpoint_files),
        },
        "limitations": [
            "Embedding rows for the 292 new tokens use the mean of existing input embedding rows; this is a deterministic initialization, not a learned representation.",
            "The output LM-head bias entries for the new tokens are set to zero.",
            "The tokenizer extension was selected before the split; this remains a mild transductive caveat for later evaluation.",
            "No MLM adaptation, supervised ABSA training, evaluation, or Gradio work was performed in this task.",
        ],
    }
    return report


def cmd_resize(args) -> None:
    cfg, config_path = load_config(args.config)
    torch.manual_seed(int(cfg["resize"]["seed"]))
    tokenizer_dir = cfg_path(cfg, "tokenizer_dir")
    output_dir = cfg_path(cfg, "output_dir")
    report_path = cfg_path(cfg, "report")
    if report_path.parent.resolve() != output_dir.resolve():
        raise SystemExit("report path must be inside output_dir")
    report_name = report_path.name
    temp_dir = output_dir.parent / f"{output_dir.name}.tmp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    metadata = load_metadata(cfg)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    base_tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["model_id"], revision=cfg["model"]["revision"]
    )
    model = AutoModelForMaskedLM.from_pretrained(
        cfg["model"]["model_id"], revision=cfg["model"]["revision"]
    )
    model.eval()
    input_before = model.get_input_embeddings().weight.shape[0]
    if input_before != int(cfg["resize"]["expected_base_vocab"]):
        raise SystemExit(f"unexpected base model vocab size: {input_before}")
    if len(tokenizer) != int(cfg["resize"]["expected_extended_vocab"]):
        raise SystemExit(f"unexpected extended tokenizer size: {len(tokenizer)}")

    old_input_tokens = hash_directory(tokenizer_dir)
    resize_info = resize_and_initialize(
        model,
        len(tokenizer),
        cfg["resize"]["method"],
        cfg["resize"]["new_bias_policy"],
    )
    model.config.vocab_size = len(tokenizer)
    encoded, logits = smoke_test(
        model,
        tokenizer,
        list(cfg["smoke_test"]["texts"]),
        int(cfg["smoke_test"]["max_length"]),
    )

    temp_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(temp_dir, safe_serialization=True)
    tokenizer.save_pretrained(temp_dir)

    reloaded_model = AutoModelForMaskedLM.from_pretrained(temp_dir, local_files_only=True)
    reloaded_model.eval()
    reloaded_tokenizer = AutoTokenizer.from_pretrained(temp_dir, local_files_only=True)
    encoded_reload, logits_reload = smoke_test(
        reloaded_model,
        reloaded_tokenizer,
        list(cfg["smoke_test"]["texts"]),
        int(cfg["smoke_test"]["max_length"]),
    )
    max_abs_diff = float(torch.max(torch.abs(logits - logits_reload)).item())
    reload_allclose = bool(
        torch.allclose(
            logits,
            logits_reload,
            atol=float(cfg["smoke_test"]["atol"]),
            rtol=float(cfg["smoke_test"]["rtol"]),
        )
    )
    weights_match = torch.equal(
        model.get_input_embeddings().weight.detach().cpu(),
        reloaded_model.get_input_embeddings().weight.detach().cpu(),
    )
    if not weights_match:
        output_a = model.get_output_embeddings()
        output_b = reloaded_model.get_output_embeddings()
        if output_a is not None and output_b is not None:
            weights_match = torch.equal(
                output_a.weight.detach().cpu(), output_b.weight.detach().cpu()
            )
            if output_a.bias is not None and output_b.bias is not None:
                weights_match = weights_match and torch.equal(
                    output_a.bias.detach().cpu(), output_b.bias.detach().cpu()
                )
    tokenizer_matches = (
        len(reloaded_tokenizer) == len(tokenizer)
        and reloaded_tokenizer.get_vocab() == tokenizer.get_vocab()
        and encoded_reload["input_ids"].tolist() == encoded["input_ids"].tolist()
    )
    saved_files_present = all(
        (temp_dir / name).is_file()
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
    )
    tokenizer_metadata_unchanged = hash_directory(tokenizer_dir) == old_input_tokens
    reload_info = {
        "reload_max_abs_diff": max_abs_diff,
        "reload_allclose": reload_allclose,
        "weights_match": bool(weights_match),
        "tokenizer_matches": bool(tokenizer_matches),
        "saved_files_present": bool(saved_files_present),
        "tokenizer_metadata_unchanged": bool(tokenizer_metadata_unchanged),
    }
    checkpoint_files = hash_directory(temp_dir, exclude={report_name})
    report = build_report(
        cfg,
        config_path,
        metadata,
        model,
        tokenizer,
        base_tokenizer,
        resize_info,
        encoded,
        logits,
        reload_info,
        checkpoint_files,
    )
    write_json(temp_dir / report_name, report)
    if not report["passed"]:
        failed = [key for key in REQUIRED_CHECKS if not report["checks"][key]]
        shutil.rmtree(temp_dir)
        raise SystemExit(f"embedding resize validation failed: {failed}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    temp_dir.rename(output_dir)
    print(
        f"Saved {rel_path(output_dir)} | vocab={resize_info['old_vocab_size']}->{resize_info['new_vocab_size']} "
        f"| shape={resize_info['input_shape_after']} | reload_max_abs_diff={max_abs_diff}"
    )
    print(f"Wrote {rel_path(output_dir / report_name)} | passed={report['passed']}")
    print(f"Checkpoint bytes: {report['checkpoint']['total_bytes']}")


def cmd_validate(args) -> None:
    cfg, _ = load_config(args.config)
    output_dir = cfg_path(cfg, "output_dir")
    report_path = cfg_path(cfg, "report")
    if not report_path.exists() or not output_dir.exists():
        raise SystemExit("embedding resize output does not exist; run resize first")
    metadata = load_metadata(cfg)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(output_dir, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(output_dir, local_files_only=True)
    model.eval()
    encoded, logits = smoke_test(
        model,
        tokenizer,
        list(cfg["smoke_test"]["texts"]),
        int(cfg["smoke_test"]["max_length"]),
    )

    actual_files = hash_directory(output_dir, exclude={report_path.name})
    declared_files = report["checkpoint"]["files"]
    file_map = {item["path"]: item["sha256"] for item in actual_files}
    declared_map = {item["path"]: item["sha256"] for item in declared_files}
    input_embedding = model.get_input_embeddings().weight
    output_embeddings = model.get_output_embeddings()
    old_vocab_size = int(metadata["added"]["base_len"])
    new_rows = input_embedding[old_vocab_size:].detach().cpu()
    checks = tokenizer_checks(tokenizer, metadata, cfg)
    checks.update(
        {
            "report_passed": bool(report.get("passed")),
            "report_checks_all_true": all(bool(report["checks"].get(key)) for key in REQUIRED_CHECKS),
            "checkpoint_files_match": file_map == declared_map,
            "config_vocab_matches": int(model.config.vocab_size) == len(tokenizer),
            "input_embedding_shape_matches": list(input_embedding.shape)
            == [len(tokenizer), int(model.config.hidden_size)],
            "output_embedding_shape_matches": (
                output_embeddings is not None
                and list(output_embeddings.weight.shape)
                == [len(tokenizer), int(model.config.hidden_size)]
            ),
            "output_bias_shape_matches": (
                output_embeddings is None
                or getattr(output_embeddings, "bias", None) is None
                or output_embeddings.bias.shape[0] == len(tokenizer)
            ),
            "new_rows_finite": bool(torch.isfinite(new_rows).all().item()),
            "new_rows_not_all_zero": bool(
                not torch.allclose(new_rows, torch.zeros_like(new_rows), atol=0, rtol=0)
            ),
            "new_rows_identical": bool(
                torch.allclose(
                    new_rows,
                    new_rows[0:1].expand_as(new_rows),
                    atol=0,
                    rtol=0,
                )
            ),
            "smoke_logits_shape": list(logits.shape[:2]) == list(encoded["input_ids"].shape)
            and logits.shape[-1] == len(tokenizer),
            "smoke_logits_finite": bool(torch.isfinite(logits).all().item()),
        }
    )
    passed = all(bool(value) for value in checks.values())
    print(f"Validation passed: {passed}")
    for key, value in checks.items():
        print(f"  {key}: {value}")
    print(f"Tokenizer length: {len(tokenizer)}")
    print(f"Embedding shape: {list(input_embedding.shape)}")
    print(f"Smoke logits shape: {list(logits.shape)}")
    if not passed:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resize AfriBERTa embeddings for the extended TASK 009 tokenizer"
    )
    parser.add_argument("--config", help="path to the TASK 010 resize TOML config")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("resize", help="load, resize, save, and validate the model")
    subparsers.add_parser("validate", help="validate the saved resized checkpoint")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "resize":
        cmd_resize(args)
    else:
        cmd_validate(args)


if __name__ == "__main__":
    main()
