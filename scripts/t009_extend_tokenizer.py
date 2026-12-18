from __future__ import annotations

import argparse
import csv
import json
import random
import re
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import AddedToken
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t009_tokenizer.toml"
PLACEHOLDER_RE = re.compile(r"<[^>]+>")
WORD_RE = re.compile(r"[\u1200-\u137F]+|[A-Za-z]+(?:'[A-Za-z]+)*")
PLAY_LANGUAGES = ("am", "mixed", "om")
EXTERNAL_LANGUAGES = ("am", "om")


def load_config(config_path: str | None = None) -> dict:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        return tomllib.load(handle)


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


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def load_tokenizer(cfg: dict, local_files_only: bool = False):
    tokenizer_cfg = cfg["tokenizer"]
    return AutoTokenizer.from_pretrained(
        tokenizer_cfg["model_id"],
        revision=tokenizer_cfg["revision"],
        local_files_only=local_files_only,
    )


def iter_corpus(cfg: dict):
    play_languages = set(cfg["corpus"]["play_target_languages"])
    external_languages = set(cfg["corpus"]["external_languages"])
    with cfg_path(cfg, "play_reviews").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            language = row.get("language", "unknown")
            if language not in play_languages:
                continue
            text = row.get("normalized_text") or ""
            if text.strip():
                yield text, language, "play"
    with cfg_path(cfg, "external_corpus").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            language = row.get("language", "unknown")
            if language not in external_languages:
                continue
            text = row.get("normalized_text") or ""
            if text.strip():
                yield text, language, "external"


def build_unique_rows(cfg: dict):
    rows = []
    seen = set()
    raw_counts = Counter()
    kept_counts = Counter()
    duplicate_counts = Counter()
    for text, language, source in iter_corpus(cfg):
        raw_counts[f"{source}:{language}"] += 1
        if text in seen:
            duplicate_counts[f"{source}:{language}"] += 1
            continue
        seen.add(text)
        rows.append({"text": text, "language": language, "source": source})
        kept_counts[f"{source}:{language}"] += 1
    return rows, raw_counts, kept_counts, duplicate_counts


def extract_words(text: str, excluded: set[str]) -> list[str]:
    return [
        word
        for word in WORD_RE.findall(PLACEHOLDER_RE.sub(" ", text))
        if word.lower() not in excluded
    ]


def token_pieces(tokenizer, word: str, cache: dict):
    if word not in cache:
        ids = tokenizer.encode(word, add_special_tokens=False)
        cache[word] = (len(ids), "|".join(tokenizer.convert_ids_to_tokens(ids)))
    return cache[word]


def primary_language(play_counts: dict, external_counts: dict) -> str:
    combined = {
        language: play_counts.get(language, 0) + external_counts.get(language, 0)
        for language in sorted(set(play_counts) | set(external_counts))
    }
    if not combined:
        return "unknown"
    return max(sorted(combined), key=lambda language: combined[language])


def metric_view(metrics: Counter, word_counter: Counter, piece_cache: dict, tokenizer) -> dict:
    words = metrics["words"]
    tokens = metrics["tokens"]
    unique_words = len(word_counter)
    multi_piece_words = 0
    unk_words = 0
    for word, count in word_counter.items():
        word_tokens, _ = token_pieces(tokenizer, word, piece_cache)
        if word_tokens > 1:
            multi_piece_words += count
        if "<unk>" in piece_cache[word][1].split("|"):
            unk_words += count
    return {
        "rows": metrics["rows"],
        "chars": metrics["chars"],
        "words": words,
        "tokens": tokens,
        "tokens_per_word": round(tokens / words, 4) if words else 0.0,
        "tokens_per_char": round(tokens / metrics["chars"], 4) if metrics["chars"] else 0.0,
        "unk_tokens": metrics["unk_tokens"],
        "unk_rate": round(metrics["unk_tokens"] / tokens, 6) if tokens else 0.0,
        "unique_words": unique_words,
        "multi_piece_word_occurrences": multi_piece_words,
        "multi_piece_word_rate": round(multi_piece_words / words, 6) if words else 0.0,
        "unknown_word_occurrences": unk_words,
        "unknown_word_rate": round(unk_words / words, 6) if words else 0.0,
    }


def cmd_audit(args) -> None:
    cfg = load_config(args.config)
    tokenizer = load_tokenizer(cfg)
    rows, raw_counts, kept_counts, duplicate_counts = build_unique_rows(cfg)
    excluded = {word.lower() for word in cfg["selection"]["exclude_words"]}
    unk_token_ids = {
        token_id
        for token_id in range(len(tokenizer))
        if tokenizer.convert_ids_to_tokens(token_id) == tokenizer.unk_token
    }

    metrics = defaultdict(Counter)
    word_counters = defaultdict(Counter)
    piece_cache = {}
    for row in rows:
        text = row["text"]
        language = row["language"]
        source = row["source"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        words = extract_words(text, excluded)
        keys = (
            "overall",
            f"language:{language}",
            f"source:{source}",
            f"source_language:{source}:{language}",
        )
        for key in keys:
            metrics[key]["rows"] += 1
            metrics[key]["chars"] += len(text)
            metrics[key]["words"] += len(words)
            metrics[key]["tokens"] += len(ids)
            metrics[key]["unk_tokens"] += sum(1 for token_id in ids if token_id in unk_token_ids)
            word_counters[key].update(words)

    metrics_output = {
        key: metric_view(values, word_counters[key], piece_cache, tokenizer)
        for key, values in sorted(metrics.items())
    }

    play_words = word_counters["source:play"]
    external_words = word_counters["source:external"]
    all_words = word_counters["overall"]
    min_total = cfg["selection"]["min_total_frequency"]
    fragmentation_rows = []
    for word, total_count in all_words.items():
        if total_count < min_total:
            continue
        play_count = play_words.get(word, 0)
        external_count = external_words.get(word, 0)
        play_by_language = {
            language: word_counters[f"source_language:play:{language}"].get(word, 0)
            for language in PLAY_LANGUAGES
        }
        external_by_language = {
            language: word_counters[f"source_language:external:{language}"].get(word, 0)
            for language in EXTERNAL_LANGUAGES
        }
        base_token_count, base_tokens = token_pieces(tokenizer, word, piece_cache)
        if base_token_count < 2:
            continue
        fragmentation_rows.append(
            {
                "word": word,
                "primary_language": primary_language(play_by_language, external_by_language),
                "play_count": play_count,
                "external_count": external_count,
                "total_count": total_count,
                "play_am": play_by_language["am"],
                "play_mixed": play_by_language["mixed"],
                "play_om": play_by_language["om"],
                "external_am": external_by_language["am"],
                "external_om": external_by_language["om"],
                "base_token_count": base_token_count,
                "base_tokens": base_tokens,
            }
        )
    fragmentation_rows.sort(key=lambda row: (-row["total_count"], row["word"]))
    fragmentation_fields = [
        "word",
        "primary_language",
        "play_count",
        "external_count",
        "total_count",
        "play_am",
        "play_mixed",
        "play_om",
        "external_am",
        "external_om",
        "base_token_count",
        "base_tokens",
    ]
    fragmentation_path = cfg_path(cfg, "word_fragmentation")
    fragmentation_path.parent.mkdir(parents=True, exist_ok=True)
    with fragmentation_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fragmentation_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(fragmentation_rows)

    def top_fragmented(counter: Counter, limit: int = 20) -> list[dict]:
        entries = []
        for word, count in counter.items():
            if count < min_total:
                continue
            base_token_count, base_tokens = token_pieces(tokenizer, word, piece_cache)
            if base_token_count < 2:
                continue
            entries.append(
                {
                    "word": word,
                    "count": count,
                    "base_token_count": base_token_count,
                    "base_tokens": base_tokens,
                }
            )
        entries.sort(key=lambda item: (-(item["count"] * (item["base_token_count"] - 1)), -item["count"], item["word"]))
        return entries[:limit]

    top_by_language = {
        language: top_fragmented(word_counters[f"language:{language}"])
        for language in sorted({row["language"] for row in rows})
    }
    stats = {
        "tokenizer": {
            "model_id": cfg["tokenizer"]["model_id"],
            "revision": cfg["tokenizer"]["revision"],
            "license": cfg["tokenizer"]["license"],
            "class": type(tokenizer).__name__,
            "vocab_size": tokenizer.vocab_size,
            "len": len(tokenizer),
            "unk_token": tokenizer.unk_token,
            "unk_token_ids": sorted(unk_token_ids),
            "configured_unk_token_id": tokenizer.unk_token_id,
        },
        "corpus": {
            "raw_rows": sum(raw_counts.values()),
            "unique_texts": len(rows),
            "duplicate_rows_removed": sum(duplicate_counts.values()),
            "raw_by_source_language": dict(sorted(raw_counts.items())),
            "unique_by_source_language": dict(sorted(kept_counts.items())),
            "duplicate_by_source_language": dict(sorted(duplicate_counts.items())),
            "dedupe_rule": "Exact normalized_text match; Play rows are loaded first, so duplicates keep the Play occurrence.",
        },
        "metrics": metrics_output,
        "word_fragmentation": {
            "file": rel_path(fragmentation_path),
            "rows": len(fragmentation_rows),
            "min_total_frequency": min_total,
            "top_overall": top_fragmented(all_words, limit=30),
            "top_by_language": top_by_language,
        },
    }
    stats_path = cfg_path(cfg, "base_stats")
    write_json(stats_path, stats)
    print(f"Wrote {rel_path(stats_path)}")
    print(f"Wrote {rel_path(fragmentation_path)} ({len(fragmentation_rows)} words)")
    overall = metrics_output["overall"]
    print(
        f"Unique rows: {overall['rows']} | tokens: {overall['tokens']} | "
        f"tokens/word: {overall['tokens_per_word']} | multi-piece word rate: {overall['multi_piece_word_rate']}"
    )


def read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def cmd_select(args) -> None:
    cfg = load_config(args.config)
    selection = cfg["selection"]
    fragmentation_path = cfg_path(cfg, "word_fragmentation")
    if not fragmentation_path.exists():
        raise SystemExit(f"Missing {fragmentation_path}; run audit first.")
    excluded = {word.lower() for word in selection["exclude_words"]}
    eligible = []
    for row in read_tsv(fragmentation_path):
        play_count = int(row["play_count"])
        external_count = int(row["external_count"])
        total_count = int(row["total_count"])
        base_token_count = int(row["base_token_count"])
        word = row["word"]
        if play_count < selection["min_play_frequency"]:
            continue
        if total_count < selection["min_total_frequency"]:
            continue
        if len(word) < selection["min_word_length"]:
            continue
        if base_token_count < selection["min_base_tokens"]:
            continue
        if word.lower() in excluded:
            continue
        score = play_count * (base_token_count - 1)
        item = dict(row)
        for field in (
            "play_count",
            "external_count",
            "total_count",
            "play_am",
            "play_mixed",
            "play_om",
            "external_am",
            "external_om",
            "base_token_count",
        ):
            item[field] = int(item[field])
        item["score"] = score
        eligible.append(item)
    eligible.sort(key=lambda item: (-item["score"], -item["play_count"], -item["external_count"], item["word"]))
    max_lexemes = selection["max_lexemes"]
    if len(eligible) < selection["min_lexemes"]:
        raise SystemExit(f"Only {len(eligible)} eligible candidates; need at least {selection['min_lexemes']}.")
    selected_lexemes = eligible[:max_lexemes]
    fields = [
        "rank",
        "selected",
        "token",
        "primary_language",
        "play_count",
        "external_count",
        "total_count",
        "play_am",
        "play_mixed",
        "play_om",
        "external_am",
        "external_om",
        "base_token_count",
        "base_tokens",
        "score",
    ]
    output_path = cfg_path(cfg, "candidates")
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for rank, item in enumerate(eligible, start=1):
            item["rank"] = rank
            item["selected"] = "yes" if rank <= max_lexemes else "no"
            item["token"] = item.pop("word")
            writer.writerow({field: item[field] for field in fields})
    print(f"Wrote {rel_path(output_path)} ({len(eligible)} eligible; {len(selected_lexemes)} selected lexemes)")
    language_counts = Counter(item["primary_language"] for item in selected_lexemes)
    print(f"Selected language mix: {dict(sorted(language_counts.items()))}")
    print("Top selected lexemes:")
    for item in selected_lexemes[:20]:
        print(
            f"  {item['token']} [{item['primary_language']}] play={item['play_count']} "
            f"ext={item['external_count']} base={item['base_token_count']} ({item['base_tokens']}) score={item['score']}"
        )


def cmd_extend(args) -> None:
    cfg = load_config(args.config)
    tokenizer_cfg = cfg["tokenizer"]
    selection = cfg["selection"]
    candidates_path = cfg_path(cfg, "candidates")
    if not candidates_path.exists():
        raise SystemExit(f"Missing {candidates_path}; run select first.")
    selected_rows = [row for row in read_tsv(candidates_path) if row["selected"] == "yes"]
    if not (selection["min_lexemes"] <= len(selected_rows) <= selection["max_lexemes"]):
        raise SystemExit(f"Selected lexeme count {len(selected_rows)} outside configured range.")
    selected_rows.sort(key=lambda row: int(row["rank"]))
    lexemes = [row["token"] for row in selected_rows]

    tokenizer = load_tokenizer(cfg)
    base_len = len(tokenizer)
    base_vocab_size = tokenizer.vocab_size
    base_unk_token_ids = sorted(
        token_id
        for token_id in range(base_len)
        if tokenizer.convert_ids_to_tokens(token_id) == tokenizer.unk_token
    )
    token_entries = []
    intended = []
    prefix = tokenizer_cfg["leading_space_prefix"]
    normalized = bool(tokenizer_cfg["normalized"])
    for lexeme in lexemes:
        variants = []
        if selection["leading_space_variant"]:
            variants.append((prefix + lexeme, "leading_space", tokenizer_cfg["leading_space_single_word"]))
        variants.append((lexeme, "plain", tokenizer_cfg["plain_single_word"]))
        for content, variant, single_word in variants:
            token_entries.append(
                AddedToken(content, normalized=normalized, single_word=bool(single_word))
            )
            intended.append({"lexeme": lexeme, "variant": variant, "content": content})
    if len(token_entries) > selection["max_new_tokens"]:
        raise SystemExit(
            f"Refusing to add {len(token_entries)} entries; max_new_tokens={selection['max_new_tokens']}."
        )
    added_count = tokenizer.add_tokens(token_entries)
    if added_count != len(token_entries):
        raise SystemExit(f"add_tokens added {added_count} of {len(token_entries)} requested entries.")
    added_vocab = tokenizer.get_added_vocab()
    resolved_entries = []
    for intended_entry in intended:
        content = intended_entry["content"]
        if content not in added_vocab:
            raise SystemExit(f"Added token not found in tokenizer added vocabulary: {content!r}")
        token_id = added_vocab[content]
        resolved_entries.append(
            {
                **intended_entry,
                "id": token_id,
                "is_new": token_id >= base_len,
            }
        )
    new_entries = [entry for entry in resolved_entries if entry["is_new"]]
    actual_ids = [entry["id"] for entry in new_entries]
    if actual_ids != list(range(base_len, base_len + len(new_entries))):
        raise SystemExit("New token IDs are not contiguous from the base vocabulary length.")
    extended_len = len(tokenizer)
    if extended_len != base_len + len(new_entries):
        raise SystemExit(
            f"Unexpected extended length {extended_len}; base={base_len}, new={len(new_entries)}."
        )
    for entry in resolved_entries:
        entry["is_reused_base_token"] = not entry["is_new"]
    extended_dir = cfg_path(cfg, "extended_dir")
    extended_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(extended_dir)
    metadata = {
        "base_tokenizer": {
            "model_id": tokenizer_cfg["model_id"],
            "revision": tokenizer_cfg["revision"],
            "license": tokenizer_cfg["license"],
            "class": type(tokenizer).__name__,
            "vocab_size": base_vocab_size,
            "len": base_len,
            "unk_token": tokenizer.unk_token,
            "unk_token_id": tokenizer.unk_token_id,
            "unk_token_ids": base_unk_token_ids,
            "note": "Tokenizer encodes unknown characters with ID 3 while unk_token_id is configured as 4; both decode as <unk>.",
        },
        "selection": {
            "scope": "Play target corpus (Amharic, mixed, Afaan Oromoo); external corpus counts are reported only.",
            "min_play_frequency": selection["min_play_frequency"],
            "min_total_frequency": selection["min_total_frequency"],
            "min_word_length": selection["min_word_length"],
            "min_base_tokens": selection["min_base_tokens"],
            "max_lexemes": selection["max_lexemes"],
            "max_new_tokens": selection["max_new_tokens"],
            "leading_space_variant": selection["leading_space_variant"],
            "leading_space_prefix": prefix,
            "normalized": normalized,
            "leading_space_single_word": tokenizer_cfg["leading_space_single_word"],
            "plain_single_word": tokenizer_cfg["plain_single_word"],
            "score": "play_count * (base_token_count - 1)",
            "exclude_words": selection["exclude_words"],
            "source_file": rel_path(candidates_path),
            "selected_lexemes": lexemes,
        },
        "added": {
            "lexeme_count": len(lexemes),
            "requested_token_entries": len(resolved_entries),
            "new_token_count": len(new_entries),
            "reused_base_token_count": len(resolved_entries) - len(new_entries),
            "base_len": base_len,
            "extended_len": extended_len,
            "new_ids_start": base_len,
            "new_ids_end": extended_len - 1,
            "entries": resolved_entries,
        },
        "extended_tokenizer_dir": rel_path(extended_dir),
        "validation": None,
    }
    metadata_path = cfg_path(cfg, "metadata")
    write_json(metadata_path, metadata)
    print(
        f"Saved {rel_path(extended_dir)} | base_len={base_len} extended_len={extended_len} "
        f"| lexemes={len(lexemes)} new_tokens={len(new_entries)}"
    )
    print(f"Wrote {rel_path(metadata_path)}")


def cmd_validate(args) -> None:
    cfg = load_config(args.config)
    metadata_path = cfg_path(cfg, "metadata")
    extended_dir = cfg_path(cfg, "extended_dir")
    if not metadata_path.exists() or not extended_dir.exists():
        raise SystemExit("Missing extension metadata or extended tokenizer; run extend first.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    base_tokenizer = load_tokenizer(cfg, local_files_only=True)
    extended_tokenizer = AutoTokenizer.from_pretrained(extended_dir)
    base_len = len(base_tokenizer)
    extended_len = len(extended_tokenizer)
    checks = {}
    checks["base_length_matches"] = base_len == metadata["added"]["base_len"]
    checks["extended_length_matches"] = extended_len == metadata["added"]["extended_len"]
    requested_entries = metadata["added"]["entries"]
    new_entries = [entry for entry in requested_entries if entry["is_new"]]
    checks["extended_length_formula"] = extended_len == base_len + len(new_entries)

    base_vocab = base_tokenizer.get_vocab()
    extended_vocab = extended_tokenizer.get_vocab()
    old_mismatches = [
        token
        for token, token_id in base_vocab.items()
        if extended_vocab.get(token) != token_id
    ]
    checks["old_token_ids_unchanged"] = len(old_mismatches) == 0
    checks["old_vocab_checked"] = len(base_vocab)

    new_ids = [entry["id"] for entry in new_entries]
    checks["new_token_ids_contiguous"] = new_ids == list(range(base_len, extended_len))
    expected_entries = len(metadata["selection"]["selected_lexemes"]) * (
        2 if metadata["selection"]["leading_space_variant"] else 1
    )
    checks["all_requested_entries_resolved"] = len(requested_entries) == expected_entries
    checks["new_token_count_matches"] = len(new_entries) == metadata["added"]["new_token_count"]
    checks["reused_token_count_matches"] = (
        len(requested_entries) - len(new_entries) == metadata["added"]["reused_base_token_count"]
    )
    checks["selected_lexeme_count_in_range"] = (
        cfg["selection"]["min_lexemes"]
        <= len(metadata["selection"]["selected_lexemes"])
        <= cfg["selection"]["max_lexemes"]
    )
    checks["new_token_limit_respected"] = (
        len(new_entries) <= cfg["selection"]["max_new_tokens"]
        and len(requested_entries) <= cfg["selection"]["max_new_tokens"]
    )

    entries_by_lexeme = defaultdict(dict)
    for entry in requested_entries:
        actual = extended_tokenizer.convert_ids_to_tokens(entry["id"])
        entry["decoded_representation"] = actual
        entries_by_lexeme[entry["lexeme"]][entry["variant"]] = entry

    plain_id_failures = []
    mid_failures = []
    for lexeme, variants in entries_by_lexeme.items():
        if "plain" not in variants:
            plain_id_failures.append(lexeme)
            continue
        plain_ids = extended_tokenizer.encode(lexeme, add_special_tokens=False)
        if plain_ids != [variants["plain"]["id"]]:
            plain_id_failures.append(lexeme)
        if "leading_space" in variants:
            mid_text = "x " + lexeme + " y"
            mid_ids = extended_tokenizer.encode(mid_text, add_special_tokens=False)
            if variants["leading_space"]["id"] not in mid_ids:
                mid_failures.append(lexeme)
    checks["all_lexemes_single_token_at_start"] = len(plain_id_failures) == 0
    checks["all_leading_variants_used_mid_sentence"] = len(mid_failures) == 0
    checks["plain_failures"] = plain_id_failures
    checks["mid_failures"] = mid_failures

    rows, _, _, _ = build_unique_rows(cfg)
    rng = random.Random(cfg["validation"]["random_seed"])
    sample_size = min(cfg["validation"]["decode_sample_size"], len(rows))
    sample_rows = rng.sample(rows, sample_size)
    decode_results = {}
    outcomes = {}
    for name, tokenizer in (("base", base_tokenizer), ("extended", extended_tokenizer)):
        exact = 0
        content = 0
        previews = []
        content_fail_previews = []
        content_outcomes = []
        exact_outcomes = []
        for row in sample_rows:
            text = row["text"]
            ids = tokenizer.encode(text, add_special_tokens=False)
            decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            is_exact = decoded == text
            is_content = re.sub(r"\s+", "", decoded) == re.sub(r"\s+", "", text)
            content_outcomes.append(is_content)
            exact_outcomes.append(is_exact)
            exact += int(is_exact)
            content += int(is_content)
            if not is_exact and len(previews) < 3:
                previews.append({"text": text[:300], "decoded": decoded[:300], "content_ok": is_content})
            if not is_content and len(content_fail_previews) < 3:
                content_fail_previews.append({"text": text[:300], "decoded": decoded[:300]})
        outcomes[name] = {"content": content_outcomes, "exact": exact_outcomes}
        decode_results[name] = {
            "sample_size": sample_size,
            "exact_rate": round(exact / sample_size, 6) if sample_size else 0.0,
            "content_rate": round(content / sample_size, 6) if sample_size else 0.0,
            "non_exact_previews": previews,
            "content_failure_previews": content_fail_previews,
        }
    base_content = outcomes["base"]["content"]
    extended_content = outcomes["extended"]["content"]
    base_exact = outcomes["base"]["exact"]
    extended_exact = outcomes["extended"]["exact"]
    content_regressions = [
        {"text": sample_rows[index]["text"][:300]}
        for index, (before, after) in enumerate(zip(base_content, extended_content))
        if before and not after
    ]
    content_improvements = [
        {"text": sample_rows[index]["text"][:300]}
        for index, (before, after) in enumerate(zip(base_content, extended_content))
        if not before and after
    ]
    exact_regressions = [
        {
            "text": sample_rows[index]["text"][:300],
            "base_decoded": base_tokenizer.decode(
                base_tokenizer.encode(sample_rows[index]["text"], add_special_tokens=False),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )[:300],
            "extended_decoded": extended_tokenizer.decode(
                extended_tokenizer.encode(sample_rows[index]["text"], add_special_tokens=False),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )[:300],
        }
        for index, (before, after) in enumerate(zip(base_exact, extended_exact))
        if before and not after
    ]
    decode_results["comparison"] = {
        "baseline_content_ok": sum(base_content),
        "extended_content_ok": sum(extended_content),
        "content_regression_count": len(content_regressions),
        "content_regression_previews": content_regressions[:3],
        "content_improvement_count": len(content_improvements),
        "content_improvement_previews": content_improvements[:3],
        "baseline_exact_ok": sum(base_exact),
        "extended_exact_ok": sum(extended_exact),
        "exact_regression_count": len(exact_regressions),
        "exact_regression_previews": exact_regressions[:3],
        "note": "Baseline XLMRobertaTokenizer decode is not exact on some rare Unicode/special text (e.g. ellipsis, OOV ideographs). Validation requires no content regression versus baseline.",
    }
    checks["extended_decode_no_content_regression"] = len(content_regressions) == 0
    checks["extended_decode_content_at_least_baseline"] = sum(extended_content) >= sum(base_content)

    token_metrics = defaultdict(Counter)
    for row in rows:
        text = row["text"]
        language = row["language"]
        source = row["source"]
        before = len(base_tokenizer.encode(text, add_special_tokens=False))
        after = len(extended_tokenizer.encode(text, add_special_tokens=False))
        keys = (
            "overall",
            f"language:{language}",
            f"source:{source}",
            f"source_language:{source}:{language}",
        )
        for key in keys:
            token_metrics[key]["rows"] += 1
            token_metrics[key]["before"] += before
            token_metrics[key]["after"] += after
    token_counts = {}
    for key, values in sorted(token_metrics.items()):
        before = values["before"]
        after = values["after"]
        reduction = before - after
        token_counts[key] = {
            "rows": values["rows"],
            "before": before,
            "after": after,
            "reduction": reduction,
            "reduction_pct": round((reduction / before) * 100, 4) if before else 0.0,
            "tokens_per_row_before": round(before / values["rows"], 4) if values["rows"] else 0.0,
            "tokens_per_row_after": round(after / values["rows"], 4) if values["rows"] else 0.0,
        }
    checks["token_reduction_positive"] = (
        token_counts["overall"]["before"] > token_counts["overall"]["after"]
    )

    examples = []
    for word in cfg["validation"]["inspect_words"]:
        base_ids = base_tokenizer.encode(word, add_special_tokens=False)
        extended_ids = extended_tokenizer.encode(word, add_special_tokens=False)
        examples.append(
            {
                "text": word,
                "base_token_count": len(base_ids),
                "base_tokens": base_tokenizer.convert_ids_to_tokens(base_ids),
                "extended_token_count": len(extended_ids),
                "extended_tokens": extended_tokenizer.convert_ids_to_tokens(extended_ids),
            }
        )

    required = [
        "base_length_matches",
        "extended_length_matches",
        "extended_length_formula",
        "old_token_ids_unchanged",
        "new_token_ids_contiguous",
        "all_requested_entries_resolved",
        "new_token_count_matches",
        "reused_token_count_matches",
        "selected_lexeme_count_in_range",
        "new_token_limit_respected",
        "all_lexemes_single_token_at_start",
        "all_leading_variants_used_mid_sentence",
        "extended_decode_no_content_regression",
        "extended_decode_content_at_least_baseline",
        "token_reduction_positive",
    ]
    passed = all(checks[key] for key in required)
    validation = {
        "passed": passed,
        "required_checks": {key: checks[key] for key in required},
        "checks": checks,
        "decode": decode_results,
        "corpus_token_counts": token_counts,
        "inspect_examples": examples,
    }
    metadata["validation"] = validation
    write_json(metadata_path, metadata)
    print(f"Validation passed: {passed}")
    for key in required:
        print(f"  {key}: {checks[key]}")
    print(f"Wrote {rel_path(metadata_path)}")
    print("Token reduction:")
    for key in ("overall", "source:play", "source:external", "language:am", "language:mixed", "language:om"):
        if key in token_counts:
            values = token_counts[key]
            print(
                f"  {key}: {values['before']} -> {values['after']} "
                f"(-{values['reduction']}, {values['reduction_pct']}%)"
            )
    if not passed:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to TASK 009 tokenizer config.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "select", "extend", "validate"):
        subparsers.add_parser(command)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    commands = {
        "audit": cmd_audit,
        "select": cmd_select,
        "extend": cmd_extend,
        "validate": cmd_validate,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
