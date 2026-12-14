import argparse
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


AFFECT_NAMES = (
    "engagement",
    "confidence",
    "confusion",
    "frustration",
    "boredom",
    "anxiety",
)

ASSIST2017_AFFECT_SPECS = (
    ("confidence(FRUSTRATED)", "frustrated"),
    ("confidence(CONFUSED)", "confused"),
    ("confidence(CONCENTRATING)", "concentrating"),
    ("confidence(BORED)", "bored"),
    ("confidence(OFF TASK)", "off_task"),
    ("confidence(GAMING)", "gaming"),
)

ASSISTCHALL_AFFECT_SPECS = (
    ("RES_FRUSTRATED", "frustrated"),
    ("RES_CONFUSED", "confused"),
    ("RES_CONCENTRATING", "concentrating"),
    ("RES_BORED", "bored"),
)

ASSIST2012_AFFECT_SPECS = (
    ("Average_confidence(FRUSTRATED)", "frustrated"),
    ("Average_confidence(CONFUSED)", "confused"),
    ("Average_confidence(CONCENTRATING)", "concentrating"),
    ("Average_confidence(BORED)", "bored"),
)


def to_binary_correct(value) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if np.isnan(value):
            return 0
        return int(float(value) > 0.5)
    text = str(value).strip().lower()
    try:
        return int(float(text) > 0.5)
    except Exception:
        pass
    if text in {"1", "true", "t", "yes", "y"}:
        return 1
    return 0


def robust_zscore(x: np.ndarray) -> np.ndarray:
    valid = x[np.isfinite(x)]
    if valid.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)) + 1e-3)
    z = (x - med) / mad
    z = np.clip(z, -3.0, 3.0)
    return z.astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def serialize_affect(affect: np.ndarray) -> str:
    return "|".join(",".join(f"{float(v):.4f}" for v in row) for row in affect)


def serialize_concept_steps(concept_steps: Sequence[Sequence[int]]) -> str:
    parts = []
    for concept_ids in concept_steps:
        parts.append(",".join(str(int(v)) for v in concept_ids))
    return "|".join(parts)


def parse_positive_int_token(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = int(float(text))
    except Exception:
        return None
    if parsed <= 0:
        return None
    return str(parsed)


def split_skill_tokens(text: str) -> List[str]:
    if text is None:
        return []
    raw_text = str(text).strip()
    if not raw_text:
        return []
    pieces = re.split(r"(?:~~|[;|,~])", raw_text)
    tokens: List[str] = []
    for piece in pieces:
        token = parse_positive_int_token(piece)
        if token is not None:
            tokens.append(token)
    return tokens


def normalize_text_token(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def split_text_tokens(text: str) -> List[str]:
    token = normalize_text_token(text)
    if token is None:
        return []
    pieces = re.split(r"(?:~~|[;|,~])", token)
    tokens: List[str] = []
    for piece in pieces:
        clean = normalize_text_token(piece)
        if clean is not None:
            tokens.append(clean)
    return tokens


def unique_ordered_tokens(tokens: Sequence[str]) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for token in tokens:
        if token not in seen:
            ordered.append(token)
            seen.add(token)
    return ordered


def build_affect(responses: np.ndarray, time_sec: np.ndarray, attempts: np.ndarray) -> np.ndarray:
    length = len(responses)
    if length == 0:
        return np.zeros((0, 6), dtype=np.float32)

    r = responses.astype(np.float32)
    t = np.nan_to_num(time_sec.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    a = np.nan_to_num(attempts.astype(np.float32), nan=1.0, posinf=1.0, neginf=1.0)
    a = np.clip(a, 1.0, 8.0)

    tz = robust_zscore(np.log1p(t))
    slow = np.clip(tz, 0.0, None)
    fast = np.clip(-tz, 0.0, None)
    attempt_factor = np.clip((a - 1.0) / 4.0, 0.0, 1.0)

    rolling_acc = np.zeros((length,), dtype=np.float32)
    wrong_streak = np.zeros((length,), dtype=np.float32)
    correct_streak = np.zeros((length,), dtype=np.float32)
    for idx in range(length):
        left = max(0, idx - 4)
        rolling_acc[idx] = float(np.mean(r[left : idx + 1]))
        if r[idx] < 0.5:
            wrong_streak[idx] = wrong_streak[idx - 1] + 1.0 if idx > 0 else 1.0
            correct_streak[idx] = 0.0
        else:
            correct_streak[idx] = correct_streak[idx - 1] + 1.0 if idx > 0 else 1.0
            wrong_streak[idx] = 0.0

    confidence = sigmoid(2.3 * (rolling_acc - 0.5) + 0.35 * correct_streak - 0.65 * attempt_factor - 0.40 * slow)
    frustration = sigmoid(1.7 * (1.0 - rolling_acc) + 0.80 * wrong_streak + 0.80 * attempt_factor + 0.25 * slow)
    confusion = sigmoid(1.3 * (1.0 - rolling_acc) + 0.65 * attempt_factor + 0.35 * np.abs(tz))
    boredom = sigmoid(1.1 * (rolling_acc - 0.55) + 0.55 * correct_streak + 0.60 * fast - 0.25 * attempt_factor)
    anxiety = sigmoid(0.90 * slow + 0.70 * (1.0 - rolling_acc) + 0.30 * attempt_factor)
    engagement = sigmoid(1.20 * (1.0 - boredom) + 0.30 * (1.0 - attempt_factor) + 0.20 * (1.0 - np.clip(np.abs(tz) / 3.0, 0.0, 1.0)))

    affect = np.stack(
        [engagement, confidence, confusion, frustration, boredom, anxiety],
        axis=1,
    ).astype(np.float32)
    affect = np.clip(affect, 0.0, 1.0)

    for idx in range(1, length):
        affect[idx] = 0.70 * affect[idx - 1] + 0.30 * affect[idx]
    return affect


def resolve_assist2009_fixed_csv(raw_csv: str) -> str:
    candidates = [
        raw_csv,
        "/Users/wushijie/Desktop/workspace/data/assist2009/assistments_2009_2010_fixed.csv",
        "/Users/wushijie/Desktop/workspace/data/assist2009/assistments_2009_2010.csv",
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("No valid ASSIST2009 fixed interaction csv was found.")


def resolve_assist2009_skillbuilder_csv(skillbuilder_csv: str) -> str:
    candidates = [
        skillbuilder_csv,
        "/Users/wushijie/Desktop/workspace/data/assist2009/skill_builder_data.csv",
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("No valid ASSIST2009 skill builder csv was found.")


def build_problem_skill_union_from_fixed(df: pd.DataFrame) -> Dict[int, List[str]]:
    problem_to_tokens: Dict[int, List[str]] = {}
    for row in df.itertuples(index=False):
        problem_id = int(row.problem_id)
        tokens = split_skill_tokens(getattr(row, "list_skill_ids", ""))
        if not tokens:
            continue
        merged = list(problem_to_tokens.get(problem_id, []))
        merged.extend(tokens)
        problem_to_tokens[problem_id] = unique_ordered_tokens(merged)
    return problem_to_tokens


def build_problem_skill_union_from_text(
    df: pd.DataFrame,
    problem_col: str,
    skill_col: str,
    exclude_tokens: Optional[Sequence[str]] = None,
) -> Dict[int, List[str]]:
    excluded = {str(token).strip().lower() for token in (exclude_tokens or [])}
    problem_to_tokens: Dict[int, List[str]] = {}

    for row in df.itertuples(index=False):
        raw_problem = getattr(row, problem_col)
        if raw_problem is None:
            continue
        problem_id = int(raw_problem)
        merged = list(problem_to_tokens.get(problem_id, []))
        for token in split_text_tokens(getattr(row, skill_col, "")):
            if token.strip().lower() in excluded:
                continue
            merged.append(token)
        problem_to_tokens[problem_id] = unique_ordered_tokens(merged)

    return problem_to_tokens


def build_problem_skill_union_from_named_text(
    df: pd.DataFrame,
    problem_col: str,
    skill_col: str,
    exclude_tokens: Optional[Sequence[str]] = None,
) -> Dict[int, List[str]]:
    """Build a problem-to-KC map when KC values are names rather than integers."""
    excluded = {str(token).strip().lower() for token in (exclude_tokens or [])}
    problem_to_tokens: Dict[int, List[str]] = {}
    for row in df.itertuples(index=False):
        raw_problem = getattr(row, problem_col)
        if raw_problem is None:
            continue
        problem_id = int(raw_problem)
        merged = list(problem_to_tokens.get(problem_id, []))
        for token in split_text_tokens_named(getattr(row, skill_col, "")):
            if token.lower() not in excluded:
                merged.append(token)
        problem_to_tokens[problem_id] = unique_ordered_tokens(merged)
    return problem_to_tokens


def split_text_tokens_named(value) -> List[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    return [piece.strip() for piece in re.split(r"(?:~~|[;|,~])", text) if piece.strip()]


def build_problem_skill_union_from_skillbuilder(df: pd.DataFrame) -> Tuple[Dict[int, List[str]], Dict[str, str]]:
    problem_to_tokens: Dict[int, List[str]] = {}
    concept_name_map: Dict[str, str] = {}

    for row in df.itertuples(index=False):
        problem_id = int(row.problem_id)
        token = parse_positive_int_token(getattr(row, "skill_id", None))
        if token is None:
            continue
        merged = list(problem_to_tokens.get(problem_id, []))
        merged.append(token)
        problem_to_tokens[problem_id] = unique_ordered_tokens(merged)

        skill_name = str(getattr(row, "skill_name", "")).strip()
        if skill_name and skill_name.lower() != "nan" and token not in concept_name_map:
            concept_name_map[token] = skill_name

    return problem_to_tokens, concept_name_map


def merge_problem_skill_maps(*maps: Dict[int, List[str]]) -> Dict[int, List[str]]:
    merged: Dict[int, List[str]] = {}
    for cur_map in maps:
        for problem_id, tokens in cur_map.items():
            combo = list(merged.get(problem_id, []))
            combo.extend(tokens)
            merged[problem_id] = unique_ordered_tokens(combo)
    return merged


def build_sequence_rows(
    df: pd.DataFrame,
    problem_local_id: Dict[int, int],
    problem_concept_local_ids: Dict[int, List[int]],
    min_seq_len: int,
    max_seq_len: int,
    max_time_sec: float,
    affect_columns: Optional[Sequence[str]] = None,
    affect_conf_column: Optional[str] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    grouped = df.groupby("user_id", sort=False)

    for user_id, group in tqdm(grouped, total=grouped.ngroups, desc="build-question-seq"):
        local_problem_ids = [problem_local_id[int(v)] for v in group["problem_id"].tolist()]
        concept_steps = [problem_concept_local_ids[int(v)] for v in group["problem_id"].tolist()]
        responses = group["correct"].to_numpy(dtype=np.int64)
        attempts = group["attempt_count"].to_numpy(dtype=np.float32)
        hints = group["hint_count"].to_numpy(dtype=np.float32)
        raw_problem_ids = group["problem_id"].to_numpy(dtype=np.int64)

        time_sec = group["response_ms"].to_numpy(dtype=np.float32) / 1000.0
        time_sec = np.clip(time_sec, 0.0, float(max_time_sec))
        time_seq = np.log1p(time_sec).astype(np.float32)
        if affect_columns:
            affect = group[list(affect_columns)].to_numpy(dtype=np.float32)
            affect = np.nan_to_num(affect, nan=0.0, posinf=1.0, neginf=0.0)
            affect = np.clip(affect, 0.0, 1.0)
            if affect_conf_column and affect_conf_column in group.columns:
                affect_conf = group[affect_conf_column].to_numpy(dtype=np.float32)
                affect_conf = np.clip(
                    np.nan_to_num(affect_conf, nan=0.0, posinf=0.0, neginf=0.0),
                    0.0,
                    1.0,
                )
            else:
                affect_conf = np.ones((len(group),), dtype=np.float32)
        else:
            affect = build_affect(responses=responses, time_sec=time_sec, attempts=attempts)
            affect_conf = np.zeros((len(group),), dtype=np.float32)

        seq_len = len(responses)
        if seq_len < min_seq_len:
            continue

        chunk_idx = 0
        for start in range(0, seq_len, max_seq_len):
            end = min(start + max_seq_len, seq_len)
            if end - start < min_seq_len:
                continue

            sequence_id = f"{user_id}_{chunk_idx}" if seq_len > max_seq_len else str(user_id)
            chunk_concepts = concept_steps[start:end]
            sequence_row = {
                "user_id": str(user_id),
                "sequence_id": sequence_id,
                "problems": ",".join(str(int(v)) for v in local_problem_ids[start:end]),
                "raw_problem_ids": ",".join(str(int(v)) for v in raw_problem_ids[start:end]),
                "problem_concepts": serialize_concept_steps(chunk_concepts),
                "responses": ",".join(str(int(v)) for v in responses[start:end]),
                "time_seq": ",".join(f"{float(v):.4f}" for v in time_seq[start:end]),
                "hint_seq": ",".join(f"{float(v):.1f}" for v in hints[start:end]),
                "attempt_seq": ",".join(f"{float(v):.1f}" for v in attempts[start:end]),
                "affect_seq": serialize_affect(affect[start:end]),
            }
            if affect_columns:
                sequence_row["affect_conf_seq"] = ",".join(
                    f"{float(v):.1f}" for v in affect_conf[start:end]
                )
            rows.append(sequence_row)
            chunk_idx += 1

    return pd.DataFrame(rows)


def build_q_matrix(
    problem_local_id: Dict[int, int],
    concept_local_id: Dict[str, int],
    problem_to_skill_tokens: Dict[int, List[str]],
) -> np.ndarray:
    num_problems = max(problem_local_id.values()) if problem_local_id else 0
    num_concepts = max(concept_local_id.values()) if concept_local_id else 0
    q_matrix = np.zeros((num_problems + 1, num_concepts + 1), dtype=np.float32)

    for raw_problem_id, skill_tokens in problem_to_skill_tokens.items():
        if int(raw_problem_id) not in problem_local_id:
            continue
        local_problem = problem_local_id[int(raw_problem_id)]
        for skill_token in skill_tokens:
            local_concept = concept_local_id[skill_token]
            q_matrix[local_problem, local_concept] = 1.0
    return q_matrix


def build_metadata(
    dataset: str,
    raw_csv: str,
    sequence_csv: str,
    q_matrix_path: str,
    problem_local_id: Dict[int, int],
    concept_local_id: Dict[str, int],
    concept_name_map: Dict[str, str],
    problem_to_skill_tokens: Dict[int, List[str]],
    stats: Dict[str, object],
    affect_names: Sequence[str],
    extra_paths: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    inverse_concepts = {local_id: raw_key for raw_key, local_id in concept_local_id.items()}
    inverse_problems = {local_id: raw_id for raw_id, local_id in problem_local_id.items()}

    concepts = []
    for local_id in range(1, len(inverse_concepts) + 1):
        raw_key = inverse_concepts[local_id]
        concepts.append(
            {
                "local_id": int(local_id),
                "raw_skill_key": raw_key,
                "concept_name": concept_name_map.get(raw_key, raw_key),
            }
        )

    problems = []
    for local_id in range(1, len(inverse_problems) + 1):
        raw_problem_id = int(inverse_problems[local_id])
        skill_tokens = problem_to_skill_tokens.get(raw_problem_id, [])
        local_concepts = [concept_local_id[token] for token in skill_tokens if token in concept_local_id]
        problems.append(
            {
                "local_id": int(local_id),
                "raw_problem_id": raw_problem_id,
                "concept_ids": [int(v) for v in local_concepts],
                "concept_keys": list(skill_tokens),
            }
        )

    payload = {
        "model_name": "TriAffect-QCD",
        "dataset": dataset,
        "raw_csv": os.path.abspath(raw_csv),
        "sequence_csv": os.path.abspath(sequence_csv),
        "q_matrix_path": os.path.abspath(q_matrix_path),
        "num_problems": len(problem_local_id),
        "num_concepts": len(concept_local_id),
        "affect_names": list(affect_names),
        "stats": stats,
        "concepts": concepts,
        "problems": problems,
    }
    if extra_paths:
        for key, path in extra_paths.items():
            if path:
                payload[key] = os.path.abspath(path)
    return payload


def prepare_assist2009_question_level(args: argparse.Namespace) -> Tuple[str, str, str]:
    raw_csv = resolve_assist2009_fixed_csv(args.raw_csv)
    skillbuilder_csv = resolve_assist2009_skillbuilder_csv(args.skillbuilder_csv)
    fixed_usecols = [
        "order_id",
        "original",
        "user_id",
        "problem_id",
        "correct",
        "attempt_count",
        "hint_count",
        "ms_first_response_time",
        "list_skill_ids",
    ]
    skillbuilder_usecols = [
        "problem_id",
        "skill_id",
        "skill_name",
    ]

    fixed_df = pd.read_csv(
        raw_csv,
        usecols=lambda name: name in fixed_usecols,
        low_memory=False,
        encoding="ISO-8859-1",
        nrows=args.max_rows if args.max_rows > 0 else None,
    )
    skillbuilder_df = pd.read_csv(
        skillbuilder_csv,
        usecols=lambda name: name in skillbuilder_usecols,
        low_memory=False,
        encoding="ISO-8859-1",
    )

    if "attempt_count" not in fixed_df.columns:
        fixed_df["attempt_count"] = 1.0
    if "hint_count" not in fixed_df.columns:
        fixed_df["hint_count"] = 0.0
    if "ms_first_response_time" not in fixed_df.columns:
        fixed_df["ms_first_response_time"] = 0.0
    if "list_skill_ids" not in fixed_df.columns:
        fixed_df["list_skill_ids"] = ""
    if "original" not in fixed_df.columns:
        fixed_df["original"] = 1

    fixed_df = fixed_df.dropna(subset=["user_id", "problem_id", "correct"]).copy()
    fixed_df["user_id"] = fixed_df["user_id"].astype(str)
    fixed_df["order_id"] = pd.to_numeric(fixed_df["order_id"], errors="coerce")
    fixed_df["problem_id"] = pd.to_numeric(fixed_df["problem_id"], errors="coerce")
    fixed_df = fixed_df[np.isfinite(fixed_df["order_id"]) & np.isfinite(fixed_df["problem_id"])].copy()
    fixed_df["order_id"] = fixed_df["order_id"].astype(np.int64)
    fixed_df["problem_id"] = fixed_df["problem_id"].astype(np.int64)
    fixed_df["correct"] = fixed_df["correct"].apply(to_binary_correct).astype(np.int64)
    fixed_df["attempt_count"] = pd.to_numeric(fixed_df["attempt_count"], errors="coerce").fillna(1.0).clip(lower=1.0, upper=12.0)
    fixed_df["hint_count"] = pd.to_numeric(fixed_df["hint_count"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=12.0)
    fixed_df["response_ms"] = pd.to_numeric(fixed_df["ms_first_response_time"], errors="coerce").fillna(0.0).clip(lower=0.0)
    fixed_df["original"] = pd.to_numeric(fixed_df["original"], errors="coerce").fillna(0).astype(np.int64)
    fixed_df["list_skill_ids"] = fixed_df["list_skill_ids"].fillna("")

    if bool(args.original_only):
        fixed_df = fixed_df[fixed_df["original"] == 1].copy()

    fixed_df = fixed_df.sort_values(["user_id", "order_id", "problem_id"], kind="mergesort").reset_index(drop=True)
    fixed_df = fixed_df.drop_duplicates(subset=["user_id", "order_id", "problem_id"], keep="first").copy()

    if args.max_users > 0:
        keep_users = fixed_df["user_id"].drop_duplicates().head(args.max_users)
        fixed_df = fixed_df[fixed_df["user_id"].isin(set(keep_users.tolist()))].copy()

    if len(fixed_df) == 0:
        raise RuntimeError("No rows left after preprocessing.")

    skillbuilder_df = skillbuilder_df.dropna(subset=["problem_id", "skill_id"]).copy()
    skillbuilder_df["problem_id"] = pd.to_numeric(skillbuilder_df["problem_id"], errors="coerce")
    skillbuilder_df["skill_id"] = pd.to_numeric(skillbuilder_df["skill_id"], errors="coerce")
    skillbuilder_df = skillbuilder_df[np.isfinite(skillbuilder_df["problem_id"]) & np.isfinite(skillbuilder_df["skill_id"])].copy()
    skillbuilder_df["problem_id"] = skillbuilder_df["problem_id"].astype(np.int64)
    skillbuilder_df["skill_id"] = skillbuilder_df["skill_id"].astype(np.int64)

    fixed_problem_skill_map = build_problem_skill_union_from_fixed(fixed_df)
    skillbuilder_problem_skill_map, concept_name_map = build_problem_skill_union_from_skillbuilder(skillbuilder_df)
    problem_to_skill_tokens = merge_problem_skill_maps(fixed_problem_skill_map, skillbuilder_problem_skill_map)

    fixed_df["skill_tokens"] = fixed_df["problem_id"].map(lambda pid: problem_to_skill_tokens.get(int(pid), []))
    if bool(args.drop_unknown_skill):
        fixed_df = fixed_df[fixed_df["skill_tokens"].map(len) > 0].copy()

    problem_order: List[int] = []
    problem_seen = set()
    concept_order: List[str] = []
    concept_seen = set()
    for row in fixed_df.itertuples(index=False):
        raw_problem_id = int(row.problem_id)
        if raw_problem_id not in problem_seen:
            problem_order.append(raw_problem_id)
            problem_seen.add(raw_problem_id)
        for token in row.skill_tokens:
            if token not in concept_seen:
                concept_order.append(token)
                concept_seen.add(token)

    concept_local_id = {raw_key: idx + 1 for idx, raw_key in enumerate(concept_order)}
    problem_local_id = {raw_problem_id: idx + 1 for idx, raw_problem_id in enumerate(problem_order)}
    problem_concept_local_ids = {
        raw_problem_id: [concept_local_id[token] for token in skill_tokens]
        for raw_problem_id, skill_tokens in problem_to_skill_tokens.items()
        if raw_problem_id in problem_local_id
    }

    os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
    sequence_csv = os.path.join(os.path.abspath(args.out_dir), "assist2009_question_level.csv")
    q_matrix_path = os.path.join(os.path.abspath(args.out_dir), "q_matrix.npz")
    metadata_path = os.path.join(os.path.abspath(args.out_dir), "metadata.json")

    sequence_df = build_sequence_rows(
        df=fixed_df,
        problem_local_id=problem_local_id,
        problem_concept_local_ids=problem_concept_local_ids,
        min_seq_len=args.min_seq_len,
        max_seq_len=args.max_seq_len,
        max_time_sec=args.max_time_sec,
    )
    sequence_df.to_csv(sequence_csv, index=False)

    q_matrix = build_q_matrix(
        problem_local_id=problem_local_id,
        concept_local_id=concept_local_id,
        problem_to_skill_tokens=problem_to_skill_tokens,
    )
    np.savez_compressed(q_matrix_path, matrix=q_matrix)

    metadata = build_metadata(
        dataset="assist2009",
        raw_csv=raw_csv,
        sequence_csv=sequence_csv,
        q_matrix_path=q_matrix_path,
        problem_local_id=problem_local_id,
        concept_local_id=concept_local_id,
        concept_name_map=concept_name_map,
        problem_to_skill_tokens=problem_to_skill_tokens,
        affect_names=AFFECT_NAMES,
        stats={
            "fixed_rows_after_basic_clean": int(len(fixed_df)),
            "problem_count_with_skill_union": int(len(problem_to_skill_tokens)),
            "sequence_count": int(len(sequence_df)),
            "covered_problem_count": int(len(problem_local_id)),
            "covered_concept_count": int(len(concept_local_id)),
        },
        extra_paths={
            "skillbuilder_csv": skillbuilder_csv,
        },
    )
    with open(metadata_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)

    return sequence_csv, q_matrix_path, metadata_path


def resolve_assist2017_csv(raw_csv: str) -> str:
    candidates = [
        raw_csv,
        "/Users/wushijie/Desktop/workspace/data/assist2017/anonymized_full_release_competition_dataset.csv",
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("No valid ASSIST2017 interaction csv was found.")


def resolve_assist2012_csv(raw_csv: str) -> str:
    candidates = [
        raw_csv,
        "/Users/wushijie/Desktop/workspace/data/assist2012_2013/2012-2013-data-with-predictions-4-final.csv",
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("No valid ASSIST2012 interaction csv was found.")


def prepare_assist2012_question_level(args: argparse.Namespace, *, capture_events=None, encoding=None) -> Tuple[str, str, str]:
    raw_csv = resolve_assist2012_csv(args.raw_csv)
    affect_columns = [column_name for column_name, _ in ASSIST2012_AFFECT_SPECS]
    affect_names = [alias for _, alias in ASSIST2012_AFFECT_SPECS]
    usecols = [
        "user_id",
        "skill",
        "skill_id",
        "problem_id",
        "correct",
        "start_time",
        "end_time",
        "hint_count",
        "attempt_count",
        "ms_first_response",
        "problem_log_id",
        "sequence_id",
        "position",
        "original",
    ] + affect_columns

    if capture_events is not None:
        usecols.extend(("problem_type", "problemType", "answer_type"))
    raw_df = pd.read_csv(
        raw_csv,
        usecols=lambda name: name in usecols,
        low_memory=False,
        encoding=encoding,
        nrows=args.max_rows if args.max_rows > 0 else None,
    )
    raw_rows_before_clean = int(len(raw_df))

    if "original" not in raw_df.columns:
        raw_df["original"] = 1
    if "hint_count" not in raw_df.columns:
        raw_df["hint_count"] = 0.0
    if "attempt_count" not in raw_df.columns:
        raw_df["attempt_count"] = 1.0
    if "ms_first_response" not in raw_df.columns:
        raw_df["ms_first_response"] = 0.0

    raw_df = raw_df.dropna(subset=["user_id", "problem_id", "correct", "start_time"]).copy()
    raw_df["user_id"] = raw_df["user_id"].astype(str)
    raw_df["problem_id"] = pd.to_numeric(raw_df["problem_id"], errors="coerce")
    raw_df["correct"] = raw_df["correct"].apply(to_binary_correct).astype(np.int64)
    raw_df["hint_count"] = pd.to_numeric(raw_df["hint_count"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=12.0)
    raw_df["attempt_count"] = pd.to_numeric(raw_df["attempt_count"], errors="coerce").fillna(1.0).clip(lower=1.0, upper=12.0)
    raw_df["response_ms"] = pd.to_numeric(raw_df["ms_first_response"], errors="coerce").fillna(0.0).clip(lower=0.0)
    raw_df["original"] = pd.to_numeric(raw_df["original"], errors="coerce").fillna(0).astype(np.int64)
    raw_df["skill"] = raw_df["skill"].map(lambda value: normalize_text_token(value) or "")
    raw_df["skill_id"] = pd.to_numeric(raw_df["skill_id"], errors="coerce")
    timestamp_options = {"errors": "coerce"}
    if int(pd.__version__.split(".")[0]) >= 2:
        timestamp_options["format"] = "mixed"
    raw_df["start_ts"] = pd.to_datetime(raw_df["start_time"], **timestamp_options)
    raw_df["end_ts"] = (
        pd.to_datetime(raw_df["end_time"], **timestamp_options)
        if "end_time" in raw_df.columns
        else pd.NaT
    )
    raw_df["position"] = pd.to_numeric(raw_df["position"], errors="coerce").fillna(-1.0)
    raw_df["problem_log_id"] = pd.to_numeric(raw_df["problem_log_id"], errors="coerce").fillna(-1.0)
    raw_df = raw_df[
        np.isfinite(raw_df["problem_id"].to_numpy(dtype=np.float64))
        & raw_df["start_ts"].notna()
    ].copy()
    raw_df["problem_id"] = raw_df["problem_id"].astype(np.int64)

    affect_numeric = raw_df[affect_columns].apply(pd.to_numeric, errors="coerce")
    affect_finite = np.isfinite(affect_numeric.to_numpy(dtype=np.float64))
    affect_in_range = (
        (affect_numeric.to_numpy(dtype=np.float64) >= 0.0)
        & (affect_numeric.to_numpy(dtype=np.float64) <= 1.0)
    )
    raw_df["_detector_affect_available"] = np.all(
        affect_finite & affect_in_range,
        axis=1,
    ).astype(np.float32)
    for column_name in affect_columns:
        raw_df[column_name] = affect_numeric[column_name].fillna(0.0).clip(
            lower=0.0,
            upper=1.0,
        )

    if bool(args.original_only):
        raw_df = raw_df[raw_df["original"] == 1].copy()

    if args.max_users > 0:
        keep_users = raw_df["user_id"].drop_duplicates().head(args.max_users)
        raw_df = raw_df[raw_df["user_id"].isin(set(keep_users.tolist()))].copy()

    if len(raw_df) == 0:
        raise RuntimeError("No rows left after ASSIST2012 basic cleaning.")

    raw_df = raw_df.sort_values(
        ["user_id", "start_ts", "position", "problem_id", "problem_log_id", "end_ts"],
        kind="mergesort",
    ).reset_index(drop=True)

    concept_name_map: Dict[str, str] = {}
    problem_to_skill_tokens: Dict[int, List[str]] = {}
    resolved_skill_tokens: List[List[str]] = []

    for row in raw_df.itertuples(index=False):
        tokens: List[str] = []
        skill_id_token = parse_positive_int_token(getattr(row, "skill_id", None))
        skill_text = normalize_text_token(getattr(row, "skill", ""))
        if skill_id_token is not None:
            token = f"sid_{skill_id_token}"
            tokens.append(token)
            concept_name_map[token] = skill_text or f"skill_{skill_id_token}"
        elif skill_text and skill_text.lower() != "noskill":
            for piece in split_text_tokens(skill_text):
                if piece.lower() == "noskill":
                    continue
                token = f"st_{piece}"
                tokens.append(token)
                concept_name_map.setdefault(token, piece)
        tokens = unique_ordered_tokens(tokens)
        resolved_skill_tokens.append(tokens)
        if not tokens:
            continue
        problem_id = int(getattr(row, "problem_id"))
        merged = list(problem_to_skill_tokens.get(problem_id, []))
        merged.extend(tokens)
        problem_to_skill_tokens[problem_id] = unique_ordered_tokens(merged)

    raw_df["skill_tokens"] = resolved_skill_tokens
    if bool(args.drop_unknown_skill):
        raw_df = raw_df[raw_df["skill_tokens"].map(len) > 0].copy()

    if len(raw_df) == 0:
        raise RuntimeError("No ASSIST2012 interaction rows left after skill filtering.")

    problem_order: List[int] = []
    problem_seen = set()
    concept_order: List[str] = []
    concept_seen = set()
    for row in raw_df.itertuples(index=False):
        raw_problem_id = int(row.problem_id)
        if raw_problem_id not in problem_seen:
            problem_order.append(raw_problem_id)
            problem_seen.add(raw_problem_id)
        for token in row.skill_tokens:
            if token not in concept_seen:
                concept_order.append(token)
                concept_seen.add(token)

    concept_local_id = {raw_key: idx + 1 for idx, raw_key in enumerate(concept_order)}
    problem_local_id = {raw_problem_id: idx + 1 for idx, raw_problem_id in enumerate(problem_order)}
    problem_concept_local_ids = {
        raw_problem_id: [concept_local_id[token] for token in skill_tokens]
        for raw_problem_id, skill_tokens in problem_to_skill_tokens.items()
        if raw_problem_id in problem_local_id
    }

    os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
    sequence_csv = os.path.join(os.path.abspath(args.out_dir), "assist2012_question_level.csv")
    q_matrix_path = os.path.join(os.path.abspath(args.out_dir), "q_matrix.npz")
    metadata_path = os.path.join(os.path.abspath(args.out_dir), "metadata.json")

    if capture_events is not None:
        capture_events(raw_df, problem_local_id, concept_local_id)

    sequence_df = build_sequence_rows(
        df=raw_df,
        problem_local_id=problem_local_id,
        problem_concept_local_ids=problem_concept_local_ids,
        min_seq_len=args.min_seq_len,
        max_seq_len=args.max_seq_len,
        max_time_sec=args.max_time_sec,
        affect_columns=affect_columns,
        affect_conf_column="_detector_affect_available",
    )
    sequence_df.to_csv(sequence_csv, index=False)

    q_matrix = build_q_matrix(
        problem_local_id=problem_local_id,
        concept_local_id=concept_local_id,
        problem_to_skill_tokens=problem_to_skill_tokens,
    )
    np.savez_compressed(q_matrix_path, matrix=q_matrix)

    metadata = build_metadata(
        dataset="assist2012",
        raw_csv=raw_csv,
        sequence_csv=sequence_csv,
        q_matrix_path=q_matrix_path,
        problem_local_id=problem_local_id,
        concept_local_id=concept_local_id,
        concept_name_map=concept_name_map,
        problem_to_skill_tokens=problem_to_skill_tokens,
        affect_names=affect_names,
        stats={
            "raw_rows_before_clean": raw_rows_before_clean,
            "rows_after_basic_clean": int(len(raw_df)),
            "problem_count_with_skill_union": int(len(problem_to_skill_tokens)),
            "sequence_count": int(len(sequence_df)),
            "covered_problem_count": int(len(problem_local_id)),
            "covered_concept_count": int(len(concept_local_id)),
            "detector_affect_observed_row_count": int(
                (raw_df["_detector_affect_available"] > 0.5).sum()
            ),
            "detector_affect_missing_or_invalid_row_count": int(
                (raw_df["_detector_affect_available"] <= 0.5).sum()
            ),
            "detector_affect_observed_rate": float(
                raw_df["_detector_affect_available"].mean()
            ),
        },
    )
    metadata.update(
        {
            "affect_schema_version": "assist2012_detector_affect_v1",
            "affect_source_kind": "detector_provided_probabilities",
            "affect_source_columns": list(affect_columns),
            "affect_availability_field": "affect_conf_seq",
            "affect_target_offset": 1,
            "affect_claim_boundary": (
                "The four values are dataset-provided detector probabilities. "
                "They are not ground-truth emotion or direct student self-report. "
                "A completed interaction may update state only for later-response prediction."
            ),
        }
    )
    with open(metadata_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)

    return sequence_csv, q_matrix_path, metadata_path


def parse_numeric_timestamp(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= int(round(len(series) * 0.95)):
        return numeric.astype(np.float64)

    parsed = pd.to_datetime(series, errors="coerce")
    parsed_ms = parsed.astype("int64").astype(np.float64) / 1e9
    parsed_ms[parsed.isna()] = np.nan
    return pd.Series(parsed_ms, index=series.index)


def prepare_assist2017_question_level(args: argparse.Namespace) -> Tuple[str, str, str]:
    return _prepare_assist_question_level(args, ASSIST2017_AFFECT_SPECS, "assist2017")


def prepare_assistchall_question_level(args: argparse.Namespace) -> Tuple[str, str, str]:
    return _prepare_assist_question_level(args, ASSISTCHALL_AFFECT_SPECS, "assistchall")


def _prepare_assist_question_level(
    args: argparse.Namespace,
    affect_specs: Sequence[Tuple[str, str]],
    dataset_name: str,
) -> Tuple[str, str, str]:
    raw_csv = os.path.abspath(args.raw_csv)
    if not os.path.isfile(raw_csv):
        raise FileNotFoundError(f"ASSIST input CSV not found: {raw_csv}")
    affect_columns = [column_name for column_name, _ in affect_specs]
    affect_names = [alias for _, alias in affect_specs]
    usecols = [
        "studentId",
        "skill",
        "problemId",
        "correct",
        "startTime",
        "endTime",
        "timeTaken",
        "hintCount",
        "attemptCount",
        "action_num",
    ] + affect_columns

    raw_df = pd.read_csv(
        raw_csv,
        usecols=lambda name: name in usecols,
        low_memory=False,
        nrows=args.max_rows if args.max_rows > 0 else None,
    )
    raw_rows_before_clean = int(len(raw_df))

    raw_df = raw_df.dropna(subset=["studentId", "problemId", "correct", "skill", "startTime"]).copy()
    raw_df["studentId"] = raw_df["studentId"].astype(str)
    raw_df["problemId"] = pd.to_numeric(raw_df["problemId"], errors="coerce")
    raw_df["correct"] = raw_df["correct"].apply(to_binary_correct).astype(np.int64)
    raw_df["timeTaken"] = pd.to_numeric(raw_df["timeTaken"], errors="coerce").fillna(0.0).clip(lower=0.0)
    raw_df["hintCount"] = pd.to_numeric(raw_df["hintCount"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=12.0)
    raw_df["attemptCount"] = pd.to_numeric(raw_df["attemptCount"], errors="coerce").fillna(1.0).clip(lower=1.0, upper=12.0)
    raw_df["action_num"] = pd.to_numeric(raw_df["action_num"], errors="coerce").fillna(-1.0)
    raw_df["start_ts"] = parse_numeric_timestamp(raw_df["startTime"])
    raw_df["end_ts"] = parse_numeric_timestamp(raw_df["endTime"]) if "endTime" in raw_df.columns else np.nan
    raw_df["skill"] = raw_df["skill"].map(lambda value: normalize_text_token(value) or "")
    raw_df = raw_df[
        np.isfinite(raw_df["problemId"].to_numpy(dtype=np.float64))
        & np.isfinite(raw_df["start_ts"].to_numpy(dtype=np.float64))
        & raw_df["skill"].astype(str).str.len().gt(0)
    ].copy()

    raw_df["problemId"] = raw_df["problemId"].astype(np.int64)
    raw_df["response_ms"] = (raw_df["timeTaken"] * 1000.0).astype(np.float32)
    for column_name in affect_columns:
        raw_df[column_name] = pd.to_numeric(raw_df[column_name], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)

    raw_df = raw_df.sort_values(
        ["studentId", "start_ts", "action_num", "problemId", "end_ts"],
        kind="mergesort",
    ).reset_index(drop=True)

    if args.max_users > 0:
        keep_users = raw_df["studentId"].drop_duplicates().head(args.max_users)
        raw_df = raw_df[raw_df["studentId"].isin(set(keep_users.tolist()))].copy()

    if len(raw_df) == 0:
        raise RuntimeError("No rows left after ASSIST2017 basic cleaning.")

    skill_builder = (
        build_problem_skill_union_from_named_text
        if dataset_name == "assistchall"
        else build_problem_skill_union_from_text
    )
    excluded_skill_tokens = [] if dataset_name == "assistchall" else ["noskill"]
    problem_to_skill_tokens = skill_builder(
        raw_df,
        problem_col="problemId",
        skill_col="skill",
        exclude_tokens=excluded_skill_tokens,
    )
    concept_name_map = {token: token for tokens in problem_to_skill_tokens.values() for token in tokens}

    interaction_rows: List[Dict[str, object]] = []
    duplicate_group_count = 0
    collapsed_row_count = 0
    grouped = raw_df.groupby(["studentId", "start_ts", "problemId"], sort=False)
    for (user_id, start_ts, problem_id), group in grouped:
        group = group.sort_values(["action_num", "end_ts"], kind="mergesort")
        if len(group) > 1:
            duplicate_group_count += 1
            collapsed_row_count += len(group) - 1

        last_row = group.iloc[-1]
        end_ts = group["end_ts"].dropna().max() if "end_ts" in group.columns else np.nan
        elapsed_ms = 0.0
        if pd.notna(end_ts):
            elapsed_ms = max(0.0, float(end_ts - start_ts) * 1000.0)

        response_ms = max(
            float(group["response_ms"].max()),
            float(last_row["response_ms"]),
            elapsed_ms,
        )

        row = {
            "user_id": str(user_id),
            "start_ts": float(start_ts),
            "sort_action_num": float(last_row["action_num"]),
            "problem_id": int(problem_id),
            "correct": int(last_row["correct"]),
            "attempt_count": float(group["attemptCount"].max()),
            "hint_count": float(group["hintCount"].max()),
            "response_ms": float(response_ms),
        }
        for column_name in affect_columns:
            row[column_name] = float(last_row[column_name])
        interaction_rows.append(row)

    interaction_df = pd.DataFrame(interaction_rows)
    interaction_df = interaction_df.sort_values(
        ["user_id", "start_ts", "sort_action_num", "problem_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    interaction_df["skill_tokens"] = interaction_df["problem_id"].map(lambda pid: problem_to_skill_tokens.get(int(pid), []))
    if bool(args.drop_unknown_skill):
        interaction_df = interaction_df[interaction_df["skill_tokens"].map(len) > 0].copy()

    if len(interaction_df) == 0:
        raise RuntimeError("No ASSIST2017 interaction rows left after skill filtering.")

    problem_order: List[int] = []
    problem_seen = set()
    concept_order: List[str] = []
    concept_seen = set()
    for row in interaction_df.itertuples(index=False):
        raw_problem_id = int(row.problem_id)
        if raw_problem_id not in problem_seen:
            problem_order.append(raw_problem_id)
            problem_seen.add(raw_problem_id)
        for token in row.skill_tokens:
            if token not in concept_seen:
                concept_order.append(token)
                concept_seen.add(token)

    concept_local_id = {raw_key: idx + 1 for idx, raw_key in enumerate(concept_order)}
    problem_local_id = {raw_problem_id: idx + 1 for idx, raw_problem_id in enumerate(problem_order)}
    problem_concept_local_ids = {
        raw_problem_id: [concept_local_id[token] for token in skill_tokens]
        for raw_problem_id, skill_tokens in problem_to_skill_tokens.items()
        if raw_problem_id in problem_local_id
    }

    os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
    sequence_csv = os.path.join(os.path.abspath(args.out_dir), f"{dataset_name}_question_level.csv")
    q_matrix_path = os.path.join(os.path.abspath(args.out_dir), "q_matrix.npz")
    metadata_path = os.path.join(os.path.abspath(args.out_dir), "metadata.json")

    sequence_df = build_sequence_rows(
        df=interaction_df,
        problem_local_id=problem_local_id,
        problem_concept_local_ids=problem_concept_local_ids,
        min_seq_len=args.min_seq_len,
        max_seq_len=args.max_seq_len,
        max_time_sec=args.max_time_sec,
        affect_columns=affect_columns,
    )
    sequence_df.to_csv(sequence_csv, index=False)

    q_matrix = build_q_matrix(
        problem_local_id=problem_local_id,
        concept_local_id=concept_local_id,
        problem_to_skill_tokens=problem_to_skill_tokens,
    )
    np.savez_compressed(q_matrix_path, matrix=q_matrix)

    metadata = build_metadata(
        dataset=dataset_name,
        raw_csv=raw_csv,
        sequence_csv=sequence_csv,
        q_matrix_path=q_matrix_path,
        problem_local_id=problem_local_id,
        concept_local_id=concept_local_id,
        concept_name_map=concept_name_map,
        problem_to_skill_tokens=problem_to_skill_tokens,
        affect_names=affect_names,
        stats={
            "raw_rows_before_clean": raw_rows_before_clean,
            "rows_after_basic_clean": int(len(raw_df)),
            "problem_count_with_skill_union": int(len(problem_to_skill_tokens)),
            "duplicate_interaction_groups": int(duplicate_group_count),
            "rows_collapsed_by_interaction_aggregate": int(collapsed_row_count),
            "interaction_rows_after_aggregate": int(len(interaction_df)),
            "sequence_count": int(len(sequence_df)),
            "covered_problem_count": int(len(problem_local_id)),
            "covered_concept_count": int(len(concept_local_id)),
            "max_skills_per_problem": int(max((len(tokens) for tokens in problem_to_skill_tokens.values()), default=0)),
        },
    )
    with open(metadata_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)

    metadata.update(
        {
            "affect_schema_version": f"{dataset_name}_RES_affect_v1",
            "affect_source_kind": "dataset_provided_detector_probabilities",
            "affect_source_columns": list(affect_columns),
            "affect_availability_field": "affect_conf_seq",
            "affect_target_offset": 1,
            "affect_claim_boundary": (
                "RES values are dataset-provided detector probabilities, not ground-truth "
                "emotion or direct student self-report. A completed interaction may update "
                "state only for later-response prediction."
            ),
        }
    )
    with open(metadata_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)

    return sequence_csv, q_matrix_path, metadata_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="assist2009", choices=["assist2009", "assist2012", "assist2017"])
    parser.add_argument(
        "--raw_csv",
        type=str,
        default="/Users/wushijie/Desktop/workspace/data/assist2009/assistments_2009_2010_fixed.csv",
    )
    parser.add_argument(
        "--skillbuilder_csv",
        type=str,
        default="/Users/wushijie/Desktop/workspace/data/assist2009/skill_builder_data.csv",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/Users/wushijie/Desktop/workspace/data/assist2009/triaffect_qcd",
    )
    parser.add_argument("--min_seq_len", type=int, default=3)
    parser.add_argument("--max_seq_len", type=int, default=200)
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--max_users", type=int, default=0)
    parser.add_argument("--max_time_sec", type=float, default=1800.0)
    parser.add_argument("--original_only", type=int, default=1)
    parser.add_argument("--drop_unknown_skill", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.dataset == "assist2017":
        sequence_csv, q_matrix_path, metadata_path = prepare_assist2017_question_level(args)
    elif args.dataset == "assist2012":
        sequence_csv, q_matrix_path, metadata_path = prepare_assist2012_question_level(args)
    else:
        sequence_csv, q_matrix_path, metadata_path = prepare_assist2009_question_level(args)
    print(f"[save] sequence_csv={sequence_csv}")
    print(f"[save] q_matrix_path={q_matrix_path}")
    print(f"[save] metadata_path={metadata_path}")


if __name__ == "__main__":
    main()
