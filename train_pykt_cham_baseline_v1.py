#!/usr/bin/env python3
"""Run one PyKT baseline on the frozen CHAM-KT sequence-block protocol."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset


SEED = 42
MAX_EPOCHS = 200
PATIENCE = 10
MIN_DELTA = 0.001
MODELS = ("dkt", "akt", "dkvmn", "sakt", "lpkt", "qikt")
EXPECTED_BUNDLE_SHA256 = {
    "assist2009": "49a80ed571e6b08bfcbcddaeb721a76ac8e2d6465836af396c2251f0ae28d4ef",
    "junyi": "7a399fefd93cd35ad7b98c101d444e775610722845c4032c76fd004893a2a41d",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("assist2009", "junyi"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--pykt_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight_only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_payload(bundle: Path, dataset: str) -> tuple[dict[str, np.ndarray], dict]:
    member = "payload/assist09.npz" if dataset == "assist2009" else "payload/junyi.npz"
    meta_member = "payload/data.json"
    with zipfile.ZipFile(bundle) as archive:
        arrays = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
        data = {name: arrays[name] for name in arrays.files}
        metadata = json.loads(archive.read(meta_member))
    return data, metadata


def sequence_indices(total: int, fold: int) -> tuple[list[int], list[int]]:
    indices = list(range(total))
    random.Random(SEED).shuffle(indices)
    start, end = total * fold // 5, total * (fold + 1) // 5
    return indices[:start] + indices[end:], indices[start:end]


def student_bucket(user: str) -> int:
    token = ("peer-alpha-inner/42/" + user).encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest(), "big") % 5


def build_sequences(data: dict[str, np.ndarray], dataset: str) -> list[dict]:
    sequences = []
    for index, user in enumerate(data["users"]):
        start, end = map(int, data["offsets"][index : index + 2])
        item_ids = data["item"][start:end].astype(np.int64) - 1
        concept_ids = data["skill"][start:end].astype(np.int64) - 1
        responses = data["y"][start:end].astype(np.int64)
        entry = {
            "user": str(user),
            "q": item_ids,
            "c": concept_ids,
            "r": responses,
        }
        if dataset == "junyi":
            timestamps = data["timestamp"][start:end].astype(np.int64)
            gap_minutes = np.zeros(len(timestamps), dtype=np.int64)
            gap_minutes[1:] = np.maximum(
                (timestamps[1:] - timestamps[:-1]) // 60_000_000, 0
            )
            entry["it"] = np.minimum(
                np.floor(np.log2(gap_minutes + 1)).astype(np.int64), 15
            )
        else:
            entry["it"] = np.zeros(len(item_ids), dtype=np.int64)
        sequences.append(entry)
    return sequences


class SequenceDataset(Dataset):
    def __init__(self, sequences: list[dict], indices: list[int], model: str):
        self.rows = [sequences[index] for index in indices]
        self.model = model

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        values = {
            "qseqs": torch.as_tensor(row["q"][:-1], dtype=torch.long),
            "shft_qseqs": torch.as_tensor(row["q"][1:], dtype=torch.long),
            "cseqs": torch.as_tensor(row["c"][:-1], dtype=torch.long),
            "shft_cseqs": torch.as_tensor(row["c"][1:], dtype=torch.long),
            "rseqs": torch.as_tensor(row["r"][:-1], dtype=torch.long),
            "shft_rseqs": torch.as_tensor(row["r"][1:], dtype=torch.long),
            "tseqs": torch.zeros(len(row["r"]) - 1, dtype=torch.long),
            "shft_tseqs": torch.zeros(len(row["r"]) - 1, dtype=torch.long),
            "itseqs": torch.as_tensor(row["it"][:-1], dtype=torch.long),
            "shft_itseqs": torch.as_tensor(row["it"][1:], dtype=torch.long),
            "masks": torch.ones(len(row["r"]) - 1, dtype=torch.bool),
            "smasks": torch.ones(len(row["r"]) - 1, dtype=torch.bool),
        }
        if self.model == "qikt":
            values["cseqs"] = values["cseqs"].unsqueeze(-1)
            values["shft_cseqs"] = values["shft_cseqs"].unsqueeze(-1)
        elif self.model == "lpkt":
            values["shft_rseqs"] = values["shft_rseqs"].float()
        return values


def collate_sequences(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_length = max(row["rseqs"].shape[0] for row in rows)
    batch = {}
    for key in rows[0]:
        sample = rows[0][key]
        trailing_shape = sample.shape[1:]
        fill_value = False if sample.dtype == torch.bool else 0
        output = torch.full(
            (len(rows), max_length, *trailing_shape),
            fill_value,
            dtype=sample.dtype,
        )
        for row_index, row in enumerate(rows):
            length = row[key].shape[0]
            output[row_index, :length] = row[key]
        batch[key] = output
    valid = torch.zeros((len(rows), max_length), dtype=torch.bool)
    for row_index, row in enumerate(rows):
        valid[row_index, : row["rseqs"].shape[0]] = True
    batch["masks"] = valid
    batch["smasks"] = valid.clone()
    return batch


def make_model(model_name: str, data: dict[str, np.ndarray], dataset: str, out_dir: Path):
    from pykt.models.init_model import init_model

    item_count = int(data["q"].shape[0] - 1)
    concept_count = int(data["skill"].max())
    data_config = {
        "num_q": item_count,
        "num_c": concept_count,
        "max_concepts": 1,
        "emb_path": "",
        "maxlen": 500,
        "num_at": 1,
        "num_it": 16,
        "dpath": str(out_dir / "lpkt_support"),
    }
    model_specs = {
        "dkt": ("qid", {"emb_size": 200, "dropout": 0.1}),
        "akt": (
            "qid",
            {
                "d_model": 256,
                "d_ff": 512,
                "num_attn_heads": 8,
                "n_blocks": 4,
                "dropout": 0.2,
            },
        ),
        "dkvmn": ("qid", {"dim_s": 200, "size_m": 50, "dropout": 0.2}),
        "sakt": (
            "qid",
            {
                "seq_len": 500,
                "emb_size": 256,
                "num_attn_heads": 8,
                "num_en": 1,
                "dropout": 0.2,
            },
        ),
        "lpkt": (
            "qid",
            {
                "d_a": 64,
                "d_e": 64,
                "d_k": 64,
                "gamma": 0.03,
                "dropout": 0.2,
                "use_time": dataset == "junyi",
            },
        ),
        "qikt": (
            "iekt",
            {
                "emb_size": 300,
                "dropout": 0.4,
                "mlp_layer_num": 2,
                "other_config": {
                    "output_mode": "an",
                    "loss_q_all_lambda": 0,
                    "loss_c_all_lambda": 0,
                    "loss_q_next_lambda": 0,
                    "loss_c_next_lambda": 0,
                    "output_q_all_lambda": 1,
                    "output_c_all_lambda": 1,
                    "output_q_next_lambda": 0,
                    "output_c_next_lambda": 1,
                },
            },
        ),
    }
    emb_type, model_config = model_specs[model_name]
    if model_name == "lpkt":
        support = Path(data_config["dpath"])
        support.mkdir(parents=True, exist_ok=True)
        # Frozen IDs are one-based. PyKT uses zero-based IDs and an extra
        # row and concept-state column, both after the real IDs.
        matrix = np.zeros((item_count + 1, concept_count + 1), dtype=np.float32)
        matrix[:item_count, :concept_count] = data["q"][1 : item_count + 1, 1 : concept_count + 1]
        np.savez_compressed(support / "qmatrix.npz", matrix=matrix)
    model = init_model(model_name, model_config, data_config, emb_type)
    if model is None:
        raise RuntimeError(f"PyKT could not initialize {model_name}")
    return model, {"emb_type": emb_type, "model_config": model_config}, data_config


def forward_probabilities(model, model_name: str, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    q = batch["qseqs"]
    c = batch["cseqs"]
    r = batch["rseqs"]
    qshft = batch["shft_qseqs"]
    cshft = batch["shft_cseqs"]
    cq = torch.cat((q[:, :1], qshft), dim=1)
    cc = torch.cat((c[:, :1], cshft), dim=1)
    cr = torch.cat((r[:, :1], batch["shft_rseqs"]), dim=1)

    if model_name == "dkt":
        all_probabilities = model(c, r)
        return (all_probabilities * torch.nn.functional.one_hot(cshft, model.num_c)).sum(-1)
    if model_name == "dkvmn":
        return model(cc, cr)[:, 1:]
    if model_name == "sakt":
        return model(c, r, cshft)
    if model_name == "akt":
        probabilities, _ = model(cc, cr, cq)
        return probabilities[:, 1:]
    if model_name == "lpkt":
        it = torch.cat((batch["itseqs"][:, :1], batch["shft_itseqs"]), dim=1)
        return model(cq, cr, it)[:, 1:]
    return model.predict_one_step(batch, process=True)


def score(model, model_name: str, loader, device: torch.device) -> dict:
    network = model.model if model_name == "qikt" else model
    network.eval()
    targets, probabilities = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            predicted = forward_probabilities(model, model_name, batch)
            mask = batch["smasks"].bool()
            targets.extend(batch["shft_rseqs"][mask].detach().cpu().numpy().tolist())
            probabilities.extend(predicted[mask].detach().cpu().numpy().tolist())
    y = np.asarray(targets, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if not len(y) or len(np.unique(y)) != 2 or not np.isfinite(p).all():
        raise RuntimeError("Evaluation produced invalid targets or probabilities")
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "targets": int(len(y)),
        "auc": float(roc_auc_score(y, p)),
        "acc": float(accuracy_score(y, p >= 0.5)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }


def build_loader(sequences, indices, model_name: str, batch_size: int, shuffle: bool):
    dataset = SequenceDataset(sequences, indices, model_name)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_sequences,
    )


def inner_split(outer_train: list[int], sequences: list[dict], fold: int):
    train, valid = [], []
    for index in outer_train:
        (valid if student_bucket(sequences[index]["user"]) == fold else train).append(index)
    if not train or not valid:
        raise RuntimeError(f"Fold {fold} has an empty inner split")
    if {sequences[index]["user"] for index in train} & {
        sequences[index]["user"] for index in valid
    }:
        raise RuntimeError("Inner train and validation students overlap")
    return train, valid


def train_inner(
    model_name: str,
    model,
    train_loader,
    valid_loader,
    learning_rate: float,
    device: torch.device,
    checkpoint: Path,
) -> tuple[int, dict]:
    from pykt.models.train_model import model_forward

    optimizer = Adam(model.parameters(), lr=learning_rate)
    best_auc = -math.inf
    best_epoch = 0
    stale_epochs = 0
    best_validation = None
    network = model.model if model_name == "qikt" else model
    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model_forward(model, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = score(model, model_name, valid_loader, device)
        if validation["auc"] > best_auc + MIN_DELTA:
            best_auc = validation["auc"]
            best_epoch = epoch
            best_validation = validation
            stale_epochs = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale_epochs += 1
        print(
            f"epoch={epoch} loss={np.mean(losses):.6f} "
            f"valid_auc={validation['auc']:.6f} best_epoch={best_epoch}",
            flush=True,
        )
        if stale_epochs >= PATIENCE:
            break
    if best_epoch < 1:
        raise RuntimeError("No validation checkpoint was selected")
    return best_epoch, best_validation


def main() -> None:
    args = parse_args()
    bundle_sha = sha256_file(args.bundle)
    if bundle_sha != EXPECTED_BUNDLE_SHA256[args.dataset]:
        raise RuntimeError(
            f"Unexpected {args.dataset} bundle SHA-256 {bundle_sha}. "
            "Use the frozen archive from the project artifacts."
        )
    if not args.pykt_root.is_dir():
        raise FileNotFoundError(args.pykt_root)
    sys.path.insert(0, str(args.pykt_root.resolve()))
    from pykt.models.init_model import init_model  # noqa: F401

    data, metadata = load_payload(args.bundle, args.dataset)
    sequences = build_sequences(data, args.dataset)
    maximum_length = max(len(row["r"]) for row in sequences)
    item_count = int(data["q"].shape[0] - 1)
    concept_count = int(data["skill"].max())
    if maximum_length > 500:
        raise RuntimeError(f"Prepared blocks exceed SAKT's frozen length 500: {maximum_length}")
    if any(row["q"].min() < 0 or row["q"].max() >= item_count for row in sequences):
        raise RuntimeError("Item IDs are outside the PyKT zero-based vocabulary")
    if any(row["c"].min() < 0 or row["c"].max() >= concept_count for row in sequences):
        raise RuntimeError("Concept IDs are outside the PyKT zero-based vocabulary")

    repo = args.pykt_root.resolve()
    import subprocess

    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != "2caff10bad85eec38ccdab4d9bb164f558c5ed4d":
        raise RuntimeError(f"Expected PyKT commit 2caff10, found {commit}")
    if args.preflight_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        model, _, _ = make_model(args.model, data, args.dataset, args.out_dir)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        del model
        print(
            json.dumps(
                {
                    "preflight_passed": True,
                    "dataset": args.dataset,
                    "model": args.model,
                    "bundle_sha256": bundle_sha,
                    "pykt_commit": commit,
                    "sequences": len(sequences),
                    "targets": int(len(data["y"]) - len(sequences)),
                    "max_sequence_length": maximum_length,
                    "items": item_count,
                    "concepts": concept_count,
                    "parameters": parameter_count,
                    "metadata_targets": metadata.get("targets"),
                    "formal_training_started": False,
                },
                indent=2,
            )
        )
        return

    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Run this training on CUDA")
    device = torch.device("cuda")
    torch.set_num_threads(1)
    batch_sizes = {"dkt": 128, "akt": 16, "dkvmn": 64, "sakt": 16, "lpkt": 32, "qikt": 16}
    learning_rates = {"dkt": 1e-3, "akt": 1e-4, "dkvmn": 1e-3, "sakt": 1e-3, "lpkt": 3e-3, "qikt": 1e-3}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "summary.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {report_path}")

    fold_rows = []
    target_total = 0
    for fold in range(5):
        seed_everything(SEED)
        outer_train, outer_test = sequence_indices(len(sequences), fold)
        inner_train, inner_valid = inner_split(outer_train, sequences, fold)
        fold_dir = args.out_dir / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=False)
        model, model_spec, _ = make_model(args.model, data, args.dataset, args.out_dir)
        model = model.to(device)
        inner_loader = build_loader(sequences, inner_train, args.model, batch_sizes[args.model], True)
        valid_loader = build_loader(sequences, inner_valid, args.model, batch_sizes[args.model], False)
        best_epoch, validation = train_inner(
            args.model,
            model,
            inner_loader,
            valid_loader,
            learning_rates[args.model],
            device,
            fold_dir / "inner_best.pt",
        )
        del model, inner_loader, valid_loader
        torch.cuda.empty_cache()

        seed_everything(SEED)
        outer_model, _, _ = make_model(args.model, data, args.dataset, args.out_dir)
        outer_model = outer_model.to(device)
        optimizer = Adam(outer_model.parameters(), lr=learning_rates[args.model])
        outer_loader = build_loader(sequences, outer_train, args.model, batch_sizes[args.model], True)
        from pykt.models.train_model import model_forward

        outer_network = outer_model.model if args.model == "qikt" else outer_model
        for epoch in range(best_epoch):
            outer_network.train()
            for batch in outer_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model_forward(outer_model, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite refit loss in fold {fold}")
                loss.backward()
                optimizer.step()
            print(f"refit_epoch={epoch + 1}/{best_epoch}", flush=True)
        del optimizer, outer_loader, outer_network
        torch.cuda.empty_cache()

        refit_checkpoint = fold_dir / "outer_refit.pt"
        torch.save(outer_model.state_dict(), refit_checkpoint)
        del outer_model
        torch.cuda.empty_cache()
        test_model, _, _ = make_model(args.model, data, args.dataset, args.out_dir)
        test_state = torch.load(refit_checkpoint, map_location="cpu", weights_only=True)
        test_model.load_state_dict(test_state, strict=True)
        test_model = test_model.to(device)
        test_loader = build_loader(sequences, outer_test, args.model, batch_sizes[args.model], False)
        test_metrics = score(test_model, args.model, test_loader, device)
        del test_model, test_state, test_loader
        torch.cuda.empty_cache()

        expected_targets = sum(len(sequences[index]["r"]) - 1 for index in outer_test)
        if test_metrics["targets"] != expected_targets:
            raise RuntimeError(
                f"Fold {fold} scored {test_metrics['targets']} targets, expected {expected_targets}"
            )
        row = {
            "fold": fold,
            "outer_train_sequences": len(outer_train),
            "inner_train_sequences": len(inner_train),
            "inner_valid_sequences": len(inner_valid),
            "outer_test_sequences": len(outer_test),
            "best_epoch": best_epoch,
            "validation": validation,
            "test": test_metrics,
            "lpkt_time_feature": (
                "log2_binned_elapsed_minutes_from_Junyi_timestamps"
                if args.model == "lpkt" and args.dataset == "junyi"
                else "disabled_no_timestamps_in_frozen_ASSIST2009_payload"
                if args.model == "lpkt"
                else None
            ),
        }
        (fold_dir / "result.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        fold_rows.append(row)
        target_total += test_metrics["targets"]
        print(
            f"fold={fold} test_auc={test_metrics['auc']:.6f} "
            f"test_acc={test_metrics['acc']:.6f} test_logloss={test_metrics['logloss']:.6f}",
            flush=True,
        )

    expected_total = int(metadata["targets"])
    if target_total != expected_total:
        raise RuntimeError(f"Scored {target_total} test targets, expected {expected_total}")
    summary = {
        "schema_version": "pykt_cham_sequence_block_baseline_v1",
        "dataset": args.dataset,
        "model": args.model,
        "seed": SEED,
        "outer_split": "seed42_random_sequence_block_5fold",
        "inner_split": "sha256_peer-alpha-inner_seed42_user_bucket_by_outer_fold",
        "checkpoint_selection": "best_inner_validation_auc_min_delta_0.001_patience_10",
        "refit": "fresh_initialization_on_all_outer_training_blocks_for_selected_epoch_count",
        "test_evaluated_once_after_refit": True,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": learning_rates[args.model],
        "batch_size": batch_sizes[args.model],
        "optimizer": "Adam",
        "model_spec": model_spec,
        "pykt_commit": commit,
        "bundle_sha256": bundle_sha,
        "targets": target_total,
        "equal_fold_mean": {
            metric: float(np.mean([row["test"][metric] for row in fold_rows]))
            for metric in ("auc", "acc", "logloss")
        },
        "folds": fold_rows,
    }
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["equal_fold_mean"], indent=2), flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
