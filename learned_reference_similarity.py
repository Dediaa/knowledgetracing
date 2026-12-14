"""Fixed same-question reference experiment: label-blind planning and small heads.

The planner never accepts response labels. Reference labels enter only as values
in a head; query labels enter only the external objective and metrics.
"""
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('L', 'H', 'R', 'P', 'Q')
REFERENCE_ARMS = ARMS[:-1]
BLOCKS = (128, 32, 32, 32)
POOL_SIZE = 64
K = 10
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def protocol():
    return dict(schema='learned_reference_similarity_v1', arms=list(ARMS),
        seed=42, split_seed=42, fold=0, new_head_fits=5, A_retraining=0,
        role_fractions=[.4, .4, .2], query_cap_per_student=128,
        pool_size=64, neighbors=10, same_target_problem=True,
        state_blocks=list(BLOCKS), projection_dim=32, temperature=.2,
        layer_norm_eps=1e-5, unit_norm_eps=1e-8, alpha_initial=.1,
        reference_head_parameters=15522, query_head_parameters=15664,
        epochs=20, patience=5, batch_size=512, lr=.001,
        optimizer='AdamW', weight_decay=.0001, grad_clip_norm=1., dropout=0.,
        primary_metric='student_logloss', min_logloss_gain=.001,
        max_auc_drop=.002, valid_support_fraction=.5, valid_supported_students=100,
        selection='strict_first_student_logloss_minimum_including_epoch0',
        shared_initialization=True, independent_optimizers=True,
        shared_trained_attention=False, Q_reference_access='boolean_support_only',
        Q_unsupported='exact_original_A_logit', report_epoch0=True,
        automatic_expansion=False, automatic_baseline_replacement=False,
        test_evaluated=False, primary_baseline='A', interpretation_boundaries=[
            'Each arm retrains independently; differences include selection-induced weighting and optimization changes.',
            'L-Q is a conditional comparison, not a complete elimination of capacity or optimization explanations.',
            'Student weighting changes contribution weights; it is not inherently more sensitive than interaction weighting.',
            'The .001 LogLoss and .002 AUC thresholds are fixed engineering criteria, not significance or equivalence.',
            'No fresh independent test: frozen A saw the original train partition and this validation fold was repeatedly developed.',
            'Task-specific reference transfer does not identify psychological similarity or permanent student types.',
            'Hard top-k has selection and optimization limits; failure does not rule out all learned similarity.',
            'Reference pool is offline and has no cross-student calendar-time constraint.',
            'Exactly five small heads; no automatic seed/fold/distance/temperature/control expansion.',
        ])


def _hash(tag, value):
    data = json.dumps(['learned_reference_v1', SEED, tag, value],
                      separators=(',', ':'), ensure_ascii=False).encode()
    return hashlib.sha256(data).digest()


def _rng(tag, value):
    return np.random.default_rng(int.from_bytes(_hash(tag, value)[:8], 'big'))


def _identity(row):
    require(isinstance(row, (list, tuple, np.ndarray)) and len(row) == 4, 'Identity needs four fields')
    user, sequence, step, problem = row
    require(isinstance(user, str) and bool(user) and isinstance(sequence, str) and bool(sequence),
            'Identity user and sequence must be nonempty strings')
    require(not isinstance(step, (bool, np.bool_)) and isinstance(step, (int, np.integer)) and step >= 1,
            'Target step must be a positive integer')
    require(not isinstance(problem, (bool, np.bool_)) and isinstance(problem, (int, np.integer)) and problem >= 1,
            'Target problem must be a positive integer')
    return (user, sequence, int(step), int(problem))


def build_plan(identities, train_count, features, base_logits):
    """Return deterministic global-index arrays and JSON-safe provenance.

    Input rows are original train followed by original validation. Response
    labels are deliberately absent from this interface. Bank scalers are fit
    on the selected legal one-record-per-bank-student-and-problem references.
    """
    ids = [_identity(row) for row in identities]
    n = len(ids)
    require(len(set(ids)) == n, 'Duplicate target identities')
    require(isinstance(train_count, int) and not isinstance(train_count, bool)
            and 0 < train_count < n, 'Invalid original training record count')
    train_users = {row[0] for row in ids[:train_count]}
    valid_users = {row[0] for row in ids[train_count:]}
    require(not train_users & valid_users, 'Original train/validation students overlap')
    ordered = sorted(train_users, key=lambda u: (_hash('roles', u), u))
    part = math.floor(.4 * len(ordered))
    require(part > 0 and len(ordered)-2*part > 0, 'Too few students for fixed B/F/D roles')
    roles = dict(B=ordered[:part], F=ordered[part:2*part], D=ordered[2*part:])
    role_by_user = {u: role for role, users in roles.items() for u in users}
    views = {}
    require(set(features) == {'performance', 'behavior'}, 'Only the two PB feature views are accepted')
    for name, dim in (('performance', 6), ('behavior', 7)):
        views[name] = np.asarray(features[name], dtype=np.float64)
        require(views[name].shape == (n, dim), 'Invalid PB feature shape: '+name)
        require(not np.isinf(views[name]).any(), 'Infinite PB features: '+name)
    common = np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in views.values()])
    base = np.asarray(base_logits, dtype=np.float64)
    require(base.shape == (n,) and np.isfinite(base).all(), 'Invalid baseline logits')
    probs = np.exp(-np.logaddexp(0., -base))

    # Pick representatives using identities alone from the PB-legal B records.
    grouped = defaultdict(list)
    for i in range(train_count):
        if role_by_user[ids[i][0]] == 'B' and common[i]:
            grouped[(ids[i][0], ids[i][3])].append(i)
    bank = sorted((min(rows, key=lambda i: (_hash('bank_representative', ids[i]), ids[i]))
                   for rows in grouped.values()), key=lambda i: ids[i])
    scalers, standardized = {}, {}
    for name, values in views.items():
        if bank:
            fit = values[bank]
            mean, sd = fit.mean(axis=0), fit.std(axis=0)
            kept = np.flatnonzero(sd > 0)
            require(len(kept) > 0, 'No varying bank columns for PB view: '+name)
            standardized[name] = (values[:, kept]-mean[kept])/sd[kept]
            scalers[name] = dict(mean=mean.tolist(), std=sd.tolist(), kept_columns=kept.tolist(),
                                 fit_records=len(bank), fit_scope='B_representatives_only')
        else:
            standardized[name] = np.empty((n, 0))
            scalers[name] = dict(mean=[], std=[], kept_columns=[], fit_records=0,
                                 fit_scope='B_representatives_only')

    by_problem = defaultdict(list)
    for index in bank:
        by_problem[ids[index][3]].append(index)
    queries, query_roles = [], []
    by_user = defaultdict(list)
    for i in range(train_count):
        by_user[ids[i][0]].append(i)
    for role in ('F', 'D'):
        selected = []
        for user in roles[role]:
            ranked = sorted(by_user[user], key=lambda i: (_hash('query_cap', ids[i]), ids[i]))
            selected.extend(ranked[:128])
        selected.sort(key=lambda i: ids[i])
        queries.extend(selected)
        query_roles.extend([role]*len(selected))
    queries.extend(range(train_count, n))
    query_roles.extend(['V']*(n-train_count))
    m = len(queries)
    pools = np.full((m, POOL_SIZE), -1, dtype=np.int64)
    chosen = {arm: np.full((m, K), -1, dtype=np.int64) for arm in ('H', 'R', 'P')}
    support = np.zeros(m, dtype=bool)
    eligible = np.zeros(m, dtype=np.int32)
    reasons = Counter()
    for row, query in enumerate(queries):
        possible = by_problem.get(ids[query][3], [])
        eligible[row] = len(possible)
        if not common[query]:
            reasons['query_incomplete_PB'] += 1
            continue
        if len(possible) < K:
            reasons['fewer_than_ten_bank_students'] += 1
            continue
        if len(possible) > POOL_SIZE:
            positions = _rng('candidate_pool', ids[query]).choice(len(possible), POOL_SIZE, replace=False)
            candidate = [possible[int(j)] for j in positions]
        else:
            candidate = list(possible)
        candidate.sort(key=lambda i: ids[i])
        require(len({ids[j][0] for j in candidate}) == len(candidate), 'Repeated bank student')
        require(all(ids[j][0] != ids[query][0] and ids[j][3] == ids[query][3]
                    for j in candidate), 'Invalid same-question bank pool')
        count = len(candidate)
        pools[row, :count] = candidate
        scores = np.zeros(count, dtype=np.float64)
        for name, values in standardized.items():
            distances = np.linalg.norm(values[candidate]-values[query], axis=1)
            require(np.isfinite(distances).all(), 'Nonfinite legal PB distance')
            scores += (rankdata(distances, method='average')-1)/(count-1)/2
        # Pool positions follow canonical identity order; stable sorting fixes ties.
        chosen['H'][row] = np.argsort(scores, kind='stable')[:K]
        chosen['P'][row] = np.argsort(np.abs(probs[candidate]-probs[query]), kind='stable')[:K]
        chosen['R'][row] = np.sort(_rng('random_selection', ids[query]).choice(count, K, replace=False))
        support[row] = True
        reasons['supported'] += 1

    coverage = {}
    query_roles = np.asarray(query_roles, dtype='<U1')
    queries = np.asarray(queries, dtype=np.int64)
    for role in ('F', 'D', 'V'):
        rows = np.flatnonzero(query_roles == role)
        counts = defaultdict(lambda: [0, 0])
        for row in rows:
            counts[ids[int(queries[row])][0]][0] += 1
            counts[ids[int(queries[row])][0]][1] += int(support[row])
        per_student = [dict(student_id=user, targets=v[0], supported=v[1], fraction=v[1]/v[0])
                       for user, v in sorted(counts.items())]
        coverage[role] = dict(targets=len(rows), supported=int(support[rows].sum()),
            fraction=float(support[rows].mean()) if len(rows) else 0., students=len(counts),
            supported_students=sum(v[1] > 0 for v in counts.values()), per_student=per_student)
    passed = coverage['V']['fraction'] >= .5 and coverage['V']['supported_students'] >= 100
    metadata = dict(schema='learned_reference_plan_v1', role_users=roles, scalers=scalers,
        original_train_count=train_count, original_validation_count=n-train_count,
        bank_representative_count=len(bank), query_cap_per_student=128,
        coverage=coverage, coverage_passed=bool(passed), reasons=dict(reasons),
        pool_rule='same_target_problem; distinct_B_students; label_blind_hash_sampling',
        bank_choice='one_PB_legal_record_per_B_student_problem_by_hash',
        PB_complete_records=int(common.sum()), labels_used_for_planning=False,
        baseline_probabilities_used_only_for_P_selection=True,
        Q_support_only=True, same_support_all_five_arms=True)
    return dict(query_indices=queries, query_roles=query_roles, pool_indices=pools,
        support=support, selected_H=chosen['H'], selected_R=chosen['R'], selected_P=chosen['P'],
        bank_indices=np.asarray(bank, dtype=np.int64), eligible_students=eligible, metadata=metadata)


class ReferenceHead(nn.Module):
    """Five independently fitted arms with the same reference-arm construction."""
    def __init__(self, mode):
        super().__init__()
        require(mode in ARMS, 'Unknown fixed reference arm')
        self.mode = mode
        self.norms = nn.ModuleList(nn.LayerNorm(size, eps=1e-5, elementwise_affine=False) for size in BLOCKS)
        if mode != 'Q':
            self.wx = nn.Linear(224, 32)
            self.wq = nn.Linear(32, 32)
            self.a = nn.Parameter(torch.tensor(math.log(math.expm1(.1))))
        width = 69 if mode == 'Q' else 32
        self.g = nn.Sequential(nn.Linear(225, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.g[-1].weight)
        nn.init.zeros_(self.g[-1].bias)

    def _normalize_blocks(self, values):
        return torch.cat([norm(block) for norm, block in zip(self.norms, values.split(BLOCKS, dim=-1))], dim=-1)

    def forward(self, x, base, *, bank_x=None, residual=None, pool_mask=None,
                selected=None, supported=None, return_details=False):
        require(x.ndim == 2 and x.shape[1] == 224 and base.shape == (len(x),), 'Query shapes')
        require(torch.isfinite(x).all().item() and torch.isfinite(base).all().item(), 'Nonfinite query input')
        require(isinstance(supported, torch.Tensor) and supported.dtype == torch.bool
                and supported.shape == base.shape, 'Explicit shared boolean support required')
        logits = base.clone()
        details = dict(selected=torch.full((len(x), K), -1, device=x.device, dtype=torch.long),
                       attention=x.new_zeros((len(x), K)), scores=x.new_zeros((len(x), POOL_SIZE)),
                       query_correction=torch.zeros_like(base))
        rows = torch.nonzero(supported, as_tuple=False).flatten()
        if len(rows):
            nx = self._normalize_blocks(x[rows])
            delta = self.g(torch.cat((nx, base[rows, None]), dim=-1)).squeeze(-1)
            details['query_correction'][rows] = delta
            if self.mode == 'Q':
                # No expression in this branch inspects reference arguments.
                logits[rows] = base[rows]+delta
            else:
                require(isinstance(bank_x, torch.Tensor) and bank_x.shape == (len(x), POOL_SIZE, 224), 'Bank shape')
                require(isinstance(residual, torch.Tensor) and residual.shape == (len(x), POOL_SIZE), 'Residual shape')
                require(isinstance(pool_mask, torch.Tensor) and pool_mask.dtype == torch.bool
                        and pool_mask.shape == (len(x), POOL_SIZE), 'Pool mask shape')
                mask = pool_mask[rows]
                require((mask.sum(-1) >= K).all().item(), 'Supported query lacks ten references')
                bx = bank_x[rows]
                require(torch.isfinite(bx[mask]).all().item() and torch.isfinite(residual[rows][mask]).all().item(),
                        'Nonfinite legal bank values')
                # Padded/missing data cannot affect scores or gradients.
                bx = torch.where(mask[..., None], bx, torch.zeros_like(bx))
                nb = self._normalize_blocks(bx)
                gate = torch.sigmoid(self.wq(nx[:, -32:]))
                query = F.normalize(self.wx(nx)*gate, dim=-1, eps=1e-8)
                bank = F.normalize(self.wx(nb)*gate[:, None, :], dim=-1, eps=1e-8)
                scores = (query[:, None, :]*bank).sum(-1)/.2
                scores = scores.masked_fill(~mask, -torch.inf)
                if self.mode == 'L':
                    index = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :K]
                else:
                    require(isinstance(selected, torch.Tensor) and selected.dtype == torch.long
                            and selected.shape == (len(x), K), 'Fixed selection shape')
                    index = selected[rows]
                    require(((index >= 0) & (index < POOL_SIZE)).all().item(), 'Invalid selection positions')
                    require((torch.sort(index, dim=-1).values.diff(dim=-1) != 0).all().item(), 'Duplicate selection')
                require(mask.gather(1, index).all().item(), 'Selected padding reference')
                weights = scores.gather(1, index).softmax(dim=-1)
                value = residual[rows].gather(1, index)
                logits[rows] = base[rows]+delta+F.softplus(self.a)*(weights*value).sum(-1)
                details['selected'][rows] = index
                details['attention'][rows] = weights
                details['scores'][rows] = scores
        return (logits, details) if return_details else logits


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def make_heads(seed=SEED):
    require(seed == SEED, 'Only seed42 is allowed')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        template = ReferenceHead('L')
        result = {mode: copy.deepcopy(template) for mode in REFERENCE_ARMS}
        for mode, head in result.items():
            head.mode = mode
        torch.manual_seed(seed)
        result['Q'] = ReferenceHead('Q')
    require(all(parameter_count(result[mode]) == 15522 for mode in REFERENCE_ARMS), 'Reference parameter count')
    require(parameter_count(result['Q']) == 15664, 'Q parameter count')
    return result


def metrics(labels, logits, student_ids, support):
    """Stable exact binary cross-entropy; separate student and event weighting."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(labels, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    students = np.asarray(student_ids, dtype=str)
    supplied_support = np.asarray(support)
    require(supplied_support.dtype == np.bool_, 'Metric support must be boolean')
    good = supplied_support
    require(y.ndim == 1 and len(y) > 0 and z.shape == students.shape == good.shape == y.shape,
            'Metric population mismatch')
    require(np.isfinite(z).all() and np.isin(y, [0, 1]).all() and np.all(students != ''), 'Invalid metric values')
    losses = np.logaddexp(0., z)-y*z

    def summarize(mask):
        count = int(mask.sum())
        if count == 0:
            return dict(targets=0, students=0, student_logloss=None, logloss=None, auc=None, acc=None, per_student=[])
        per_student = []
        for student in sorted(set(students[mask])):
            rows = mask & (students == student)
            per_student.append(dict(student_id=student, targets=int(rows.sum()),
                logloss=float(losses[rows].mean()), supported=int((good & rows).sum()),
                support_fraction=float(good[rows].mean())))
        return dict(targets=count, students=len(per_student),
            student_logloss=float(np.mean([row['logloss'] for row in per_student])),
            logloss=float(losses[mask].mean()),
            auc=float(roc_auc_score(y[mask], z[mask])) if len(np.unique(y[mask])) == 2 else None,
            acc=float(np.mean((z[mask] >= 0) == y[mask])), per_student=per_student)
    result = summarize(np.ones(len(y), dtype=bool))
    result['supported'] = summarize(good)
    result['support_fraction'] = float(good.mean())
    return result


def screen(metrics_by_arm):
    require(set(metrics_by_arm) == set(ARMS) | {'A'}, 'Exactly A plus five final arms required')
    for name, values in metrics_by_arm.items():
        for key in ('student_logloss', 'auc'):
            require(isinstance(values.get(key), (int, float)) and not isinstance(values[key], bool)
                    and math.isfinite(values[key]), 'Undefined screening metric: '+name+'/'+key)
        require(0 <= values['auc'] <= 1 and values['student_logloss'] >= 0, 'Invalid screening range')
    reference = metrics_by_arm['L']
    rows = {}
    for name in ('A', 'Q', 'H', 'R', 'P'):
        other = metrics_by_arm[name]
        gain = other['student_logloss']-reference['student_logloss']
        auc_delta = reference['auc']-other['auc']
        rows[name] = dict(student_logloss_gain=gain, auc_delta=auc_delta,
                          logloss_pass=bool(other['student_logloss'] >= reference['student_logloss']+.001),
                          auc_pass=bool(reference['auc'] >= other['auc']-.002))
    passed = all(row['logloss_pass'] and row['auc_pass'] for row in rows.values())
    return dict(development_signal=bool(passed), comparisons=rows,
                status='development_signal' if passed else 'stop_current_definition',
                threshold_type='fixed_engineering_only', min_logloss_gain=.001, max_auc_drop=.002,
                automatic_expansion=False, fixed_budget_complete=True,
                primary_baseline='A', statistical_significance_claimed=False)


assess_screen = screen
