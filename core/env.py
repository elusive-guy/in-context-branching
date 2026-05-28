from core.utils import init_params
import time
import pyscipopt as scip
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
import copy
from core.reward_processing import (
    DEFAULT_INFINITY_REWARD_THRESHOLD,
    DEFAULT_INVALID_REWARD_VALUE,
    DEFAULT_REWARD_TOKEN_CLIP,
    REWARD_TRANSFORM_RAW,
    SUPPORTED_REWARD_TRANSFORMS,
    sanitize_reward,
)

AUX_EVAL_FORMAT = "compact_array_v1"
AUX_EVAL_COLUMNS = (
    "varRELpos",
    "varLPpos",
    "reward",
    "reward_valid",
    "parentlowerbound",
    "down",
    "up",
    "downvalid",
    "upvalid",
    "downinf",
    "upinf",
    "lperror",
)
AUX_EVAL_REWARD_VALID_COL = AUX_EVAL_COLUMNS.index("reward_valid")
AUX_EVAL_DTYPE = np.float32
AUX_EVAL_CLIP_ABS = 1.0e20


def compact_aux_evaluation_schema(aux_random_samples):
    return {
        "format": AUX_EVAL_FORMAT,
        "rows": (
            ["pscost", "relpscost"] +
            [f"random_{idx}" for idx in range(int(aux_random_samples))]
        ),
        "columns": list(AUX_EVAL_COLUMNS),
        "dtype": "float32",
        "clip_abs": AUX_EVAL_CLIP_ABS,
        "missing_position": -1,
        "missing_value": "NaN",
        "random_seed_field": "aux_evaluations.random_seeds",
    }


def _none_to_nan(value):
    return np.nan if value is None else float(value)


def _none_to_minus_one(value):
    return -1.0 if value is None else float(value)


def _node_lower_bound(node):
    value = node.getLowerbound()
    if value is None:
        raise RuntimeError("SCIP node getLowerbound() returned None")
    return float(value)


def _current_node_lower_bound(model):
    current_node = model.getCurrentNode()
    if current_node is None:
        raise RuntimeError("Unable to read current SCIP node for reward computation")
    return _node_lower_bound(current_node)


def _branch_children(model):
    children = list(model.getChildren())
    if len(children) == 0:
        children = list(model.getOpenNodes()[1])
    if len(children) < 2:
        raise RuntimeError(f"Expected at least 2 child nodes after branching, got {len(children)}")
    return children[:2]


def _branch_reward(model, parent_lower_bound):
    child_bounds = [_node_lower_bound(child) for child in _branch_children(model)]
    return float(min(child_bounds) - parent_lower_bound)


def _base_rule_name(rule):
    return {
        "pscostreward": "pscost",
        "randomreward": "random",
        "relpscostreward": "relpscost",
    }.get(rule, rule)


def _reward_rule_name(rule):
    return {
        "pscost": "pscostreward",
        "random": "randomreward",
        "relpscost": "relpscostreward",
    }.get(rule, rule)


def _branch_info_reward_payload(branch_info):
    if branch_info is None:
        return None

    reward_valid = bool(branch_info.get("valid", False)) and not bool(branch_info.get("lperror", False))
    payload = {
        "reward": float(branch_info["reward"]) if reward_valid else None,
        "reward_valid": reward_valid,
        "reward_source": "branch_info",
        "reward_lperror": bool(branch_info.get("lperror", False)),
    }
    for info_key, record_key in (
        ("parentlowerbound", "reward_parentlowerbound"),
        ("down", "reward_down"),
        ("up", "reward_up"),
        ("downvalid", "reward_downvalid"),
        ("upvalid", "reward_upvalid"),
        ("downinf", "reward_downinf"),
        ("upinf", "reward_upinf"),
    ):
        if info_key in branch_info:
            payload[record_key] = branch_info[info_key]
    return payload


def _measured_branch_reward_payload(model, parent_lower_bound, branch_info=None):
    branch_info_payload = _branch_info_reward_payload(branch_info)
    if branch_info_payload is not None:
        return branch_info_payload

    return {
        "reward": _branch_reward(model, parent_lower_bound),
        "reward_valid": True,
        "reward_source": "child_bounds",
        "reward_lperror": False,
        "reward_parentlowerbound": parent_lower_bound,
    }


def _execute_branch_rule(model, rule, allowaddcons, random_seed=None):
    if rule == "pscostreward":
        return scip.SCIP_RESULT.BRANCHED, model.branchPscostWithPersistentReward()
    if rule == "randomreward":
        return scip.SCIP_RESULT.BRANCHED, model.branchRandomWithPersistentReward(seed=random_seed)
    if rule == "relpscostreward":
        branch_info = model.branchRelpscostWithReward()
        return branch_info["result"], branch_info

    return model.executeBranchRule(rule, allowaddcons), None


def _safe_rel_index(cands_pos, lp_pos):
    if lp_pos is None:
        return None
    try:
        return cands_pos.index(lp_pos)
    except ValueError:
        return None


def _aux_eval_payload(info, cands_pos, kind, sample_idx=None, seed=None):
    lp_pos = info.get("lp_pos")
    rel_pos = info.get("rel_pos")
    if lp_pos is None and info.get("var") is not None:
        var = info["var"]
        if var.isInLP():
            lp_pos = var.getCol().getLPPos()
    if rel_pos is None:
        rel_pos = _safe_rel_index(cands_pos, lp_pos)

    reward_valid = bool(info.get("valid", False)) and not bool(info.get("lperror", False))
    payload = {
        "kind": kind,
        "source_rule": info.get("source_rule", kind),
        "varLPpos": None if lp_pos is None else int(lp_pos),
        "varRELpos": None if rel_pos is None else int(rel_pos),
        "lp_pos": None if lp_pos is None else int(lp_pos),
        "rel_pos": None if rel_pos is None else int(rel_pos),
        "reward": float(info["reward"]) if reward_valid else None,
        "reward_valid": reward_valid,
        "reward_source": "aux_eval",
        "reward_lperror": bool(info.get("lperror", False)),
        "parentlowerbound": float(info["parentlowerbound"]) if "parentlowerbound" in info else None,
        "down": float(info["down"]) if "down" in info else None,
        "up": float(info["up"]) if "up" in info else None,
        "downvalid": bool(info.get("downvalid", False)),
        "upvalid": bool(info.get("upvalid", False)),
        "downinf": bool(info.get("downinf", False)),
        "upinf": bool(info.get("upinf", False)),
        "lperror": bool(info.get("lperror", False)),
    }
    if sample_idx is not None:
        payload["sample_idx"] = int(sample_idx)
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def _failed_aux_eval_payload(kind, error, sample_idx=None, seed=None):
    payload = {
        "kind": kind,
        "source_rule": kind,
        "varLPpos": None,
        "varRELpos": None,
        "lp_pos": None,
        "rel_pos": None,
        "reward": None,
        "reward_valid": False,
        "reward_source": "aux_eval",
        "reward_lperror": False,
        "error": f"{type(error).__name__}: {error}",
    }
    if sample_idx is not None:
        payload["sample_idx"] = int(sample_idx)
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def _compact_aux_eval_row(entry):
    return [
        _none_to_minus_one(entry.get("varRELpos")),
        _none_to_minus_one(entry.get("varLPpos")),
        _none_to_nan(entry.get("reward")),
        1.0 if entry.get("reward_valid", False) else 0.0,
        _none_to_nan(entry.get("parentlowerbound")),
        _none_to_nan(entry.get("down")),
        _none_to_nan(entry.get("up")),
        1.0 if entry.get("downvalid", False) else 0.0,
        1.0 if entry.get("upvalid", False) else 0.0,
        1.0 if entry.get("downinf", False) else 0.0,
        1.0 if entry.get("upinf", False) else 0.0,
        1.0 if entry.get("lperror", False) else 0.0,
    ]


def _compact_aux_evaluations(aux_evaluations):
    entries = [aux_evaluations["pscost"], aux_evaluations["relpscost"]]
    entries.extend(aux_evaluations["random"])
    data = np.asarray(
        [_compact_aux_eval_row(entry) for entry in entries],
        dtype=np.float64,
    )
    data = np.clip(data, -AUX_EVAL_CLIP_ABS, AUX_EVAL_CLIP_ABS).astype(AUX_EVAL_DTYPE)
    compact = {
        "format": AUX_EVAL_FORMAT,
        "data": data,
        "random_seeds": np.asarray(
            [entry.get("seed", -1) for entry in aux_evaluations["random"]],
            dtype=np.int64,
        ),
    }

    errors = []
    for idx, entry in enumerate(entries):
        if "error" in entry:
            errors.append({
                "row": idx,
                "kind": entry.get("kind"),
                "sample_idx": entry.get("sample_idx"),
                "seed": entry.get("seed"),
                "error": entry["error"],
            })
    if errors:
        compact["errors"] = errors

    return compact


def _aux_entries(aux_evaluations):
    if aux_evaluations is None:
        return []
    if (
        isinstance(aux_evaluations, dict)
        and aux_evaluations.get("format") == AUX_EVAL_FORMAT
    ):
        data = aux_evaluations["data"]
        return [
            {"reward_valid": bool(row[AUX_EVAL_REWARD_VALID_COL] > 0.5)}
            for row in data
        ]

    entries = [aux_evaluations["pscost"], aux_evaluations["relpscost"]]
    entries.extend(aux_evaluations["random"])
    return entries


def _branched_variable(model):
    try:
        _, chosen_variable, *_ = model.getChildren()[0].getBranchInfos()
    except Exception:
        children = model.getOpenNodes()[1][0]
        domchg = children.getDomchg()
        boundchgs = domchg.getBoundchgs()
        nboundchgs = len(boundchgs)
        assert nboundchgs == 1
        chosen_variable = boundchgs[0].getVar()

    assert chosen_variable is not None
    assert chosen_variable.isInLP()
    return chosen_variable


def _check_branch_info_action(branch_info, lp_pos, rel_pos):
    if branch_info is None:
        return

    info_lp_pos = branch_info.get("lp_pos")
    if info_lp_pos is not None and int(info_lp_pos) != int(lp_pos):
        raise RuntimeError(
            f"Branch reward lp_pos mismatch: reward lp_pos={info_lp_pos}, branched lp_pos={lp_pos}"
        )

    info_rel_pos = branch_info.get("rel_pos")
    if info_rel_pos is not None and int(info_rel_pos) != int(rel_pos):
        raise RuntimeError(
            f"Branch reward rel_pos mismatch: reward rel_pos={info_rel_pos}, branched rel_pos={rel_pos}"
        )


def _collect_branch_record(
    model,
    cands_pos,
    cands_state_mat,
    node_state,
    mip_state,
    parent_lower_bound,
    phase=None,
    source_rule=None,
    branch_info=None,
    aux_evaluations=None,
    policy=None,
    step_id=None,
    phase_step_id=None,
    branch_count=None,
):
    chosen_variable = _branched_variable(model)
    lp_pos = chosen_variable.getCol().getLPPos()
    rel_pos = cands_pos.index(lp_pos)
    _check_branch_info_action(branch_info, lp_pos, rel_pos)
    reward_payload = _measured_branch_reward_payload(
        model,
        parent_lower_bound,
        branch_info=branch_info,
    )
    record = {
        'cands_state_mat': cands_state_mat,
        'mip_state': mip_state,
        'node_state': node_state,
        'tree_features': np.hstack([node_state, mip_state]),
        'varLPpos': lp_pos,
        'varRELpos': rel_pos,
    }
    record.update(reward_payload)
    if phase is not None:
        record['phase'] = phase
    if source_rule is not None:
        record['source_rule'] = _base_rule_name(source_rule)
    if policy is not None:
        record['policy'] = policy
    if step_id is not None:
        record['step_id'] = int(step_id)
    if phase_step_id is not None:
        record['phase_step_id'] = int(phase_step_id)
    if branch_count is not None:
        record['branch_count'] = int(branch_count)
    if aux_evaluations is not None:
        record['aux_evaluations'] = aux_evaluations
    return record


def _current_node_depth(model, fallback_depth):
    current_node = model.getCurrentNode()
    if current_node is None:
        return fallback_depth

    value = current_node.getDepth()
    if value is None:
        return fallback_depth

    return int(value)


def _override_reward(raw_reward, mode, depth, max_value, min_value, depth_scale):
    if mode == "none":
        return raw_reward
    if mode == "zero":
        return 0.0
    if mode == "max":
        return max_value

    progress = min(max(depth, 0), depth_scale) / depth_scale
    if mode == "increasing":
        return min_value + (max_value - min_value) * progress
    if mode == "decreasing":
        return max_value - (max_value - min_value) * progress

    raise ValueError(f"Unsupported reward override mode: {mode}")


class Tree:
    """
    Container for a B&B search Tree
    """
    def __init__(self):
        self.node_feature = []
        self.mip_feature = []
        self.var_feature = [] # Branching Decision
        self.edge_index = []
        self.cand_features = []
        self.num_node = 0
        self.scipIdMapping = {}
        self.scip_id_list = []

    def update(self, curr_scip_id, parent_scip_id, curr_node_feature, curr_mip_feature, curr_var_feature, curr_cand_features, branch_status=None):
        # pdb.set_trace()
        if curr_scip_id in self.scip_id_list:
            if branch_status == scip.SCIP_RESULT.BRANCHED:
                # replace
                # pdb.set_trace()
                id = self.scipIdMapping[str(curr_scip_id)]
                self.node_feature[id] = curr_node_feature
                self.mip_feature[id] = curr_mip_feature
                self.var_feature[id] = curr_var_feature
                self.cand_features[id] = curr_cand_features

        else:
            id = self.num_node
            self.num_node = self.num_node + 1
            self.node_feature.append(curr_node_feature)
            self.mip_feature.append(curr_mip_feature)
            self.var_feature.append(curr_var_feature)
            self.cand_features.append(curr_cand_features)

            self.scipIdMapping[str(curr_scip_id)] = id
            self.scip_id_list.append(curr_scip_id)

            if parent_scip_id is not None:
                parent_id = self.scipIdMapping[str(parent_scip_id)]
                self.edge_index.append([id, parent_id])
                self.edge_index.append([parent_id, id])

    def getTreeNodeFeature(self, scip_idx):
        index = self.scipIdMapping[str(scip_idx)]
        return self.node_feature[index], self.mip_feature[index], self.var_feature[index]

class Brancher(scip.Branchrule):
    """
    Base class for scip.Branchrule subclasses.
    Callback method branchexeclp is customized in each subclass.
    """
    def initialize(self):
        pass

    def branchinit(self):
        pass

class MambaEvalBrancher(Brancher):
    """
    Brancher using trained llm policy and SeqEvalEnv.
    Evaluation mode is deterministic.
    """
    def __init__(
        self, model, device, policy,
        llm, state_dims, verbose, max_seq_len, is_init, relpscost_times, use_reward=True,
        reward_override="none", reward_override_max_value=1.0,
        reward_override_min_value=0.0, reward_override_depth_scale=49,
        inference_reward_eval_mode="active",
        reward_token_clip=DEFAULT_REWARD_TOKEN_CLIP,
        invalid_reward_value=DEFAULT_INVALID_REWARD_VALUE,
        clipped_reward_value=None,
        infinity_reward_threshold=DEFAULT_INFINITY_REWARD_THRESHOLD,
        reward_transform=REWARD_TRANSFORM_RAW):
        super(MambaEvalBrancher, self).__init__()

        self.model = model
        self.device = device
        self.policy = policy.to(device)
        self.llm = llm
        self.var_dim = state_dims['var_dim']
        self.node_dim = state_dims['node_dim']
        self.mip_dim = state_dims['mip_dim']
        self.verbose = verbose

        self.branch_count = 0
        self.branchexec_count = 0
        self.episode_rewards = []
        self.raw_episode_rewards = []
        self.episode_reward_valid = []

        self.seq_len = max_seq_len
        self.input_seq = deque(maxlen=self.seq_len)
        self.is_init = is_init
        self.relpscost_times = relpscost_times
        self.use_reward = use_reward
        self.reward_override = reward_override
        self.reward_override_max_value = reward_override_max_value
        self.reward_override_min_value = reward_override_min_value
        self.reward_override_depth_scale = max(1, reward_override_depth_scale)
        self.inference_reward_eval_mode = inference_reward_eval_mode
        self.reward_token_clip = reward_token_clip
        self.invalid_reward_value = invalid_reward_value
        self.clipped_reward_value = reward_token_clip if clipped_reward_value is None else clipped_reward_value
        self.infinity_reward_threshold = infinity_reward_threshold
        self.reward_transform = reward_transform

        if self.inference_reward_eval_mode not in ("persistent", "active", "isolated"):
            raise ValueError(f"Unsupported inference_reward_eval_mode: {self.inference_reward_eval_mode}")
        if self.reward_transform not in SUPPORTED_REWARD_TRANSFORMS:
            raise ValueError(f"Unsupported reward_transform: {self.reward_transform}")

    def get_reward(self, parent_lower_bound, depth, branch_info=None):
        reward_payload = _measured_branch_reward_payload(
            self.model,
            parent_lower_bound,
            branch_info=branch_info,
        )
        raw_reward = reward_payload["reward"]
        if self.reward_override == "none":
            processed = sanitize_reward(
                raw_reward,
                reward_valid=reward_payload["reward_valid"],
                reward_token_clip=self.reward_token_clip,
                invalid_reward_value=self.invalid_reward_value,
                clipped_reward_value=self.clipped_reward_value,
                infinity_reward_threshold=self.infinity_reward_threshold,
                reward_transform=self.reward_transform,
                parent_lower_bound=parent_lower_bound,
            )
            reward = processed["value"]
        else:
            reward = _override_reward(
                0.0 if raw_reward is None else raw_reward,
                self.reward_override,
                depth,
                self.reward_override_max_value,
                self.reward_override_min_value,
                self.reward_override_depth_scale,
            )
        return raw_reward, reward, reward_payload

    def branch_var_with_configured_reward(self, var):
        if self.inference_reward_eval_mode == "persistent":
            return self.model.branchVarWithPersistentReward(var)
        if self.inference_reward_eval_mode == "active":
            return self.model.branchVarWithReward(var)
        if self.inference_reward_eval_mode == "isolated":
            return self.model.branchVarWithIsolatedReward(var)
        raise ValueError(f"Unsupported inference_reward_eval_mode: {self.inference_reward_eval_mode}")

    def choose(self, probs):
        if len(probs.size()) == 0:
            probs = probs.unsqueeze(0)
        confidence_score, branch_decision = probs.max(0)
        return confidence_score, branch_decision

    def branchexeclp(self, allowaddcons):

        self.branchexec_count += 1

        # get state representations
        cands, cands_pos, cands_state_mat = self.model.getCandsState(self.var_dim, self.branchexec_count)
        node_state = self.model.getNodeState(self.node_dim)
        mip_state = self.model.getMIPState(self.mip_dim)

        # torchify states
        cands_state_mat = torch.from_numpy(cands_state_mat.astype('float32')).to(self.device)
        node_state = torch.from_numpy(node_state.astype('float32')).to(self.device)
        mip_state = torch.from_numpy(mip_state.astype('float32')).to(self.device)

        # select action from the policy probs
        # probs = self.policy(cands_state_mat, node_state, mip_state)
        state = torch.cat((node_state, mip_state), dim=0).unsqueeze(0)
        cands_state_mat = cands_state_mat.unsqueeze(0)
        # probs = self.policy(cands_state_mat, state, False)

        # new_cans_state_mat.shape = (1, candidate_num, 8)
        new_cands_state_mat, _  = self.policy(
            cands_state_mat, state
        )


        current_candidate_num = new_cands_state_mat.shape[1]
        self.input_seq.append(new_cands_state_mat)

        # 把所有元素算一个max_candidate_num维度的向量
        input_seq_list = list(self.input_seq)

        # if self.is_init and len(input_seq_list) < self.seq_len:
        if self.is_init and self.branch_count < self.relpscost_times:
            if self.use_reward:
                parent_lower_bound = _current_node_lower_bound(self.model)
                current_depth = _current_node_depth(self.model, self.branch_count)
                branch_info = self.model.branchRelpscostWithReward()
                result = branch_info["result"]
            else:
                branch_info = None
                result = self.model.executeBranchRule('relpscost', allowaddcons)

            if result == scip.SCIP_RESULT.BRANCHED:
                chosen_variable = _branched_variable(self.model)

                # chosen_variable is a SCIP Variable object
                assert chosen_variable is not None
                assert chosen_variable.isInLP()

                action = cands_pos.index(chosen_variable.getCol().getLPPos())
                action = torch.tensor(
                    action, dtype = torch.long,
                    device=new_cands_state_mat.device
                )

                # Add action to the sequence
                self.input_seq.append(new_cands_state_mat[:,action,:].unsqueeze(0))
                if self.use_reward:
                    raw_reward, reward, reward_payload = self.get_reward(
                        parent_lower_bound,
                        current_depth,
                        branch_info,
                    )
                    self.raw_episode_rewards.append(raw_reward)
                    self.episode_rewards.append(reward)
                    self.episode_reward_valid.append(reward_payload["reward_valid"])

                    reward_tensor = torch.tensor([[reward]], dtype=torch.float32, device=new_cands_state_mat.device)
                    self.input_seq.append(self.llm.embed_reward(reward_tensor))

                self.branch_count += 1

                if self.verbose:
                    print('\tBranch count: {}. Selected var: {}.'.format(
                        self.branch_count, cands_pos[action.item()]))

            # 如果状态不是branched，没有子节点产生
            else:
                self.input_seq.pop()  # 弹出最后一个元素
        else:
            # max_candidate_num = max([
            #     cands.shape[1] for cands in input_seq_list
            # ])
            candidates_num = [cands.shape[1] for cands in input_seq_list]

            # 长度为7，则4个位置存放states，3个位置存放action
            position_ids = torch.zeros(
                1, sum(candidates_num),
                dtype=torch.long, device=new_cands_state_mat.device
            )

            # State, action, and optional reward tokens share one position id
            position_cnt = 0
            position_group_size = 3 if self.use_reward else 2
            for i in range(len(input_seq_list)):
                start_pos = sum(candidates_num[:i])
                states_pos = slice(start_pos, start_pos + candidates_num[i])
                position_ids[:, states_pos] = position_cnt
                if i % position_group_size == position_group_size - 1:
                    position_cnt += 1


            input_embeds = torch.cat(input_seq_list, dim=1)

            with torch.no_grad():
                outputs_embeds = self.llm(
                    input_embeds,
                    position_ids=position_ids,
                )


            outputs_embeds = outputs_embeds[:, -current_candidate_num:, :]
            outputs_logits = outputs_embeds.mean(dim=-1).squeeze(0)  # shape: (max_candidates,)
            action = outputs_logits.argmax()

            # define the SCIP branch var
            var = cands[action.item()]
            # branch on the selected variable (SCIP Variable object)
            if self.use_reward:
                parent_lower_bound = _current_node_lower_bound(self.model)
                current_depth = _current_node_depth(self.model, self.branch_count)
                branch_info = self.branch_var_with_configured_reward(var)
            else:
                self.model.branchVar(var)
                branch_info = None
            self.branch_count += 1

            if self.verbose:
                print('\tBranch count: {}. Selected var: {}.'.format(
                    self.branch_count, cands_pos[action.item()]))

            result = scip.SCIP_RESULT.BRANCHED
            if result == scip.SCIP_RESULT.BRANCHED:
                # Add action to the sequence
                self.input_seq.append(new_cands_state_mat[:,action,:].unsqueeze(0))
                if self.use_reward:
                    raw_reward, reward, reward_payload = self.get_reward(
                        parent_lower_bound,
                        current_depth,
                        branch_info,
                    )
                    self.raw_episode_rewards.append(raw_reward)
                    self.episode_rewards.append(reward)
                    self.episode_reward_valid.append(reward_payload["reward_valid"])

                    reward_tensor = torch.tensor([[reward]], dtype=torch.float32, device=new_cands_state_mat.device)
                    self.input_seq.append(self.llm.embed_reward(reward_tensor))

                try:
                    _, chosen_variable, *_ = self.model.getChildren()[0].getBranchInfos()
                except:
                    # getOpenNodes, return leaves, children, siblings
                    children = self.model.getOpenNodes()[1][0]

                    # 仿照getBranchInfos函数
                    domchg = children.getDomchg()
                    boundchgs = domchg.getBoundchgs()
                    nboundchgs = len(boundchgs)
                    assert nboundchgs == 1

                    chosen_variable = boundchgs[0].getVar()
                    # _, chosen_variable, *_ = .getBranchInfos()

                assert chosen_variable is not None
                assert chosen_variable.isInLP()



        # probs = probs.squeeze()
        # confidence_score, action = self.choose(probs)  # the chosen variable


        return {'result': result}

    def finalize(self):
        pass

    def finalize_zero_branch(self):
        pass


class SeqEvalBrancher(Brancher):
    """
    Brancher using trained llm policy and SeqEvalEnv.
    Evaluation mode is deterministic.
    """
    def __init__(self, model, device, policy, llm, state_dims, verbose):
        super(SeqEvalBrancher, self).__init__()

        self.model = model
        self.device = device
        self.policy = policy.to(device)
        self.llm = llm
        self.var_dim = state_dims['var_dim']
        self.node_dim = state_dims['node_dim']
        self.mip_dim = state_dims['mip_dim']
        self.verbose = verbose

        self.branch_count = 0
        self.branchexec_count = 0
        self.episode_rewards = []

        self.input_seq = None
        self.seq_len = 11

    def choose(self, probs):
        if len(probs.size()) == 0:
            probs = probs.unsqueeze(0)
        confidence_score, branch_decision = probs.max(0)
        return confidence_score, branch_decision

    def branchexeclp(self, allowaddcons):

        self.branchexec_count += 1

        # get state representations
        cands, cands_pos, cands_state_mat = self.model.getCandsState(self.var_dim, self.branchexec_count)
        node_state = self.model.getNodeState(self.node_dim)
        mip_state = self.model.getMIPState(self.mip_dim)

        # torchify states
        cands_state_mat = torch.from_numpy(cands_state_mat.astype('float32')).to(self.device)
        node_state = torch.from_numpy(node_state.astype('float32')).to(self.device)
        mip_state = torch.from_numpy(mip_state.astype('float32')).to(self.device)

        # select action from the policy probs
        # probs = self.policy(cands_state_mat, node_state, mip_state)
        state = torch.cat((node_state, mip_state), dim=0).unsqueeze(0)
        cands_state_mat = cands_state_mat.unsqueeze(0)
        # probs = self.policy(cands_state_mat, state, False)

        # new_cans_state_mat.shape = (1, candidate_num, 8)
        new_cands_state_mat, _  = self.policy(
            cands_state_mat, state
        )

        # proj_tree_features.shape = (1,8)
        proj_tree_features = new_cands_state_mat.max(dim=-2)[0]

        if self.input_seq is None:
            self.input_seq = proj_tree_features.unsqueeze(0)     # (1, 1, 896)
        else:
            self.input_seq = torch.cat(
                [
                    self.input_seq[:,-(self.seq_len - 1):,:],
                    proj_tree_features.unsqueeze(0),        # (1, seq_len, 896)
                ], dim=1
            )

        position_ids = torch.arange(
            self.input_seq.shape[1],
            dtype=torch.long,
            device=self.input_seq.device
        ).unsqueeze(0)  # (1, seq_len)
        position_ids = (position_ids // 2).long()

        output = self.llm(
            inputs_embeds=self.input_seq[:,-self.seq_len:,:],
            output_hidden_states=True,
            position_ids=position_ids,
        )

        outputs_embeds = output.hidden_states[-1]

        # pre_action_embedding.shape = [8]
        pre_action_embedding = outputs_embeds[0, -1, :]

        # new_cands_state_mat.shape = (1, candidate_num, 8)
        similarity = F.cosine_similarity(
            pre_action_embedding, new_cands_state_mat,
            dim = -1
        )

        _, action = torch.max(similarity, dim=1)

        # 序列更新：加入action
        self.input_seq = torch.cat(
            [
                self.input_seq[:,-(self.seq_len - 1):,:],
                new_cands_state_mat[0, action,:].unsqueeze(0),
            ], dim=1
        )

        # probs = probs.squeeze()
        # confidence_score, action = self.choose(probs)  # the chosen variable

        # define the SCIP branch var
        var = cands[action.item()]
        # branch on the selected variable (SCIP Variable object)
        self.model.branchVar(var)
        self.branch_count += 1

        if self.verbose:
            print('\tBranch count: {}. Selected var: {}.'.format(
                   self.branch_count, cands_pos[action.item()]))

        result = scip.SCIP_RESULT.BRANCHED
        if result == scip.SCIP_RESULT.BRANCHED:
            try:
                _, chosen_variable, *_ = self.model.getChildren()[0].getBranchInfos()
            except:
                # getOpenNodes, return leaves, children, siblings
                children = self.model.getOpenNodes()[1][0]

                # 仿照getBranchInfos函数
                domchg = children.getDomchg()
                boundchgs = domchg.getBoundchgs()
                nboundchgs = len(boundchgs)
                assert nboundchgs == 1

                chosen_variable = boundchgs[0].getVar()
                # _, chosen_variable, *_ = .getBranchInfos()

            assert chosen_variable is not None
            assert chosen_variable.isInLP()

        return {'result': result}

    def finalize(self):
        pass

    def finalize_zero_branch(self):
        pass

class ILEvalBrancher(Brancher):
    """
    Brancher using trained Imitation Learning policy and ILEvalEnv.
    Evaluation mode is deterministic.
    """

    def __init__(self, model, device, policy, state_dims, verbose, is_init=False, relpscost_times=0):
        super(ILEvalBrancher, self).__init__()

        self.model = model
        self.device = device
        self.policy = policy.to(device)
        self.var_dim = state_dims['var_dim']
        self.node_dim = state_dims['node_dim']
        self.mip_dim = state_dims['mip_dim']
        self.verbose = verbose

        self.branch_count = 0
        self.branchexec_count = 0
        self.episode_rewards = []

        self.is_init = is_init
        self.relpscost_times = relpscost_times

    def choose(self, probs):
        if len(probs.size()) == 0:
            probs = probs.unsqueeze(0)
        confidence_score, branch_decision = probs.max(0)
        return confidence_score, branch_decision

    def branchexeclp(self, allowaddcons):

        self.branchexec_count += 1

        if self.is_init and self.branch_count < self.relpscost_times:
            result = self.model.executeBranchRule('relpscost', allowaddcons)
            if result == scip.SCIP_RESULT.BRANCHED:
                self.branch_count += 1

                try:
                    _, chosen_variable, *_ = self.model.getChildren()[0].getBranchInfos()
                except:
                    # getOpenNodes, return leaves, children, siblings
                    children = self.model.getOpenNodes()[1][0]

                    # 仿照getBranchInfos函数
                    domchg = children.getDomchg()
                    boundchgs = domchg.getBoundchgs()
                    nboundchgs = len(boundchgs)
                    assert nboundchgs == 1

                    chosen_variable = boundchgs[0].getVar()

                # chosen_variable is a SCIP Variable object
                assert chosen_variable is not None
                assert chosen_variable.isInLP()

            return {'result': result}

        # get state representations
        cands, cands_pos, cands_state_mat = self.model.getCandsState(self.var_dim, self.branchexec_count)
        node_state = self.model.getNodeState(self.node_dim)
        mip_state = self.model.getMIPState(self.mip_dim)

        # torchify states
        cands_state_mat = torch.from_numpy(cands_state_mat.astype('float32')).to(self.device)
        node_state = torch.from_numpy(node_state.astype('float32')).to(self.device)
        mip_state = torch.from_numpy(mip_state.astype('float32')).to(self.device)

        # select action from the policy probs
        # probs = self.policy(cands_state_mat, node_state, mip_state)
        state = torch.cat((node_state, mip_state), dim=0).unsqueeze(0)
        cands_state_mat = cands_state_mat.unsqueeze(0)
        probs = self.policy(cands_state_mat, state, False)


        probs = probs.squeeze()
        confidence_score, action = self.choose(probs)  # the chosen variable

        # define the SCIP branch var
        var = cands[action.item()]
        # branch on the selected variable (SCIP Variable object)
        self.model.branchVar(var)
        self.branch_count += 1

        if self.verbose:
            print('\tBranch count: {}. Selected var: {}.'.format(
                   self.branch_count, cands_pos[action.item()]))

        result = scip.SCIP_RESULT.BRANCHED
        if result == scip.SCIP_RESULT.BRANCHED:
            try:
                _, chosen_variable, *_ = self.model.getChildren()[0].getBranchInfos()
            except:
                # getOpenNodes, return leaves, children, siblings
                children = self.model.getOpenNodes()[1][0]

                # 仿照getBranchInfos函数
                domchg = children.getDomchg()
                boundchgs = domchg.getBoundchgs()
                nboundchgs = len(boundchgs)
                assert nboundchgs == 1

                chosen_variable = boundchgs[0].getVar()
                # _, chosen_variable, *_ = .getBranchInfos()

            assert chosen_variable is not None
            assert chosen_variable.isInLP()

        return {'result': result}

    def finalize(self):
        pass

    def finalize_zero_branch(self):
        pass



class SCIPCollectBrancher(Brancher):
    """
    Brancher to run SCIP data collection for imitation learning, with SCIPCollectEnv class.
    Instead of a single policy, 'explorer' and 'expert' rules are specified
    (each should be a string corresponding to a SCIP branching rule).
    The explorer policy runs for the top k branching decisions, then the expert takes over.
    By default, data is collected from expert decisions only. For multipolicy
    sequence collection, collect_all_phases stores explorer and expert records
    in one chronological trajectory.
    """
    def __init__(
        self,
        model,
        explorer,
        expert,
        k,
        state_dims,
        verbose,
        collect_explorer_prefix=False,
        stop_after_collect_count=None,
        collect_all_phases=False,
        use_reward_branching=False,
        collect_aux_evaluations=False,
        compact_aux_evaluations=False,
        aux_random_samples=0,
        aux_seed=0,
        policy=None,
        stop_after_record_count=None,
    ):
        super(SCIPCollectBrancher, self).__init__()

        self.model = model
        self.explorer = _reward_rule_name(explorer) if use_reward_branching else explorer
        self.expert = _reward_rule_name(expert) if use_reward_branching else expert
        self.k = k
        self.var_dim = state_dims['var_dim']
        self.node_dim = state_dims['node_dim']
        self.mip_dim = state_dims['mip_dim']
        self.verbose = verbose
        self.policy = policy
        self.use_reward_branching = use_reward_branching
        self.collect_all_phases = collect_all_phases
        self.collect_aux_evaluations = collect_aux_evaluations
        self.compact_aux_evaluations = compact_aux_evaluations
        self.aux_random_samples = int(aux_random_samples)
        self.aux_seed = int(aux_seed)

        # counters and data structures
        self.branchexec_count = 0
        self.branch_count = 0
        self.explore = True
        self.explorer_count = 0
        self.collect_count = 0  # data collect counter
        self.record_count = 0
        self.phase_counts = {"explorer": 0, "expert": 0}
        self.reward_valid_count = 0
        self.aux_reward_valid_count = 0
        self.aux_reward_count = 0
        self.collect_dict = OrderedDict()  # data dictionary to be filled with states and labels
        self.nnodes_list = []
        self.nnodesleft_list = []
        self.collect_explorer_prefix = collect_explorer_prefix
        self.stop_after_collect_count = stop_after_collect_count
        self.stop_after_record_count = stop_after_record_count
        self.explorer_prefix = []
        self.error = None

        # self.searchTree = Tree()

    def _should_stop(self):
        if self.error is not None:
            return True
        if (
            self.stop_after_collect_count is not None
            and self.collect_count >= self.stop_after_collect_count
        ):
            return True
        return (
            self.stop_after_record_count is not None
            and self.record_count >= self.stop_after_record_count
        )

    def _deterministic_seed(self, salt=0):
        modulus = 2 ** 31 - 1
        value = (
            self.aux_seed
            + 1000003 * (self.branch_count + 1)
            + 9176 * (self.branchexec_count + 1)
            + int(salt)
        )
        return int(value % modulus)

    def _collect_aux_evaluations(self, cands_pos):
        if not self.collect_aux_evaluations:
            return None

        aux = {
            "pscost": self._eval_aux_rule("pscost", cands_pos),
            "relpscost": self._eval_aux_rule("relpscost", cands_pos),
            "random": [],
        }
        for idx in range(self.aux_random_samples):
            seed = self._deterministic_seed(10000 + idx)
            aux["random"].append(self._eval_aux_rule("random", cands_pos, sample_idx=idx, seed=seed))
        if self.compact_aux_evaluations:
            return _compact_aux_evaluations(aux)
        return aux

    def _eval_aux_rule(self, rule, cands_pos, sample_idx=None, seed=None):
        try:
            if rule == "pscost":
                info = self.model.evalPscostBranchRewardPersistent()
            elif rule == "relpscost":
                info = self.model.evalRelpscostBranchRewardPersistent()
            elif rule == "random":
                info = self.model.evalRandomBranchRewardPersistent(seed=seed)
            else:
                raise ValueError(f"Unsupported aux rule: {rule}")
            return _aux_eval_payload(info, cands_pos, rule, sample_idx=sample_idx, seed=seed)
        except Exception as exc:
            return _failed_aux_eval_payload(rule, exc, sample_idx=sample_idx, seed=seed)

    def _update_aux_stats(self, aux_evaluations):
        if aux_evaluations is None:
            return

        for entry in _aux_entries(aux_evaluations):
            self.aux_reward_count += 1
            if entry.get("reward_valid", False):
                self.aux_reward_valid_count += 1

    def _store_collected_record(self, record, phase):
        self.record_count += 1
        self.phase_counts[phase] += 1
        self._update_aux_stats(record.get("aux_evaluations"))
        if record.get("reward_valid", False):
            self.reward_valid_count += 1

        if phase == "expert":
            self.collect_count += 1

        if self.collect_all_phases:
            record_id = self.record_count
            self.collect_dict[record_id] = record
            return record_id

        if phase == "expert":
            record_id = self.collect_count
            self.collect_dict[record_id] = record
            return record_id

        return None

    def _after_explorer_branched(self, record):
        pass

    def _before_expert_branch(
        self,
        allowaddcons,
        cands,
        cands_pos,
        cands_state_mat,
        node_state,
        mip_state,
        parent_lower_bound,
    ):
        return None

    def _after_expert_branched(
        self,
        record_id,
        record,
        cands,
        cands_pos,
        cands_state_mat,
        node_state,
        mip_state,
        parent_lower_bound,
    ):
        pass

    def branchexeclp(self, allowaddcons):
        if self._should_stop():
            if hasattr(self.model, "interruptSolve"):
                self.model.interruptSolve()
            return {'result': scip.SCIP_RESULT.DIDNOTRUN}

        self.explore = self.branch_count < self.k
        phase = "explorer" if self.explore else "expert"
        rule = self.explorer if self.explore else self.expert

        # get state representations
        cands, cands_pos, cands_state_mat = self.model.getCandsState(self.var_dim, self.branchexec_count)
        cands_state_mat = cands_state_mat.astype('float32')
        node_state = self.model.getNodeState(self.node_dim).astype('float32')
        mip_state = self.model.getMIPState(self.mip_dim).astype('float32')

        assert isinstance(rule, str)
        self.branchexec_count += 1
        self.nnodes_list.append(self.model.getNNodes())
        self.nnodesleft_list.append(self.model.getNNodesLeft())

        needs_record = self.collect_all_phases or phase == "expert" or self.collect_explorer_prefix
        needs_reward_context = (
            needs_record
            or self.collect_aux_evaluations
            or rule in ("pscostreward", "randomreward", "relpscostreward")
        )
        parent_lower_bound = _current_node_lower_bound(self.model) if needs_reward_context else None

        if phase == "expert":
            hook_result = self._before_expert_branch(
                allowaddcons,
                cands,
                cands_pos,
                cands_state_mat,
                node_state,
                mip_state,
                parent_lower_bound,
            )
            if hook_result is not None:
                return hook_result

        aux_evaluations = self._collect_aux_evaluations(cands_pos)
        random_seed = self._deterministic_seed(20000) if rule == "randomreward" else None
        result, branch_info = _execute_branch_rule(self.model, rule, allowaddcons, random_seed=random_seed)

        if result == scip.SCIP_RESULT.BRANCHED:
            if phase == "explorer":
                self.explorer_count += 1
            self.branch_count += 1

            if needs_record:
                record = _collect_branch_record(
                    self.model,
                    cands_pos,
                    cands_state_mat,
                    node_state,
                    mip_state,
                    parent_lower_bound,
                    phase=phase,
                    source_rule=rule,
                    branch_info=branch_info,
                    aux_evaluations=aux_evaluations,
                    policy=self.policy,
                    step_id=self.record_count + 1,
                    phase_step_id=self.phase_counts[phase] + 1,
                    branch_count=self.branch_count,
                )

                record_id = self._store_collected_record(record, phase)

                if phase == "explorer":
                    if self.collect_explorer_prefix:
                        self.explorer_prefix.append(record)
                    self._after_explorer_branched(record)
                else:
                    self._after_expert_branched(
                        record_id,
                        record,
                        cands,
                        cands_pos,
                        cands_state_mat,
                        node_state,
                        mip_state,
                        parent_lower_bound,
                    )

                if self.verbose:
                    print('\tBranch count: {} (exec. {}). '
                        'Phase: {}. '
                        'Selected varLPpos: {}. '
                        'Selected varRELpos: {}. '
                        'Num cands: {}. '
                        'Reward: {}'.format(self.branch_count, self.branchexec_count,
                                                phase,
                                                record['varLPpos'],
                                                record['varRELpos'],
                                                len(cands),
                                                record['reward'],
                                                ))

            if self._should_stop() and hasattr(self.model, "interruptSolve"):
                self.model.interruptSolve()

        return {'result': result}

    def finalize(self):
        pass


class SCIPCollectEnv:
    """
    Environment to run SCIP data collection for imitation learning, with SCIPCollectBrancher class.
    Instead of a single policy, 'explorer' and 'expert' rules are specified
    (each should be a string corresponding to a SCIP branching rule).
    The explorer policy runs for the top k branching decisions, then the expert takes over.
    Data is collected from expert decisions only.
    """

    def __init__(self):
        pass

    def run_episode(
        self,
        instance,
        name,
        explorer,
        expert,
        k,
        state_dims,
        scip_seed,
        cutoff_value,
        scip_limits,
        scip_params,
        verbose,
        brancher_name='SCIPCollectBrancher',
        brancher_cls=SCIPCollectBrancher,
        brancher_kwargs=None,
        collect_explorer_prefix=False,
        stop_after_collect_count=None,
        collect_all_phases=False,
        use_reward_branching=False,
        collect_aux_evaluations=False,
        compact_aux_evaluations=False,
        aux_random_samples=0,
        aux_seed=0,
        policy=None,
        stop_after_record_count=None,
        return_brancher=False,
        quiet=False,
    ):
        """
        :param instance: str, pathway to instance.mps.gz
        :param name: str, name of the instance (w/o extension)
        :param explorer: str, SCIP branching rule to be used as explorer
        :param expert: str, SCIP branching rule to be used as expert
        :param k: int, number of branching decision to be explored before data collection
        :param state_dims: dict, of state dimensionalities
        :param scip_seed: int, SCIP solver seed
        :param cutoff_value: float, cutoff
        :param scip_limits: dict, specifying SCIP parameter limits
        :param scip_params: dict, specifying SCIP parameter setting
        :param verbose: bool, verbosity
        :param brancher_name: str, name of the brancher to be defined
        :return:
            exp_dict: dict, containing basic statistics on the experiment (run)
            brancher.collect_dict: dict, of data (states, labels) collected by the expert
        """

        if not quiet:
            print("\nRunning data collection on instance {}".format(name))
        m = scip.Model()

        # set static solver setting (scip seed and cutoff are set below)
        init_params(m, scip_limits, scip_params)

        # set scip parameters as needed (wrt the current episode setting)
        m.setBoolParam('randomization/permutevars', True)
        m.setIntParam('randomization/permutationseed', scip_seed)  # SCIP default at 0

        m.readProblem(instance)

        if scip_params['cutoff']:
            assert cutoff_value is not None
            m.setObjlimit(cutoff_value)

        if brancher_kwargs is None:
            brancher_kwargs = {}

        brancher = brancher_cls(
            model=m,
            explorer=explorer,
            expert=expert,
            k=k,
            state_dims=state_dims,
            verbose=verbose,
            collect_explorer_prefix=collect_explorer_prefix,
            stop_after_collect_count=stop_after_collect_count,
            collect_all_phases=collect_all_phases,
            use_reward_branching=use_reward_branching,
            collect_aux_evaluations=collect_aux_evaluations,
            compact_aux_evaluations=compact_aux_evaluations,
            aux_random_samples=aux_random_samples,
            aux_seed=aux_seed,
            policy=policy,
            stop_after_record_count=stop_after_record_count,
            **brancher_kwargs
        )
        m.includeBranchrule(
            brancher,
            name=brancher_name,
            desc="bla",
            priority=999999,
            maxdepth=-1,
            maxbounddist=1
        )

        # optimize, i.e., perform the solve
        t0 = time.time()
        t0_process = time.process_time()
        m.optimize()
        t1_process = time.process_time()
        t1 = time.time()

        if not quiet:
            print("\tInstance {}. SCIP time: {} (wall-clock: {}). Nnodes: {}. FairNNodes: {}. Collected: {}".format(
                name, m.getSolvingTime(), t1 - t0, m.getNNodes(),
                m.getFairNNodes(bytes(brancher_name, 'utf-8')), brancher.collect_count
            ))

        # store episode_data
        exp_dict = {
            'name': name,
            'explorer': explorer,
            'expert': expert,
            'k': k,
            'seed': scip_seed,
            'nnodes': m.getNNodes(),
            'fair_nnodes': m.getFairNNodes(bytes(brancher_name, 'utf-8')),  # needs bytes encoding
            'nnodes_left': m.getNNodesLeft(),
            'nLP_iterations': m.getNLPIterations(),
            'max_depth': m.getMaxDepth(),
            'status': m.getStatus(),
            'gap': m.getGap(),
            'primal_bound': m.getPrimalbound(),
            'dual_bound': m.getDualbound(),
            'primaldualintegral': m.getPrimalDualIntegral(),
            'scip_solve_time': m.getSolvingTime(),
            'scip_presolve_time': m.getPresolvingTime(),
            'opt_time_process': t1_process - t0_process,
            'opt_time_wallclock': t1 - t0,
            'records_total': brancher.record_count,
            'records_by_phase': dict(brancher.phase_counts),
            'reward_valid_count': brancher.reward_valid_count,
            'aux_reward_valid_count': brancher.aux_reward_valid_count,
            'aux_reward_count': brancher.aux_reward_count,
            # 'nnodes_list': brancher.nnodes_list,
            # 'nnodesleft_list': brancher.nnodesleft_list,
        }

        m.freeProb()

        if return_brancher:
            return exp_dict, brancher.collect_dict, brancher

        return exp_dict, brancher.collect_dict

class ILEvalEnv:
    """
    Environment to evaluate a trained Imitation Learning policy, using ILEvalBrancher.
    The specified branching policy is a trained IL policy.
    """
    def __init__(self, device, relpscost_times=0):
        self.device = device
        self.relpscost_times = relpscost_times

    def run_episode(self, instance, name, policy, policy_name, state_dims,
                    scip_seed, cutoff_value, scip_limits, scip_params, verbose,
                    is_init = False,
                    brancher_name='ILEvalBrancher'):
        """
        :param instance: str, pathway to instance.mps.gz
        :param name: str, name of the instance (w/o extension)
        :param policy: a trained IL policy
        :param policy_name: str, name of the policy
        :param state_dims: dict, of state dimensionalities
        :param scip_seed: int, SCIP solver seed
        :param cutoff_value: float, cutoff
        :param scip_limits: dict, specifying SCIP parameter limits
        :param scip_params: dict, specifying SCIP parameter setting
        :param verbose: bool, verbosity
        :param brancher_name: str, name of the brancher to be defined
        :return:
            exp_dict: dict, containing basic statistics on the experiment (run)
        """

        print("\nRunning IL evaluation on instance {}".format(name))
        m = scip.Model()

        # set static solver setting (scip seed and cutoff are set below)
        init_params(m, scip_limits, scip_params)

        # set scip parameters as needed (wrt the current episode setting)
        m.setBoolParam('randomization/permutevars', True)
        m.setIntParam('randomization/permutationseed', scip_seed)  # SCIP default at 0

        m.readProblem(instance)

        if scip_params['cutoff']:
            assert cutoff_value is not None
            m.setObjlimit(cutoff_value)

        # define brancher
        brancher = ILEvalBrancher(
            model=m,
            device=self.device,
            policy=policy,
            state_dims=state_dims,
            verbose=verbose,
            is_init = is_init,
            relpscost_times=self.relpscost_times
        )
        m.includeBranchrule(
            brancher,
            name=brancher_name,
            desc="bla",
            priority=999999,
            maxdepth=-1,
            maxbounddist=1
        )

        # perform the episode
        try:
            t0 = time.time()
            t0_process = time.process_time()
            m.optimize()
            t1_process = time.process_time()
            t1 = time.time()
            print("\tInstance: {}. Nnodes: {}. Branch count: {}. Status: {}. Gap: {:.4f}".format(
                name,
                m.getNNodes(),
                brancher.branch_count,
                m.getStatus(),
                m.getGap())
            )
        except:
            print("\tSCIP exception or error.")
            t0 = time.time()
            t0_process = time.process_time()
            t1 = t0
            t1_process = t0_process

        # update exp_dict
        exp_dict = {
            'name': name,
            'policy': policy_name,
            'seed': scip_seed,
            'nnodes': m.getNNodes(),
            'fair_nnodes': m.getFairNNodes(bytes(brancher_name, 'utf-8')),  # needs bytes encoding
            'nnodes_left': m.getNNodesLeft(),
            'nLP_iterations': m.getNLPIterations(),
            'max_depth': m.getMaxDepth(),
            'status': m.getStatus(),
            'gap': m.getGap(),
            'primal_bound': m.getPrimalbound(),
            'dual_bound': m.getDualbound(),
            'primaldualintegral': m.getPrimalDualIntegral(),
            'scip_solve_time': m.getSolvingTime(),
            'scip_presolve_time': m.getPresolvingTime(),
            'opt_time_process': t1_process - t0_process,
            'opt_time_wallclock': t1 - t0,
        }

        m.freeProb()

        return exp_dict


class SeqEvalEnv:
    """
    Environment to evaluate a trained Imitation Learning policy, using ILEvalBrancher.
    The specified branching policy is a trained IL policy.
    """
    def __init__(
        self, device, max_seq_len=99, relpscost_times=0, use_reward=True,
        reward_override="none", reward_override_max_value=1.0,
        reward_override_min_value=0.0, reward_override_depth_scale=49,
        inference_reward_eval_mode="active",
        reward_token_clip=DEFAULT_REWARD_TOKEN_CLIP,
        invalid_reward_value=DEFAULT_INVALID_REWARD_VALUE,
        clipped_reward_value=None,
        infinity_reward_threshold=DEFAULT_INFINITY_REWARD_THRESHOLD,
        reward_transform=REWARD_TRANSFORM_RAW):
        self.device = device
        self.max_seq_len = max_seq_len
        self.relpscost_times = relpscost_times
        self.use_reward = use_reward
        self.reward_override = reward_override
        self.reward_override_max_value = reward_override_max_value
        self.reward_override_min_value = reward_override_min_value
        self.reward_override_depth_scale = reward_override_depth_scale
        self.inference_reward_eval_mode = inference_reward_eval_mode
        self.reward_token_clip = reward_token_clip
        self.invalid_reward_value = invalid_reward_value
        self.clipped_reward_value = reward_token_clip if clipped_reward_value is None else clipped_reward_value
        self.infinity_reward_threshold = infinity_reward_threshold
        self.reward_transform = reward_transform

    def run_episode(self, instance, name, policy, policy_name, llm, llm_name,
                    state_dims, scip_seed, cutoff_value, scip_limits,
                    scip_params, verbose, is_init = False,brancher_name='ILEvalBrancher'):
        """
        :param instance: str, pathway to instance.mps.gz
        :param name: str, name of the instance (w/o extension)
        :param policy: a trained IL policy
        :param policy_name: str, name of the policy
        :param llm: a trained LLM policy
        :param llm_name: str, name of the llm policy
        :param state_dims: dict, of state dimensionalities
        :param scip_seed: int, SCIP solver seed
        :param cutoff_value: float, cutoff
        :param scip_limits: dict, specifying SCIP parameter limits
        :param scip_params: dict, specifying SCIP parameter setting
        :param verbose: bool, verbosity
        :param brancher_name: str, name of the brancher to be defined
        :return:
            exp_dict: dict, containing basic statistics on the experiment (run)
        """

        print("\nRunning IL evaluation on instance {}".format(name))
        m = scip.Model()

        # set static solver setting (scip seed and cutoff are set below)
        init_params(m, scip_limits, scip_params)

        # set scip parameters as needed (wrt the current episode setting)
        m.setBoolParam('randomization/permutevars', True)
        m.setIntParam('randomization/permutationseed', scip_seed)  # SCIP default at 0

        # # 初始化时，更靠近strong
        # m.setRealParam("branching/relpscost/minreliable", 5.0)     # 至少 10 次 strong branching 才算可靠
        # m.setRealParam("branching/relpscost/maxreliable", 10.0)     # 最多 20 次 strong branching 也得可靠了
        # m.setIntParam('branching/relpscost/initcand', 200)


        m.readProblem(instance)

        if scip_params['cutoff']:
            assert cutoff_value is not None
            m.setObjlimit(cutoff_value)

        # define brancher
        # brancher = SeqEvalBrancher(
        brancher = MambaEvalBrancher(
            model=m,
            device=self.device,
            policy=policy,
            llm=llm,
            state_dims=state_dims,
            verbose=verbose,
            max_seq_len=self.max_seq_len,
            is_init=is_init,
            relpscost_times=self.relpscost_times,
            use_reward=self.use_reward,
            reward_override=self.reward_override,
            reward_override_max_value=self.reward_override_max_value,
            reward_override_min_value=self.reward_override_min_value,
            reward_override_depth_scale=self.reward_override_depth_scale,
            inference_reward_eval_mode=self.inference_reward_eval_mode,
            reward_token_clip=self.reward_token_clip,
            invalid_reward_value=self.invalid_reward_value,
            clipped_reward_value=self.clipped_reward_value,
            infinity_reward_threshold=self.infinity_reward_threshold,
            reward_transform=self.reward_transform
        )
        m.includeBranchrule(
            brancher,
            name=brancher_name,
            desc="bla",
            priority=999999,
            maxdepth=-1,
            maxbounddist=1
        )

        # perform the episode
        try:
            t0 = time.time()
            t0_process = time.process_time()
            m.optimize()
            t1_process = time.process_time()
            t1 = time.time()
            print("\tInstance: {}. Nnodes: {}. Branch count: {}. Status: {}. Gap: {:.4f}".format(
                name,
                m.getNNodes(),
                brancher.branch_count,
                m.getStatus(),
                m.getGap())
            )
        except:
            print("\tSCIP exception or error.")
            t0 = time.time()
            t0_process = time.process_time()
            t1 = t0
            t1_process = t0_process

        # update exp_dict
        exp_dict = {
            'name': name,
            'policy': policy_name,
            'llm': llm_name,
            'seed': scip_seed,
            'nnodes': m.getNNodes(),
            'fair_nnodes': m.getFairNNodes(bytes(brancher_name, 'utf-8')),  # needs bytes encoding
            'nnodes_left': m.getNNodesLeft(),
            'nLP_iterations': m.getNLPIterations(),
            'max_depth': m.getMaxDepth(),
            'status': m.getStatus(),
            'gap': m.getGap(),
            'primal_bound': m.getPrimalbound(),
            'dual_bound': m.getDualbound(),
            'primaldualintegral': m.getPrimalDualIntegral(),
            'scip_solve_time': m.getSolvingTime(),
            'scip_presolve_time': m.getPresolvingTime(),
            'opt_time_process': t1_process - t0_process,
            'opt_time_wallclock': t1 - t0,
            'reward_override': self.reward_override,
            'reward_override_max_value': self.reward_override_max_value,
            'reward_override_min_value': self.reward_override_min_value,
            'reward_override_depth_scale': self.reward_override_depth_scale,
            'inference_reward_eval_mode': self.inference_reward_eval_mode,
            'reward_token_clip': self.reward_token_clip,
            'invalid_reward_value': self.invalid_reward_value,
            'clipped_reward_value': self.clipped_reward_value,
            'infinity_reward_threshold': self.infinity_reward_threshold,
            'reward_transform': self.reward_transform,
            'episode_rewards': brancher.episode_rewards,
            'raw_episode_rewards': brancher.raw_episode_rewards,
            'episode_reward_valid': brancher.episode_reward_valid,
        }

        m.freeProb()

        return exp_dict
