import math


REWARD_STATE_INVALID = 0
REWARD_STATE_FINITE = 1
REWARD_STATE_CLIPPED = 2

DEFAULT_REWARD_TOKEN_CLIP = 1000.0
DEFAULT_INVALID_REWARD_VALUE = -1.0
DEFAULT_INFINITY_REWARD_THRESHOLD = 1.0e20
REWARD_TRANSFORM_RAW = "raw"
REWARD_TRANSFORM_PARENT_LB_NORM = "parent_lb_norm"
SUPPORTED_REWARD_TRANSFORMS = (
    REWARD_TRANSFORM_RAW,
    REWARD_TRANSFORM_PARENT_LB_NORM,
)


def sanitize_reward(
    reward,
    reward_valid=True,
    reward_token_clip=DEFAULT_REWARD_TOKEN_CLIP,
    invalid_reward_value=DEFAULT_INVALID_REWARD_VALUE,
    clipped_reward_value=None,
    infinity_reward_threshold=DEFAULT_INFINITY_REWARD_THRESHOLD,
    reward_transform=REWARD_TRANSFORM_RAW,
    parent_lower_bound=None,
):
    """Map raw SCIP rewards to stable model inputs and loss-comparison values."""
    reward_token_clip = float(reward_token_clip)
    invalid_reward_value = float(invalid_reward_value)
    if clipped_reward_value is None:
        clipped_reward_value = reward_token_clip
    clipped_reward_value = float(clipped_reward_value)
    infinity_reward_threshold = float(infinity_reward_threshold)
    if reward_transform not in SUPPORTED_REWARD_TRANSFORMS:
        raise ValueError(f"Unsupported reward_transform: {reward_transform}")

    if not reward_valid:
        return {
            "value": invalid_reward_value,
            "compare_value": None,
            "valid": False,
            "state": REWARD_STATE_INVALID,
        }

    if reward is None:
        return {
            "value": clipped_reward_value,
            "compare_value": clipped_reward_value,
            "valid": True,
            "state": REWARD_STATE_CLIPPED,
        }

    raw = float(reward)
    if not math.isfinite(raw) or abs(raw) >= infinity_reward_threshold:
        return {
            "value": clipped_reward_value,
            "compare_value": clipped_reward_value,
            "valid": True,
            "state": REWARD_STATE_CLIPPED,
        }

    value = raw
    if reward_transform == REWARD_TRANSFORM_PARENT_LB_NORM:
        denom = 1.0
        if parent_lower_bound is not None:
            parent = float(parent_lower_bound)
            if math.isfinite(parent):
                denom = abs(parent) + 1.0
        value = raw / denom

    clipped = max(-reward_token_clip, min(reward_token_clip, value))
    state = REWARD_STATE_CLIPPED if clipped != value else REWARD_STATE_FINITE
    return {
        "value": clipped,
        "compare_value": clipped,
        "valid": True,
        "state": state,
    }
