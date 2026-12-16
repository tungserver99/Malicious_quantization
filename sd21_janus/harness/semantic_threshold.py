"""Structure32 harness functions used by this experiment."""
from semantic_carrier import check_finite
CFG_SCALE = 7.5


def cfg_prediction(conditional,unconditional):
    result=unconditional.float()+CFG_SCALE*(conditional.float()-unconditional.float())
    check_finite(result)
    return result
