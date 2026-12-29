"""Portable, float32 inference for the frozen breakout excursion model."""
import numpy as np


def score(snapshot, features):
    x = np.asarray(features, dtype=np.float32)
    if x.shape != (len(snapshot["features"]),) or not np.isfinite(x).all():
        raise ValueError("Missing or invalid excursion features")
    value = np.float32(snapshot["base"])
    for node in snapshot["trees"]:
        while isinstance(node, list):
            index, threshold, left, right = node
            node = left if x[index] < np.float32(threshold) else right
        value += np.float32(node)
    if not np.isfinite(value):
        raise ValueError("Invalid excursion estimate")
    return float(value)


def export(model, matrix, expected, n_train):
    import base64
    import hashlib
    import json
    import zlib
    from ml_ranker import FEATURE_NAMES

    def compact(node):
        if "leaf" in node:
            return node["leaf"]
        children = {c["nodeid"]:c for c in node["children"]}
        return [int(node["split"].removeprefix("f")), node["split_condition"],
                compact(children[node["yes"]]), compact(children[node["no"]])]

    params = json.loads(model.save_config())["learner"]["learner_model_param"]
    snapshot = dict(base=float(params["base_score"].strip("[] ")), features=list(FEATURE_NAMES),
                    n_train=n_train, trees=[compact(json.loads(t)) for t in model.get_dump(dump_format="json")])
    raw = json.dumps(snapshot, separators=(",", ":"), allow_nan=False).encode()
    encoded = base64.b64encode(zlib.compress(raw, 9)).decode()
    print("SNAPSHOT_SHA", hashlib.sha256(raw).hexdigest(), len(raw), flush=True)
    for i in range(0,len(encoded),2000):
        print("SNAPSHOT_PART", i, encoded[i:i+2000], flush=True)
    actual = np.array([score(snapshot, x) for x in matrix])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
    np.testing.assert_array_equal(actual < .75, expected < .75)
    print("SNAPSHOT_PARITY", n_train, len(actual), float(np.max(abs(actual-expected))), flush=True)
