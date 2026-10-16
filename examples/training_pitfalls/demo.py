"""Three deterministic CPU experiments exposing misleading training/evaluation signals."""

import numpy as np


def entity_split_experiment(seed=42):
    """ID-only memorization: row splits vs unseen-entity splits."""
    rng = np.random.default_rng(seed)
    entity_labels = rng.integers(0, 2, size=100)
    entities = np.repeat(np.arange(100), 8)
    labels = entity_labels[entities]
    rows = rng.permutation(len(entities))
    random_train, random_test = rows[:640], rows[640:]
    groups = rng.permutation(100)
    group_train = np.flatnonzero(np.isin(entities, groups[:80]))
    group_test = np.flatnonzero(np.isin(entities, groups[80:]))
    results = {}
    for name, train, test in (("row_split", random_train, random_test),
                              ("entity_split", group_train, group_test)):
        lookup = dict(zip(entities[train], labels[train]))
        majority = int(np.mean(labels[train]) >= 0.5)
        predictions = np.array([lookup.get(entity, majority) for entity in entities[test]])
        overlap = set(entities[train]).intersection(entities[test])
        results[name] = {"accuracy": float(np.mean(predictions == labels[test])),
                         "shared_entities": len(overlap), "test_rows": len(test)}
    return results


def masked_cross_entropy(logits, labels):
    """Return valid-token mean and the misleading all-position mean after masking."""
    valid = labels != -100
    if not np.any(valid):
        raise ValueError("at least one valid target is required")
    selected_logits = logits[valid]
    selected_labels = labels[valid]
    if np.any(selected_labels < 0) or np.any(selected_labels >= logits.shape[-1]):
        raise ValueError("valid labels must be within the class range")
    shifted = selected_logits - selected_logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    losses = -log_probs[np.arange(len(selected_labels)), selected_labels]
    return float(np.mean(losses)), float(np.sum(losses) / len(labels))


def padding_experiment():
    logits = np.array([[2.0, 0.0], [0.0, 2.0]])
    labels = np.array([0, 1])
    plain = masked_cross_entropy(logits, labels)
    padded_logits = np.concatenate((logits, np.zeros((6, 2))))
    padded_labels = np.concatenate((labels, np.full(6, -100)))
    padded = masked_cross_entropy(padded_logits, padded_labels)
    return {"valid_mean_without_padding": plain[0], "valid_mean_with_padding": padded[0],
            "wrong_mean_with_padding": padded[1]}


def mse_gradient(weight, x, target):
    """Scalar linear model y_hat = weight * x; mean squared error gradient."""
    return float(np.mean(2 * (weight * x - target) * x))


def accumulation_experiment():
    x, target = np.ones(4), np.array([0.0, 0.0, 0.0, 10.0])
    first = mse_gradient(0.0, x[:3], target[:3])
    second = mse_gradient(0.0, x[3:], target[3:])
    return {"full_batch_gradient": mse_gradient(0.0, x, target),
            "wrong_equal_microbatch_mean": (first + second) / 2,
            "correct_element_weighted_mean": (3 * first + second) / 4}


def main():
    for name, report in (("ENTITY SPLIT", entity_split_experiment()),
                          ("PADDING LOSS", padding_experiment()),
                          ("GRADIENT ACCUMULATION", accumulation_experiment())):
        print(name)
        for key, value in report.items():
            print(f"  {key}: {value}")
    print("Synthetic demonstrations; split and loss definitions must match your actual task.")


if __name__ == "__main__":
    main()
