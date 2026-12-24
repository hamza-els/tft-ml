"""Training on names nobody has confirmed yet (a new set's first model)."""
from scripts.train_unit_classifier import training_labels

QUEUE = {"a.jpg": {"name": "Lulu", "how": "bought", "p": 0.2}, "b.jpg": {"name": "Lulu", "how": "learned", "p": 0.95},
         "c.jpg": {"name": "Jax", "how": "learned", "p": 0.75}, "d.jpg": {"name": "Jax", "how": "bought", "p": 0.9},
         "e.jpg": {"name": "Jax", "how": "learned", "p": 0.99}}


def test_confirmed_labels_alone_by_default():
    assert training_labels({"a.jpg": "Vi"}, QUEUE, {}, None) == {"a.jpg": "Vi"}


def test_unconfirmed_names_fill_in_but_never_beat_a_label_or_a_wrong_mark():
    got = training_labels({"a.jpg": "Vi"}, QUEUE, {"d.jpg": "Jax", "e.jpg": "Lulu"}, 0.9)
    assert got == {"a.jpg": "Vi", "b.jpg": "Lulu", "e.jpg": "Jax"}     # e was marked wrong as Lulu, it's Jax now
