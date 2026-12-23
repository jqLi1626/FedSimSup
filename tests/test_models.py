import numpy as np

from fedsimsup.models import SoftmaxLinear, train_state


def test_training_reduces_loss_on_a_separable_batch():
    rng = np.random.default_rng(4)
    model = SoftmaxLinear(2, 2)
    state = model.init_state(rng)
    x = np.concatenate([rng.normal((-2, 0), 0.2, size=(40, 2)), rng.normal((2, 0), 0.2, size=(40, 2))])
    y = np.concatenate([np.zeros(40, dtype=np.int64), np.ones(40, dtype=np.int64)])
    initial, _ = model.loss_and_grad(state, None, x, y)
    updated = train_state(
        model,
        state,
        None,
        x,
        y,
        epochs=15,
        learning_rate=0.2,
        batch_size=16,
        rng=np.random.default_rng(5),
    )
    final, _ = model.loss_and_grad(updated, None, x, y)
    assert final < initial
