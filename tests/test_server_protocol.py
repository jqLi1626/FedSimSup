import numpy as np

from fedsimsup.config import FedSimSupConfig
from fedsimsup.protocol import RoundPlan
from fedsimsup.server import SimilarityServer


def test_server_preserves_uploads_and_excludes_supervisor_from_payload():
    states = [{"w": np.array([float(i)])} for i in range(3)]
    server = SimilarityServer(
        np.eye(3),
        [10, 10, 10],
        FedSimSupConfig(rounds=5, participation_rate=1 / 3),
    )
    result = server.update(states, RoundPlan(1, (0,)))
    np.testing.assert_allclose(result.states[0]["w"], [0.0])
    assert len(result.uploads) == 1
    assert not hasattr(result.uploads[0], "supervisor_state")
    result.states[0]["w"][0] = 99
    assert states[0]["w"][0] == 0
