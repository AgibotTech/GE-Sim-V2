import platform
from unittest.mock import Mock

import numpy as np
import pytest


def test_render_band_from_bundle(demo_bundle_dir):
    from gesim.conditioning.band import render_band_from_bundle
    from gesim.episode import EpisodeBundle

    bundle = EpisodeBundle.load(demo_bundle_dir)
    band, c2w = render_band_from_bundle(bundle)
    band = np.asarray(band)
    assert band.ndim == 5 and band.shape[0] == 3
    assert float(band.min()) >= 0.0 and float(band.max()) <= 1.0
    v, t = band.shape[1], band.shape[2]
    assert c2w.shape == (v, t, 4, 4)


def test_failed_kinematics_reset_blocks_step_until_recovery(demo_bundle_dir, monkeypatch):
    from gesim import WorldModelEnv
    from gesim.episode import EpisodeBundle

    client = Mock()
    monkeypatch.setattr("gesim.env.WorldModelClient", lambda *args, **kwargs: client)
    monkeypatch.setattr("gesim.env.render_band_from_bundle", lambda bundle: ([], []))
    bundle = EpisodeBundle.load(demo_bundle_dir)
    client.step.return_value = (bundle.first_frame[None], None)
    with WorldModelEnv("http://localhost") as env:
        env.reset(bundle, conditioning="episode")
        unavailable = Mock(side_effect=OSError("missing FK library"))
        monkeypatch.setattr("gesim.conditioning.policy_band._default_kinematics", unavailable)
        with pytest.raises(OSError, match="missing FK library"):
            env.reset(bundle, conditioning="action")
        with pytest.raises(RuntimeError, match="reset"):
            env.step(bundle.actions[:1])
        client.step.assert_not_called()

        env.reset(bundle, conditioning="episode")
        _, _, _, info = env.step(bundle.actions[:1])
        assert info.frames.shape[0] == 1


def test_policy_band_renderer(demo_bundle_dir):
    from gesim.conditioning.policy_band import PolicyBandRenderer
    from gesim.episode import EpisodeBundle

    bundle = EpisodeBundle.load(demo_bundle_dir)
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        # The bundled Genie-01 backend is an x86-64 Linux shared object.
        with pytest.raises(OSError, match=r"_g01_fk\.so"):
            PolicyBandRenderer(bundle)
        return
    renderer = PolicyBandRenderer(bundle)
    assert bundle.actions is not None
    actions = bundle.actions[:25]
    band, c2w = renderer.render(actions)
    assert np.asarray(band).shape[2] == 25
    assert c2w.shape[1] == 25
