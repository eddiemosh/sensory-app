"""Simple actions suggested with each intervention (FR20), and that they stay
everyday suggestions rather than medical advice (NFR4)."""

import re

import pytest

from earitation.config import DEFAULT_CONFIG
from earitation.decision import Intervention
from earitation.detector import use_trained_detector

MEDICAL_WORDS = re.compile(
    r"\b(diagnos|treat|therap|cure|symptom|disorder|medic|clinical)", re.IGNORECASE
)


@pytest.mark.parametrize("intervention", DEFAULT_CONFIG.interventions, ids=lambda i: i.id)
def test_every_intervention_suggests_a_few_actions(intervention):
    assert 2 <= len(intervention.actions) <= 3
    assert len(set(intervention.actions)) == len(intervention.actions)
    for action in intervention.actions:
        assert action[0].isupper() and action.endswith("."), action


@pytest.mark.parametrize("config", [DEFAULT_CONFIG, use_trained_detector(DEFAULT_CONFIG)])
def test_interventions_that_alarms_lead_to_start_with_an_alarm_check(config):
    """Alarms lead to their own intervention, or to the multi-category one when
    other sounds also meet the rule. Either way the first action is to check
    that the alarm is not a warning before blocking it out."""
    alarms = next(c for c in config.categories if c.id == "alarms")
    for intervention_id in (alarms.intervention_id, config.multi_category_intervention):
        first = config.intervention(intervention_id).actions[0]
        assert "alarm" in first and "warning" in first, first


def test_actions_make_no_medical_claims():
    for intervention in DEFAULT_CONFIG.interventions:
        for action in intervention.actions:
            assert not MEDICAL_WORDS.search(action), action


def test_an_intervention_can_have_no_actions():
    assert Intervention("quiet", "Quiet", "Nothing to play.").actions == ()
