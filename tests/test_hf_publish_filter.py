"""The Hugging Face dataset filter publishes only allowlisted real footage and fails closed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_publish as hp  # noqa: E402

SOURCES = [
    "hz_2026cur_qm5_f000100",
    "mv_2026cabl_qm34_corner_left_f00599",
    "mv_2026mantatru_qm8_main_f01200",
    "bl_synth_000005_corner_red",
    "bumper_equip_0001_jpg.rf.01acd5cc40b9f05417549e464c8afc01",
    "bumper_equip_neg_equipment_2026alhu_qm51_tablet2_frame00002400",
    "ch_corner_right_000414_0",
]
IDX = {}
for stem in SOURCES:
    IDX.setdefault(stem[:hp.AUG_SRC_CHARS], []).append(stem)


def reason(stem):
    return hp._exclude_reason(stem, IDX)


def test_real_sources_are_kept():
    for stem in ("hz_2026cur_qm5_f000100", "mv_2026cabl_qm34_corner_left_f00599", "ch_corner_right_000414_0",
                 "bumper_equip_0001_jpg.rf.01acd5cc40b9f05417549e464c8afc01",
                 "bumper_equip_neg_equipment_2026alhu_qm51_tablet2_frame00002400",
                 "aug_comb_00096_mv_2026cabl_qm34_corner_"):
        assert reason(stem) is None, stem


def test_partner_frames_and_their_augmentations_are_dropped():
    assert reason("bl_synth_000005_corner_red") == "partner"
    assert reason("mv_2026mantatru_qm8_main_f01200") == "partner"
    assert reason("aug_occ_00002_mv_2026sonartru_qm1_main") == "partner"
    assert reason("aug_comb_00263_mv_2026mantatru_qm8_main") == "partner"


def test_unknown_provenance_fails_closed():
    assert reason("mv_2026newsim_qm1_main_f00001") == "unlisted_event"
    assert reason("drone_2026cur_qm1_f1") == "unlisted_source"
    assert reason("rf_frc_train_1") == "not_roboflow_export"
    assert reason("aug_comb_00001_zz_unknown_source_frame_") == "aug_untraced"


def test_no_listed_event_is_a_sim():
    assert not any(hp.PARTNER_RE.search(ev) for ev in hp.REAL_EVENTS)
