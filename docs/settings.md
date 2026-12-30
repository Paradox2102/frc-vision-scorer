# Job settings

Generated from [the registry](../web/job_config.py) by `python -m scripts.contributor_docs`. Search for the JSON key or environment variable.

A job takes its settings from per-job JSON, runtime settings, the environment and finally the code defaults below, in that order. The launcher sets environment values. Inspect `GET /api/settings` for the next job's effective values and sources.

Status describes the control, independent of whether it starts enabled. Supported covers normal use. Experimental needs validation for your workload. Legacy serves older backends. Deprecated preserves past experiments with poor results. See [the evidence](experiments.md). Older aliases remain accepted. The canonical name wins.

## Tracking backend

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `tracking_backend` | `TRACKING_BACKEND` | str | `detector` | sam2, sam3, detector, onepass | Supported | — |
| `detector_batch_size` | `DETECTOR_BATCH_SIZE` | int | `1` | ≥ 1, ≤ 8 | Experimental | — |
| `sam2_model_size` | `SAM2_MODEL_SIZE` | str | `small` | tiny, small, base_plus, large | Legacy | — |
| `sam3_track_fps` | `SAM3_TRACK_FPS` | float | `10.0` | ≥ 0.5, ≤ 60.0 | Supported | `sam2_track_fps`, `SAM2_TRACK_FPS` |
| `frame_knobs_fps_relative` | `FRAME_KNOBS_FPS_RELATIVE` | bool | `true` | — | Supported | — |
| `sam3_export_scale` | `SAM3_EXPORT_SCALE` | float | `0.5` | ≥ 0.25, ≤ 1.0 | Supported | `sam2_export_scale`, `SAM2_EXPORT_SCALE` |
| `sam3_max_gpu_frames` | `SAM3_MAX_GPU_FRAMES` | int | `0` | ≥ 0 | Supported | `sam2_max_gpu_frames`, `SAM2_MAX_GPU_FRAMES` |
| `sam2_vos_optimized` | `SAM2_VOS_OPTIMIZED` | bool | `false` | — | Legacy | — |
| `sam3_chunk_frames` | `SAM3_CHUNK_FRAMES` | int | `200` | ≥ 16, ≤ 2000 | Supported | — |
| `sam3_multiplex` | `SAM3_MULTIPLEX` | bool | `false` | — | Experimental | — |
| `sam3_skip_detector_heads` | `SAM3_SKIP_DETECTOR_HEADS` | bool | `true` | — | Supported | — |
| `sam3_retire_culled` | `SAM3_RETIRE_CULLED` | bool | `true` | — | Supported | — |
| `sam3_frame_load_workers` | `SAM3_FRAME_LOAD_WORKERS` | int | `0` | ≥ 0, ≤ 64 | Supported | — |
| `sam3_parallel_views` | `SAM3_PARALLEL_VIEWS` | bool | `false` | — | Legacy | — |
| `sam3_view_processes` | `SAM3_VIEW_PROCESSES` | bool | `false` | — | Supported | — |
| `sam3_parallel_max` | `SAM3_PARALLEL_MAX` | int | `3` | ≥ 1, ≤ 8 | Supported | — |
| `sam3_parallel_streams` | `SAM3_PARALLEL_STREAMS` | bool | `true` | — | Legacy | — |
| `selective_mask_prop` | `SELECTIVE_MASK_PROP` | bool | `true` | — | Supported | — |
| `selective_margin_entry` | `SELECTIVE_MARGIN_ENTRY` | float | `0.05` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `selective_margin_exit` | `SELECTIVE_MARGIN_EXIT` | float | `0.1` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `selective_gap_trigger` | `SELECTIVE_GAP_TRIGGER` | int | `7` | ≥ 1 | Supported | — |
| `selective_min_streak` | `SELECTIVE_MIN_STREAK` | int | `5` | ≥ 1 | Supported | — |
| `selective_window_max_frames` | `SELECTIVE_WINDOW_MAX_FRAMES` | int | `120` | ≥ 8 | Supported | — |
| `selective_mask_overlap_exit` | `SELECTIVE_MASK_OVERLAP_EXIT` | float | `0.9` | ≥ 0.5, ≤ 1.0 | Supported | — |
| `selective_kill_coast` | `SELECTIVE_KILL_COAST` | bool | `false` | — | Deprecated | — |
| `selective_kill_coast_frames` | `SELECTIVE_KILL_COAST_FRAMES` | int | `24` | ≥ 1, ≤ 240 | Deprecated | — |
| `selective_sam_budget_frac` | `SELECTIVE_SAM_BUDGET_FRAC` | float | `1.0` | ≥ 0.1, ≤ 10.0 | Supported | — |
| `selective_app_weight` | `SELECTIVE_APP_WEIGHT` | float | `0.3` | ≥ 0.0, ≤ 5.0 | Supported | — |
| `selective_app_ema` | `SELECTIVE_APP_EMA` | float | `0.9` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `selective_starve_windows` | `SELECTIVE_STARVE_WINDOWS` | bool | `false` | — | Experimental | — |
| `selective_starve_trigger` | `SELECTIVE_STARVE_TRIGGER` | int | `7` | ≥ 1 | Experimental | — |
| `selective_starve_max_frames` | `SELECTIVE_STARVE_MAX_FRAMES` | int | `0` | ≥ 0 | Experimental | — |
| `selective_starve_min_obs` | `SELECTIVE_STARVE_MIN_OBS` | int | `30` | ≥ 0 | Experimental | — |
| `selective_retire_closed` | `SELECTIVE_RETIRE_CLOSED` | bool | `true` | — | Supported | — |
| `selective_lazy_seed` | `SELECTIVE_LAZY_SEED` | bool | `false` | — | Experimental | — |
| `sam3_compile` | `SAM3_COMPILE` | bool | `false` | — | Experimental | — |
| `corner_track_stride` | `CORNER_TRACK_STRIDE` | int | `2` | ≥ 1, ≤ 8 | Supported | — |
| `corner_dense_seconds` | `CORNER_DENSE_SECONDS` | float | `25.0` | ≥ 0.0 | Supported | — |
| `stream_analysis` | `STREAM_ANALYSIS` | bool | `true` | — | Supported | — |
| `parallel_analysis` | `PARALLEL_ANALYSIS` | bool | `false` | — | Supported | — |
| `parallel_video_io` | `PARALLEL_VIDEO_IO` | bool | `false` | — | Experimental | — |

## Seeding & re-seeding

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `sam3_prompt_offset_seconds` | `SAM3_PROMPT_OFFSET_SECONDS` | float | `0.0` | ≥ 0.0 | Supported | `sam2_prompt_offset_seconds`, `SAM2_PROMPT_OFFSET_SECONDS` |
| `reprompt_seconds` | `REPROMPT_SECONDS` | float | `2.0` | ≥ 0.1 | Supported | — |
| `opening_reprompt_seconds` | `OPENING_REPROMPT_SECONDS` | float | `0.5` | ≥ 0.0 | Supported | — |
| `opening_window_seconds` | `OPENING_WINDOW_SECONDS` | float | `6.0` | ≥ 0.0 | Supported | — |
| `auto_start_lead_seconds` | `AUTO_START_LEAD_SECONDS` | float | `2.5` | ≥ 0.0 | Supported | — |
| `motion_override` | `SAM3_MOTION_OVERRIDE_ENABLED` | bool | `false` | — | Supported | `SAM2_MOTION_OVERRIDE_ENABLED` |
| `motion_energy_thresh` | `SAM3_MOTION_ENERGY_THRESH` | float | `0.04` | ≥ 0.0, ≤ 1.0 | Supported | `SAM2_MOTION_ENERGY_THRESH` |
| `motion_gated_conf` | `MOTION_GATED_CONF_ENABLED` | bool | `true` | — | Supported | — |
| `det_conf_floor` | `DET_CONF_FLOOR` | float | `0.12` | ≥ 0.01, ≤ 1.0 | Supported | — |
| `motion_seed_blobs` | `MOTION_SEED_BLOBS_ENABLED` | bool | `false` | — | Experimental | — |
| `motion_blob_window_s` | `MOTION_BLOB_WINDOW_S` | float | `6.0` | ≥ 0.0 | Experimental | — |
| `start_zone_seed` | `START_ZONE_SEED_ENABLED` | bool | `false` | — | Experimental | — |
| `start_zone_depth_m` | `START_ZONE_DEPTH_M` | float | `2.0` | ≥ 0.5, ≤ 8.0 | Experimental | — |
| `start_zone_window_s` | `START_ZONE_WINDOW_S` | float | `6.0` | ≥ 0.0 | Experimental | — |
| `seed_union_extent` | `SEED_UNION_EXTENT_ENABLED` | bool | `false` | — | Supported | — |
| `neg_point_prompts` | `SAM3_NEG_POINT_PROMPTS` | bool | `true` | — | Supported | `SAM2_NEG_POINT_PROMPTS` |

## Track hygiene

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `cull_hijack_enabled` | `CULL_HIJACK_ENABLED` | bool | `false` | — | Experimental | — |
| `cull_main_view_only` | `CULL_MAIN_VIEW_ONLY` | bool | `true` | — | Experimental | — |
| `person_veto_enabled` | `SAM3_PERSON_VETO_ENABLED` | bool | `false` | — | Experimental | `SAM2_PERSON_VETO_ENABLED` |
| `zone_blind_corroboration` | `ZONE_BLIND_CORROB` | bool | `false` | — | Experimental | — |
| `corrob_conf_floor` | `CORROB_CONF_FLOOR` | float | `0.0` | ≥ 0.0, ≤ 1.0 | Experimental | — |
| `reanchor_enabled` | `SAM3_REANCHOR_ENABLED` | bool | `false` | — | Experimental | `SAM2_REANCHOR_ENABLED` |
| `dark_reanchor_enabled` | `SAM3_DARK_REANCHOR_ENABLED` | bool | `true` | — | Supported | `SAM2_DARK_REANCHOR_ENABLED` |
| `evict_dark_frames` | `SAM3_EVICT_DARK_FRAMES` | int | `8` | ≥ 1 | Supported | `SAM2_EVICT_DARK_FRAMES` |
| `evict_min_absences` | `SAM3_EVICT_MIN_ABSENCES` | int | `2` | ≥ 1 | Supported | `SAM2_EVICT_MIN_ABSENCES` |
| `misalign_reanchor` | `SAM3_MISALIGN_REANCHOR` | bool | `true` | — | Supported | `SAM2_MISALIGN_REANCHOR` |
| `misalign_ios_min` | `SAM3_MISALIGN_IOS_MIN` | float | `0.2` | ≥ 0.05, ≤ 0.5 | Supported | `SAM2_MISALIGN_IOS_MIN` |
| `misalign_boundaries` | `SAM3_MISALIGN_BOUNDARIES` | int | `2` | ≥ 1, ≤ 10 | Supported | `SAM2_MISALIGN_BOUNDARIES` |
| `seed_box_max_aspect` | `SEED_BOX_MAX_ASPECT` | float | `3.0` | ≥ 0.0, ≤ 20.0 | Supported | — |
| `evict_requires_motion` | `EVICT_REQUIRES_MOTION` | bool | `true` | — | Supported | — |
| `mask_leak_cleanup` | `SAM3_MASK_LEAK_CLEANUP` | bool | `false` | — | Experimental | `SAM2_MASK_LEAK_CLEANUP` |
| `mask_footprint_pos` | `MASK_FOOTPRINT_POS` | bool | `false` | — | Experimental | — |
| `ground_center_offset_m` | `GROUND_CENTER_OFFSET_M` | float | `0.0` | ≥ 0.0, ≤ 2.0 | Supported | — |
| `output_center_push_m` | `OUTPUT_CENTER_PUSH_M` | float | `0.35` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `size_prior_cull` | `SIZE_PRIOR_CULL_ENABLED` | bool | `false` | — | Experimental | — |
| `size_prior_hi` | `SIZE_PRIOR_HI` | float | `3.0` | ≥ 1.0 | Experimental | — |
| `size_prior_lo` | `SIZE_PRIOR_LO` | float | `0.25` | ≥ 0.0, ≤ 1.0 | Experimental | — |
| `size_prior_boundaries` | `SIZE_PRIOR_BOUNDARIES` | int | `3` | ≥ 1 | Experimental | — |
| `cull_low_prob_max` | `SAM3_CULL_LOW_PROB_MAX` | float | `0.0` | ≥ 0.0, ≤ 1.0 | Experimental | `SAM2_CULL_LOW_PROB_MAX` |
| `evict_prob_immune` | `SAM3_EVICT_PROB_IMMUNE` | float | `0.0` | ≥ 0.0, ≤ 1.0 | Deprecated | `SAM2_EVICT_PROB_IMMUNE` |
| `detection_archive` | `DETECTION_ARCHIVE` | bool | `true` | — | Supported | — |
| `det_gated_vlm_reads` | `DET_GATED_VLM_READS` | bool | `false` | — | Experimental | — |
| `det_gate_max_age_s` | `DET_GATE_MAX_AGE_S` | float | `4.0` | ≥ 0.5, ≤ 30.0 | Experimental | — |
| `hardneg_mine` | `HARDNEG_MINE` | bool | `false` | — | Supported | — |
| `late_seed_backfill` | `SAM3_LATE_SEED_BACKFILL` | bool | `true` | — | Supported | `SAM2_LATE_SEED_BACKFILL` |
| `backfill_seconds` | `SAM3_BACKFILL_SECONDS` | float | `4.0` | ≥ 0.5, ≤ 20.0 | Supported | `SAM2_BACKFILL_SECONDS` |
| `rts_smooth` | `RTS_SMOOTH` | bool | `false` | — | Experimental | — |

## Identity & votes

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `zone_blind_votes` | `VLM_ZONE_BLIND_VOTES` | bool | `true` | — | Supported | — |
| `vote_ray_gate` | `VOTE_RAY_GATE_ENABLED` | bool | `false` | — | Experimental | — |
| `vote_ray_cross_m` | `VOTE_RAY_CROSS_M` | float | `1.5` | ≥ 0.1 | Experimental | — |
| `vote_stale_max_m` | `VOTE_STALE_MAX_M` | float | `2.0` | ≥ 0.1 | Supported | — |
| `vote_prob_weight` | `VLM_VOTE_PROB_WEIGHT` | bool | `false` | — | Experimental | — |
| `team_reader` | `TEAM_READER` | str | `jev` | local, deepseek, vllm, clef, jev | Supported | — |
| `surface_gate` | `VLM_SURFACE_GATE` | bool | `false` | — | Experimental | — |
| `gallery_enabled` | `GALLERY_ENABLED` | bool | `true` | — | Supported | — |
| `gallery_verified_only` | `GALLERY_VERIFIED_ONLY` | bool | `true` | — | Supported | — |
| `global_identity_resolve` | `GLOBAL_IDENTITY_RESOLVE` | bool | `true` | — | Supported | — |
| `identity_swap_resolve` | `IDENTITY_SWAP_RESOLVE` | bool | `false` | — | Experimental | — |
| `identity_swap_lambda` | `IDENTITY_SWAP_LAMBDA` | float | `3.0` | ≥ 0.5, ≤ 100.0 | Experimental | — |
| `identity_swap_prox_m` | `IDENTITY_SWAP_PROX_M` | float | `1.5` | ≥ 0.3, ≤ 5.0 | Experimental | — |
| `identity_segment_resolve` | `IDENTITY_SEGMENT_RESOLVE` | bool | `true` | — | Supported | — |
| `window_labels` | `WINDOW_LABELS` | bool | `true` | — | Supported | — |
| `window_labels_lineup_min_p` | `WINDOW_LABELS_LINEUP_MIN_P` | float | `0.8` | ≥ 0.0, ≤ 1.01 | Supported | — |
| `window_labels_alliance_rows` | `WINDOW_LABELS_ALLIANCE_ROWS` | bool | `false` | — | Experimental | — |
| `window_labels_deinterlace` | `WINDOW_LABELS_DEINTERLACE` | bool | `true` | — | Supported | — |
| `window_labels_fill` | `WINDOW_LABELS_FILL` | bool | `true` | — | Supported | — |
| `label_fill` | `LABEL_FILL` | str | `bracketed` | off, bracketed, persist | Supported | — |
| `window_labels_eliminate` | `WINDOW_LABELS_ELIMINATE` | bool | `true` | — | Supported | — |
| `window_labels_reader` | `WINDOW_LABELS_READER` | str | `student_only` | jev, student, student_only | Supported | — |
| `whole_match` | `WHOLE_MATCH` | bool | `true` | — | Supported | — |
| `whole_match_reuse` | `WHOLE_MATCH_REUSE` | bool | `true` | — | Supported | — |
| `whole_match_motion` | `WHOLE_MATCH_MOTION` | bool | `true` | — | Supported | — |
| `whole_match_models` | `WHOLE_MATCH_MODELS` | str | `refine` | standard, appearance, learned, refine | Supported | — |
| `hindsight_capture` | `HINDSIGHT_CAPTURE` | bool | `false` | — | Experimental | — |
| `event_lineup` | `EVENT_LINEUP` | bool | `false` | — | Experimental | — |
| `robot_embedder` | `ROBOT_EMBEDDER` | str | `s4` | dinov3, s4 | Supported | — |
| `slot_boundary_log` | `SLOT_BOUNDARY_LOG` | bool | `false` | — | Supported | — |
| `identity_continuity` | `IDENTITY_CONTINUITY` | bool | `true` | — | Supported | — |
| `identity_continuity_max_m` | `IDENTITY_CONTINUITY_MAX_M` | float | `1.4` | ≥ 0.1, ≤ 1.5 | Supported | — |
| `identity_warmup_frames` | `IDENTITY_WARMUP_FRAMES` | int | `5` | ≥ 0, ≤ 30 | Supported | — |
| `identity_per_cam_appearance` | `IDENTITY_PER_CAM_APPEARANCE` | bool | `true` | — | Supported | — |
| `fused_per_cam_relink` | `FUSED_PER_CAM_RELINK` | bool | `false` | — | Deprecated | — |

## VLM reader

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `equipment_adjudicate` | `VLM_EQUIPMENT_ADJUDICATE` | bool | `false` | — | Experimental | — |
| `adjudicate_static_sec` | `VLM_ADJUDICATE_STATIC_SEC` | float | `6.0` | ≥ 1.0 | Experimental | — |
| `adjudicate_static_move_m` | `VLM_ADJUDICATE_STATIC_MOVE_M` | float | `0.5` | ≥ 0.0 | Experimental | — |
| `adjudicate_cooldown_sec` | `VLM_ADJUDICATE_COOLDOWN_SEC` | float | `10.0` | ≥ 1.0 | Experimental | — |
| `vllm_phase_exclusive` | `VLLM_PHASE_EXCLUSIVE` | bool | `true` | — | Legacy | — |
| `judge_phase_exclusive` | `JUDGE_PHASE_EXCLUSIVE` | bool | `true` | — | Supported | — |
| `vlm_model` | `VLM_MODEL` | str | `qwen3-vl-4b` | qwen3-vl-4b, glm-4.6v-flash, qwen3-vl-8b, lfm2.5-vl, qwen3.5-4b, qwen3.6-35b-a3b | Legacy | — |
| `clef_model` | `CLEF_MODEL` | str | `clef-flash` | clef-flash, clef, clef-omni | Supported | — |
| `jev_model` | `JEV_MODEL` | str | `jev-1.14.0` | jev-1.14.0, jev-latest | Supported | — |
| `jev_tentative_min_p` | `JEV_TENTATIVE_MIN_P` | float | `0.17` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `clef_multiframe` | `CLEF_MULTIFRAME` | bool | `false` | — | Experimental | — |
| `clef_mf_frames` | `CLEF_MF_FRAMES` | int | `4` | ≥ 2, ≤ 4 | Supported | — |
| `clef_mf_window_s` | `CLEF_MF_WINDOW_S` | float | `3.0` | ≥ 0.5, ≤ 10.0 | Supported | — |
| `clef_mf_same_robot_min` | `CLEF_MF_SAME_ROBOT_MIN` | float | `0.5` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `read_census` | `READ_CENSUS` | bool | `true` | — | Supported | — |
| `read_census_interval_s` | `READ_CENSUS_INTERVAL_S` | float | `2.0` | ≥ 0.5, ≤ 30.0 | Supported | — |
| `read_census_honor_backoff` | `READ_CENSUS_HONOR_BACKOFF` | bool | `false` | — | Supported | — |
| `read_keep_evicted` | `READ_KEEP_EVICTED` | bool | `true` | — | Supported | — |
| `clef_min_evidence_conf` | `CLEF_MIN_EVIDENCE_CONF` | float | `0.0` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `bumper_deinterlace` | `BUMPER_DEINTERLACE` | bool | `true` | — | Supported | — |

## Fusion & field position

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `corner_per_match_calib` | `CORNER_PER_MATCH_CALIB` | bool | `true` | — | Supported | — |
| `corner_drop_on_fail` | `CORNER_DROP_ON_FAIL` | bool | `true` | — | Supported | — |
| `corner_check_max_m` | `CORNER_CHECK_MAX_M` | float | `0.1` | ≥ 0.01, ≤ 5.0 | Supported | — |
| `corner_resolve_max_m` | `CORNER_RESOLVE_MAX_M` | float | `0.15` | ≥ 0.01, ≤ 5.0 | Supported | — |
| `corner_same_view_fallback` | `CORNER_SAME_VIEW_FALLBACK` | bool | `true` | — | Supported | — |
| `corner_same_view_max_px` | `CORNER_SAME_VIEW_MAX_PX` | float | `8.0` | ≥ 0.5, ≤ 50.0 | Supported | — |
| `calib_auto_on_move` | `CALIB_AUTO_ON_MOVE` | bool | `true` | — | Supported | — |
| `camera_segments` | `CAMERA_SEGMENTS` | bool | `false` | — | Experimental | — |
| `camera_segments_move_px` | `CAMERA_SEGMENTS_MOVE_PX` | float | `8.0` | ≥ 1.0, ≤ 200.0 | Experimental | — |
| `camera_segments_min_segment_s` | `CAMERA_SEGMENTS_MIN_SEGMENT_S` | float | `4.0` | ≥ 0.5, ≤ 120.0 | Experimental | — |
| `camera_segments_bridge_px` | `CAMERA_SEGMENTS_BRIDGE_PX` | float | `24.0` | ≥ 0.0, ≤ 500.0 | Experimental | — |
| `camera_segments_transfer` | `CAMERA_SEGMENTS_TRANSFER` | bool | `true` | — | Experimental | — |
| `fuse_ray_gate` | `FUSE_RAY_GATE` | bool | `true` | — | Supported | — |
| `fuse_ray_cross_m` | `FUSE_RAY_CROSS_M` | float | `1.0` | ≥ 0.1, ≤ 2.0 | Supported | — |
| `relink_max_dist_m` | `RELINK_MAX_DIST_M` | float | `0.0` | ≥ 0.0, ≤ 20.0 | Supported | — |
| `merge_main_guard` | `MERGE_MAIN_GUARD` | bool | `true` | — | Supported | — |
| `fused_split_far` | `FUSED_SPLIT_FAR` | bool | `true` | — | Supported | — |
| `fused_split_far_m` | `FUSED_SPLIT_FAR_M` | float | `2.5` | ≥ 0.5, ≤ 20.0 | Supported | — |
| `fused_evidence_input_order` | `FUSED_EVIDENCE_INPUT_ORDER` | bool | `true` | — | Supported | — |
| `corner_only_r_scale` | `CORNER_ONLY_R_SCALE` | float | `8.0` | ≥ 1.0, ≤ 100.0 | Supported | — |
| `coast_vel_decay` | `COAST_VEL_DECAY` | float | `0.85` | ≥ 0.0, ≤ 1.0 | Supported | — |
| `sticky_max_dist_m` | `STICKY_MAX_DIST_M` | float | `2.5` | ≥ 0.0, ≤ 20.0 | Supported | — |
| `occlusion_rebind_guard` | `OCCLUSION_REBIND_GUARD` | bool | `false` | — | Experimental | — |
| `kin_gate` | `KIN_GATE_ENABLED` | bool | `false` | — | Experimental | — |
| `kin_max_speed_mps` | `KIN_MAX_SPEED_MPS` | float | `6.5` | ≥ 1.0 | Experimental | — |
| `occlusion_portal` | `OCCLUSION_PORTAL_ENABLED` | bool | `false` | — | Experimental | — |
| `assign_partial_fix` | `ASSIGN_PARTIAL_FIX` | bool | `true` | — | Supported | — |
| `coast_gate_phys` | `COAST_GATE_PHYS` | bool | `true` | — | Supported | — |
| `reseed_identity` | `RESEED_IDENTITY` | bool | `false` | — | Experimental | — |
| `corner_dup_suppress` | `CORNER_DUP_SUPPRESS` | bool | `true` | — | Supported | — |
| `phys_reach_mps` | `PHYS_REACH_MPS` | float | `6.5` | ≥ 1.0, ≤ 12.0 | Supported | — |
| `phys_reach_slack_m` | `PHYS_REACH_SLACK_M` | float | `1.0` | ≥ 0.0, ≤ 5.0 | Supported | — |
| `phys_corner_slack_m` | `PHYS_CORNER_SLACK_M` | float | `2.0` | ≥ 0.0, ≤ 6.0 | Supported | — |
| `reseed_hold_s` | `RESEED_HOLD_S` | float | `1.5` | ≥ 0.0, ≤ 10.0 | Supported | — |
| `corner_dup_radius_m` | `CORNER_DUP_RADIUS_M` | float | `2.0` | ≥ 0.5, ≤ 4.0 | Supported | — |
| `alliance_by_territory` | `ALLIANCE_BY_TERRITORY` | bool | `false` | — | Supported | — |
| `colorless_pigeonhole_seed` | `COLORLESS_PIGEONHOLE_SEED` | bool | `true` | — | Supported | — |
| `dup_seed_guard_m` | `DUP_SEED_GUARD_M` | float | `1.0` | ≥ 0.0, ≤ 3.0 | Supported | — |
| `dup_reap_m` | `DUP_REAP_M` | float | `0.7` | ≥ 0.0, ≤ 3.0 | Supported | — |
| `dup_reap_updates` | `DUP_REAP_UPDATES` | int | `8` | ≥ 1, ≤ 60 | Supported | — |
| `colourless_stationary_gate` | `COLOURLESS_STATIONARY_GATE` | bool | `false` | — | Experimental | — |
| `colourless_stationary_s` | `COLOURLESS_STATIONARY_S` | float | `10.0` | ≥ 1.0, ≤ 60.0 | Experimental | — |
| `colourless_stationary_span_m` | `COLOURLESS_STATIONARY_SPAN_M` | float | `1.0` | ≥ 0.1, ≤ 5.0 | Experimental | — |
| `blind_zone_coast` | `BLIND_ZONE_COAST` | bool | `true` | — | Supported | — |
| `blind_corner_min_range_m` | `BLIND_CORNER_MIN_RANGE_M` | float | `3.0` | ≥ 0.0, ≤ 10.0 | Supported | — |
| `blind_zone_margin_px` | `BLIND_ZONE_MARGIN_PX` | float | `0.0` | ≥ -100.0, ≤ 200.0 | Supported | — |
| `blind_zone_top_probe_m` | `BLIND_ZONE_TOP_PROBE_M` | float | `0.0` | ≥ 0.0, ≤ 1.5 | Supported | — |
| `blind_zone_margin_m` | `BLIND_ZONE_MARGIN_M` | float | `0.3` | ≥ 0.0, ≤ 2.0 | Supported | — |
| `blind_zone_max_coast` | `BLIND_ZONE_MAX_COAST` | int | `0` | ≥ 0, ≤ 3000 | Supported | — |
| `bumper_color_read` | `BUMPER_COLOR_READ` | str | `strict` | off, override, strict | Supported | — |
| `bumper_color_red_hue_max` | `BUMPER_COLOR_RED_HUE_MAX` | int | `8` | ≥ 1, ≤ 20 | Supported | — |
| `bumper_color_red_sat_min` | `BUMPER_COLOR_RED_SAT_MIN` | int | `110` | ≥ 0, ≤ 255 | Supported | — |
| `bumper_color_blue_hue_min` | `BUMPER_COLOR_BLUE_HUE_MIN` | int | `85` | ≥ 70, ≤ 120 | Supported | — |
| `bumper_color_blue_sat_min` | `BUMPER_COLOR_BLUE_SAT_MIN` | int | `60` | ≥ 0, ≤ 255 | Supported | — |
| `bumper_color_red_val_min` | `BUMPER_COLOR_RED_VAL_MIN` | int | `70` | ≥ 0, ≤ 255 | Supported | — |
| `bumper_color_blue_val_min` | `BUMPER_COLOR_BLUE_VAL_MIN` | int | `25` | ≥ 0, ≤ 255 | Supported | — |
| `det_frac_backstop` | `DET_FRAC_BACKSTOP` | str | `always` | always, uncalibrated | Supported | — |

## Match scope

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `auto_period_only` | `AUTO_PERIOD_ONLY` | bool | `false` | — | Supported | — |

## Streaming & output

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `frame_stream_interval_sec` | `FRAME_STREAM_INTERVAL_SEC` | float | `0.1` | ≥ 0.0, ≤ 5.0 | Supported | — |
| `frame_stream_jpeg_quality` | `FRAME_STREAM_JPEG_QUALITY` | int | `70` | ≥ 1, ≤ 100 | Supported | — |
| `field_wireframe_overlay` | `FIELD_WIREFRAME_OVERLAY` | bool | `false` | — | Supported | — |
| `robot_orientation` | `ROBOT_ORIENTATION` | bool | `false` | — | Experimental | — |
| `hud_post_render` | `HUD_POST_RENDER` | bool | `true` | — | Supported | — |
| `floor_fuel_track` | `FLOOR_FUEL_TRACK` | bool | `true` | — | Supported | — |
| `floor_fuel_yolo_rect` | `FLOOR_FUEL_YOLO_RECT` | bool | `false` | — | Experimental | — |
| `robot_height_sidecar` | `ROBOT_HEIGHT_SIDECAR` | bool | `true` | — | Supported | — |
| `announcer` | `ANNOUNCER` | bool | `true` | — | Supported | — |
| `airborne_corner_views` | `AIRBORNE_CORNER_VIEWS` | bool | `true` | — | Supported | — |
| `airborne_stream_floor` | `AIRBORNE_STREAM_FLOOR` | bool | `false` | — | Experimental | — |
| `airborne_pass_gate` | `AIRBORNE_PASS_GATE` | bool | `true` | — | Supported | — |
| `airborne_hidden_shooter` | `AIRBORNE_HIDDEN_SHOOTER` | bool | `false` | — | Experimental | — |
| `airborne_zone_visitor` | `AIRBORNE_ZONE_VISITOR` | bool | `true` | — | Supported | — |
| `fuel_final_labels` | `FUEL_FINAL_LABELS` | bool | `true` | — | Supported | — |

## Uploads

| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |
|---|---|---|---|---|---|---|
| `gdrive_upload` | `GDRIVE_UPLOAD` | bool | `false` | — | Supported | — |
| `gdrive_upload_video` | `GDRIVE_UPLOAD_VIDEO` | bool | `false` | — | Supported | — |
