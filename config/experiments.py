CONFIG = {
    "rewire": {"strengths": (0, 0.25, 0.5, 0.75, 1), "seed_offset": 1000,
               "max_attempt_factor": 30},
    "noise": {"strengths": (0, 0.25, 0.5, 0.75, 1), "seed_offset": 2000,
              "datasets": ("history",)},
    "ablation": ("self", "neighbor", "both"),
    "node": {"groups": 5, "seed": 42, "cases_per_type": 3, "neighbor_titles": 3,
             "description_chars": 240},
}
